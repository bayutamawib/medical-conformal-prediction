!pip install -q fastapi uvicorn transformers peft accelerated-features pyngrok nest-asyncio

import os
import torch
import nest_asyncio
from fastapi import FastAPI
from pydantic import BaseModel
from pyngrok import ngrok
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# 1. Setup API Token Ngrok
NGROK_AUTH_TOKEN = "3FENDeVAZ1KPUTcnkitCSR5c9o1_3mdvaA9saLHc59CkcPHMn"
ngrok.set_auth_token(NGROK_AUTH_TOKEN)

# 2. Load BioMistral-7B Model and Trained LoRA Adapter
base_model_name = "BioMistral/BioMistral-7B"
lora_adapter_path = "/kaggle/input/datasets/narendrabayutama/fusing-qlora-selective-gatingv3/checkpoints/checkpoint-epoch-10/lora_adapter/"

# Quantization config (match QLoRA training setup)
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
)

tokenizer = AutoTokenizer.from_pretrained(base_model_name)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    quantization_config=quantization_config,
    device_map="auto",
    use_safetensors=False,
)

# Put trained QLoRA adapter to base model
model = PeftModel.from_pretrained(base_model, lora_adapter_path)
model.eval()

# 3. Setup FastAPI
app = FastAPI()

class TriageRequest(BaseModel):
    text: str

@app.post("/predict")
def predict_triage(request: TriageRequest):
    try:
        prompt = f"Classify this patient complaint into a medical specialty: {request.text}\nSpecialty:"
        # Tokenization patient complaints input
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

        with torch.no_grad():
            # Run inference to get logits from Classification Head and Gating Head
            outputs = model.generate(
                **inputs,
                max_new_tokens=20,
                temperature=0.1,
                do_sample=True,
                output_scores=True,
                return_dict_in_generate=True
            )

            # Get generated text
            generated_ids = outputs.sequences[0][inputs.input_ids.shape[-1]:]
            generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

            # Compute g_theta from token probabilities
            if outputs.scores:
                probs = [torch.softmax(s, dim=-1).max().item() for s in outputs.scores]
                g_theta = sum(probs) / len(probs) if probs else 0.5
            else:
                g_theta = 0.5

            # Map generated text to specialty
            specialties = ["General Medicine", "Neurology", "Cardiovascular / Pulmonary", "Consult - History and Phy."]
            specialty = next((s for s in specialties if s.lower() in generated_text.lower()), generated_text.split("\n")[0])

        return {
            "specialty": specialty,
            "g_theta": round(g_theta, 4)
        }
    except Exception as e:
        import traceback
        error_msg = traceback.format_exc()
        print(f"❌ PREDICT ERROR:\n{error_msg}")

        return {"specialty": "Error", "g_theta": 0.0, "error": str(e)}

# 4. Expose to Internet via Ngrok
nest_asyncio.apply()
public_url = ngrok.connect(8000)
print(f"🔗 COPY THIS URL TO YOUR LOCAL .env FILE -> DATABRICSK_HOST_BIOMISTRAL: {public_url.public_url}")

# Running server
import uvicorn
config = uvicorn.Config(app=app, host="0.0.0.0", port=8000, log_level="info")
server = uvicorn.Server(config)
print("🚀 Menjalankan Server FastAPI BioMistral...")
await server.serve()
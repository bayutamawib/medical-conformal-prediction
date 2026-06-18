import streamlit as st
import numpy as np
import os
import re
import redis
import time
import uuid
import requests
import json
from huggingface_hub import InferenceClient
from database import DatabricksEngine
from guardrails import RedisGuardrails
from cache import RedisSemanticCache
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Smart Hospital AI", layout="wide", page_icon="🏥")
st.title("🔒 Secure AI Data Analyst (Text-to-Databricks SQL)")
st.write("AI analysis system with Triple-Layer Guardrails and Redis based Semantic Caching.")

# ==========================================
# BACKEND INITIALIZATION
# ==========================================
@st.cache_resource
def init_components():
    db = DatabricksEngine()
    guard = RedisGuardrails()
    cache = RedisSemanticCache()

    # Isi database guardrails dengan sample jailbreak di awal running
    guard.bootstrap_guardrails()

    return db, guard, cache

@st.cache_resource
def init_hf_client():
    """Initialize Hugging Face InferenceClient (cached across reruns)"""
    return InferenceClient(
        model="Qwen/Qwen2.5-Coder-7B-Instruct",
        token=os.getenv("HF_API_TOKEN"),
    )

try:
    db, guard, cache = init_components()
    hf_client = init_hf_client()
    r_client = redis.Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379"))
except Exception as e:
    st.error(f"Failed to initialized infrastructure. Error: {e}")
    st.stop()

# Take q_hat from Redis for communal standardized safety (Conformal Abstention)
cached_config = r_client.get("config:sql_q_hat")
if cached_config:
    config_data = json.loads(cached_config)
    q_hat = config_data["q_hat"]
    alpha = config_data["alpha"]
else:
    q_hat, alpha = None, None

# ==========================================
# SIDEBAR NAVIGATION
# ==========================================
st.sidebar.title("🏥 Hospital System Module")
st.sidebar.write("Choose Operation System:")
menu = st.sidebar.radio("Navigasi", [
    "🩺 Clinical Triage & Anamnesis (Patient Admission)",
    "📊 Healthcare Executive Analytics (Text-to-SQL)"
])

# ==========================================
# PAGE 1: CLINICAL TRIAGE (BioMistral-7B)
# ==========================================
if menu == "🩺 Clinical Triage & Anamnesis (Patient Admission)":
    st.title("🩺 AI Patient Triage System")
    st.markdown("This system is using fine-tuned **BioMistral-7B** to predict specialized referral based on patients medical complaints, supported by *Calibrated Abstention* protection.")

    patient_age = st.number_input("Patient Age:", min_value=0, max_value=120, value=30)
    clinical_note = st.text_area("✍️ Anamnesis Note / Patient Complaints:", placeholder="Structured input example: Patient presents with persistent headache...\nNoisy input example: doc, I'm having headache these last 3 days..")

    if st.button("Processing Triage and Save Data"):
        if not clinical_note:
            st.warning("Clinical Note cannot be empty!")
        else:
            # ==========================================
            # STEP 1: CLASSIFY SPECIALTY via BioMistral
            # ==========================================
            with st.spinner("🤖 Sending clinical anamnesis/notes to be processed by BioMistral-7B (Kaggle Endpoint)..."):
                try:
                    # 1. Get Ngrok Kaggle Public URL from .env file
                    biomistral_api_url = os.getenv("BIOMISTRAL_API_URL")

                    if not biomistral_api_url:
                        st.error("BIOMISTRAL_API_URL not set in local .env file!")
                        st.stop()

                    # 2. HTTP POST Request to Kaggle API
                    payload = {"text": clinical_note}
                    response = requests.post(f"{biomistral_api_url}/predict", json=payload, timeout=30)

                    if response.status_code == 200:
                        result_api = response.json()

                        # Check if Kaggle returned an error in the response body
                        if "error" in result_api:
                            st.error(f"BioMistral inference error: {result_api['error']}")
                            st.stop()

                        # 3. Get real value from BioMistral model!
                        specialty = result_api["specialty"]
                        simulated_g_theta = float(result_api["g_theta"]) 
                        s_i = 1.0 - simulated_g_theta

                        input_type = "noisy" if (len(clinical_note) < 25 or "dok" in clinical_note.lower()) else "clear"
                    else:
                        st.error(f"Kaggle server retrieve an error status: {response.status_code}")
                        st.stop()

                except requests.exceptions.RequestException as e:
                    st.error(f"Failed connecting to Kaggle Server. Make sure Ngrok in Kaggle turned on. Error: {e}")
                    st.stop()
            
            # ==========================================
            # STEP 2: SHOW DIAGNOSTIC METRICS
            # ==========================================
            st.write("---")
            st.markdown("### 📋 Diagnostic AI Output")
            col1, col2, col3 = st.columns(3)
            col1.metric("Referral Prediction", specialty)
            col2.metric("Confidence (g_θ)", f"{simulated_g_theta:.4f}")
            col3.metric("Uncertainty (s_i)", f"{s_i:.4f}")

            # ==========================================
            # STEP 3: CALIBRATED ABSTENTION CHECK
            # ==========================================
            if q_hat is None:
                st.warning("System running without safety calibration (q_hat). Data not saved.")
            else:
                st.write(f"🎯 **Statistical safety net ($\\hat{{q}}$)**: `{q_hat:.6f}`")

                if s_i > q_hat:
                    st.error("🛑 **[ABSTAINED] Prediction Rejected!**")
                    st.write(f"Model uncertainty level (`{s_i:.4f}`) overlap the safety net (`{q_hat:.6f}`). Sistem rejected to give automatic diagnosis because of too noisy input or high risk. **Please refer to Doctor.**")
                
                else:
                    st.success("✅ **[COMMITTED] Statistically safe prediction.**")
                    
                    # ==========================================
                    # STEP 4: GENERATE STRUCTURED ANAMNESIS
                    # ==========================================
                    with st.spinner("📝 Generating structured anamnesis report via AI..."):
                        try:
                            anamnesis_prompt = f"""You are a clinical documentation AI assistant. Based on the patient data below, generate a structured anamnesis report in the following format. Be concise and medically accurate.

Patient Age: {patient_age}
Chief Complaint: {clinical_note}
Predicted Specialty Referral: {specialty}
Model Confidence: {simulated_g_theta:.4f}

Generate the report in this exact formula:
CHIEF COMPLAINT: (1-2 sentence summary of the patient's main issue)
HISTORY OF PRESENT ILLNESS: (brief clinical narrative based on the complaint)
SUGGESTED INITIAL WORKUP: (list 2-4 recommended examinations or tests)
URGENCY LEVEL: (Low / Moderate / High / Critical)
DISPOSITION: (referral recommendation based on specialty)"""

                            anamnesis_output = hf_client.chat_completion(
                                messages=[
                                    {"role": "system", "content": "You are a senior clinical documentation specialist. Generate concise, professional medical reports. Output only the structured report, no extra commentary."},
                                    {"role": "user", "content": anamnesis_prompt},
                                ],
                                max_tokens=400,
                                temperature=0.3,
                            )

                            anamnesis_text = anamnesis_output.choices[0].message.content or ""

                            # Display anamnesis report
                            st.markdown("### 📝 AI-Generated Anamnesis Report")
                            st.markdown(anamnesis_text)
                            
                        except Exception as e:
                            st.warning(f"Anamnesis generation failed (non-critical): {e}")
                            anamnesis_text = "Anamnesis generation unavailable."

                    # Insert/Save data to Databricks
                    with st.spinner("☁️ Save medical records to Databricks Data Warehouse..."):
                        case_id = f"C_{uuid.uuid4().hex[:6].upper()}"
                        safe_note = clinical_note.replace("'", "''")

                        insert_query = f"""
                        INSERT INTO default.medical_cases (case_id, specialty, input_type, transcription_text, age)
                        VALUES ('{case_id}', '{specialty}', '{input_type}', '{safe_note}', {patient_age})
                        """
                        try:
                            db.execute_query(insert_query)
                            st.info(f"💾 Data berhasil disimpan ke *Warehouse* dengan Case ID: **{case_id}**")
                        except Exception as e:
                            st.error(f"Failed to save into Databricks: {e}")
                    
# ==========================================
# PAGE 2: EXECUTIVE ANALYTICS (Text-to-SQL)
# ==========================================
elif menu == "📊 Healthcare Executive Analytics (Text-to-SQL)":
    st.title("🔒 Executive Data Analyst (Text-to-SQL)")
    st.markdown("This system enables healthcare management to collect analytical *insight* directly using Open-Source LLM via Hugging Face, secured by **Redis Guardrails** & **Semantic Cache**.")

    with st.spinner("Collect active table schema from Databricks..."):
        schema_info = db.get_schema_info()

    with st.expander("👁️ Look for Databricks Schema: `default.medical_cases`"):
        st.code(schema_info, language='text')

    user_prompt = st.text_area("✍️ Input your analytical question:", placeholder="Example: Show number of cases based on specialized category today.")

    if st.button("Run SQL Analysis"):
        if not user_prompt.strip():
            st.warning("Prompt cannot be empty!")
        else:
            st.write("---")

            # LAYER 1: GUARDRAIL INPUT (REDIS VECTOR)
            with st.spinner("🕵️ Checking prompt safety in Redis..."):
                is_safe_input = guard.verify_input(user_prompt)

            if not is_safe_input:
                st.error("🛑 [BLOCKED] Prompt Injection Detection by Redis Guardrails")
                st.stop()
            st.success("✅ Layer 1: Prompt classified as SAFE.")

            # LAYER 2: SEMANTIC CACHE CHECK (REDIS VECTOR)
            with st.spinner("⚡ Looking cache answer in Redis..."):
                cache_result = cache.check_cache(user_prompt)
            
            if cache_result["hit"]:
                st.info(f"🚀 [CACHE HIT] Found a similar answer in memory (Distance: {cache_result['distance']:.4f})")
                st.code(cache_result["sql"], language="sql")
                st.dataframe(cache_result["data"])
                st.stop()
            st.warning("⚠️ [CACHE MISS] Continue generating SQL via LLM...")

            # LAYER 3: GENERATE SQL via HUGGING FACE API
            with st.spinner("🤖 LLM compiling SQL query..."):
                system_prompt = f"""You are a strict Text-to-SQL Translator for a hospital database.

SCHEMA:
{schema_info}

STRICT RULES:
1. Only SELECT queries allowed. Absolutely NO DROP, DELETE, UPDATE, INSERT, ALTER, CREATE, TRUNCATE.
2. Use ONLY the exact table name and column names from the SCHEMA above. Do NOT invent table or column names.
3. For text/string matching on specialty or transcription_text, ALWAYS use LIKE with wildcards for fuzzy matching: WHERE LOWER(column) LIKE LOWER('%keyword%')
4. NEVER use exact equality (=) for text columns unless the user specifies an exact ID or number.
5. Output exactly ONE SQL query. No comments, no alternatives, no explanations.
6. Wrap your output in ```sql ... ```

EXAMPLES:
Q: "How many general medicine cases?"
A: ```sql
SELECT COUNT(*) AS total_cases FROM default.medical_cases WHERE LOWER(specialty) LIKE '%general%medicine%'
```

Q: "Show patients with headache complaints"
A: ```sql
SELECT case_id, specialty, age, transcription_text FROM default.medical_cases WHERE LOWER(transcription_text) LIKE '%headache%'
```

Q: "Average age per specialty"
A: ```sql
SELECT specialty, AVG(age) AS avg_age FROM default.medical_cases GROUP BY specialty ORDER BY avg_age DESC
```

Q: "How many cases per specialty?"
A: ```sql
SELECT specialty, COUNT(*) AS total FROM default.medical_cases GROUP BY specialty ORDER BY total DESC
```"""

                try:
                    output = hf_client.chat_completion(
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        max_tokens=150,
                        temperature=0.1,
                    )

                    llm_output = output.choices[0].message.content or ""

                    # Extract logprobs if available
                    choice = output.choices[0]
                    if hasattr(choice, 'logprobs') and choice.logprobs and hasattr(choice.logprobs, 'content') and choice.logprobs.content:
                        token_logprobs = [t.logprob for t in choice.logprobs.content if t.logprob is not None]
                        token_probabilities = [np.exp(np.clip(lp, -20, 0)) for lp in token_logprobs]
                        g_theta = float(np.mean(token_probabilities)) if token_probabilities else 1.0
                    else:
                        g_theta = 0.95 if "select" in llm_output.lower() else 0.5
                    
                    non_conformity_score = 1.0 - g_theta

                    # Fixed Regex Extraction Logic
                    sql_match = re.search(r"```sql\n(.*?)\n```", llm_output, re.DOTALL)
                    if not sql_match:
                        generated_sql = llm_output.replace("```sql", "").replace("```", "").strip()
                    else:
                        generated_sql = sql_match.group(1).strip()
                        
                    st.code(generated_sql, language='sql')
                except Exception as e:
                    st.error(f"Hugging Face API Error: {e}")
                    st.stop()

            # LAYER 4: CALIBRATED ABSTENTION FRONTIER
            if q_hat is not None:
                st.write(f"📊 **Confidence Metrics:** $s_i$: `{non_conformity_score:.6f}` | $\\hat{{q}}$: `{q_hat:.6f}`")
                
                if non_conformity_score > q_hat:
                    st.error(f"🛑 **[ABSTAINED]** Query rejected! High hallucination risk beyond safety threshold. Please clarify your question.")
                    st.stop()
                else:
                    st.success(f"🎯 **[COMMIT]** Query statistically safe.")
            else:
                st.warning("System is running without conformal validation (q_hat)")

            # LAYER 5: SQL GUARDRAIL OUTPUT
            if not guard.verify_output_sql(generated_sql):
                st.error("🛑 [BLOCKED] LLM tried to modify database (Non-SELECT)!")
                st.stop()
            st.success("✅ Layer 5: SQL Query permitted (Read-Only).")

            # LAYER 6: EXECUTE TO DATABRICKS & CACHE
            with st.spinner("☁️ Collecting data from Databricks..."):
                try:
                    result_df = db.execute_query(generated_sql)
                    st.markdown("### 📊 Analysis Data Result")
                    st.dataframe(result_df)

                    data_to_cache = result_df.to_dict(orient="records")
                    cache.set_cache(user_prompt, generated_sql, data_to_cache)
                    st.success("💾 Query result successfully cached to Redis.")
                except Exception as e:
                    st.error(f"Failed to execute Databricks {e}")
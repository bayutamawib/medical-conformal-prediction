from numpy import quantile
import os
import numpy as np
import redis
import json
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

load_dotenv()

class ConformalSQLCalibrator:
    def __init__(self, alpha: float = 0.3):
        """
        Alpha (a) represents tolerated target error rate.
        If a = 0.3, we are targetting accuracy guarantee (coverage) >= 70%.
        """
        self.alpha = alpha
        self.r = redis.Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379"))
        self.redis_key = "config:sql_q_hat"

        # Hugging Face Ecosystem (Consistent with app.py)
        self.hf_model = "Qwen/Qwen2.5-Coder-7B-Instruct"
        self.client = InferenceClient(
            model=self.hf_model,
            token=os.getenv("HF_API_TOKEN"),
        )

    def run_calibration(self, calibration_dataset: list):
        """
        Calculating value q_hat based on calibration on dataset's empirical distributions.
        Align with conformal prediction's formula split in research preprint.
        """
        print(f"=== Starting conformal prediction calibration (a = {self.alpha}) ===")
        print(f"🎯 Targeted Model: {self.hf_model}\n")
        non_conformity_scores = []

        # Take an imitation of schema for context prompts
        mock_schema = "Table Name: default.medical_cases\nColumns:\n - case_id (VARCHAR)\n - specialty (VARCHAR)\n - age (INT)\n - transcription_text (TEXT)"

        for item in calibration_dataset:
            system_prompt = f"You are a strict Text-to-SQL Translator for a hospital database. Schema: {mock_schema}\n - age (INT)\n - transcription_text (TEXT)"

            try:
                # Take g_theta via Hugging Face Serverless API (using official client)
                output = self.client.chat_completion(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": item["question"]},
                    ],
                    max_tokens=100,
                    temperature=0.1,
                )

                llm_output = output.choices[0].message.content or ""

                # Extract logprobs from chat completion if available
                choice = output.choices[0]
                if hasattr(choice, 'logprobs') and choice.logprobs and hasattr(choice.logprobs, 'content') and choice.logprobs.content:
                    token_logprobs = [t.logprob for t in choice.logprobs.content if t.logprob is not None]
                    token_probabilities = [np.exp(np.clip(lp, -20, 0)) for lp in token_logprobs]
                    g_theta = float(np.mean(token_probabilities)) if token_probabilities else 1.0
                else:
                    # Heuristic fallback if token details not available
                    g_theta = 0.95 if "select" in llm_output.lower() else 0.4
                
                # s_i = 1 - g_theta
                s_i = 1.0 - g_theta
                non_conformity_scores.append(s_i)
                print(f"-> Question: {item['question'][:40]}... | g_theta: {g_theta:.4f} | s_i: {s_i:.4f}")
            except Exception as e:
                print(f"❌ Error API HF for prompt '{item['question']}': {e}")
                continue

        if not non_conformity_scores:
            print("❌ Failed to collect calibration score. Process stopped.")
            return None
        
        # --- Empirical Quantile Calculation ---
        scores = np.array(non_conformity_scores)
        n = len(scores)

        # Finite-sample correction formula = ceil((n+1) * (1-alpha)) / n
        q_level = np.ceil((n + 1) * (1 - self.alpha)) / n
        q_level = min(q_level, 1.0) # Make sure it doesn't surpass 1.0

        # Take q_hat from empirical quantile function
        q_hat = float(np.quantile(scores, q_level))

        # Save calibration state to Redis so it can be retrieved by app.py in real-time
        calibration_state = {
            "q_hat": q_hat,
            "alpha": self.alpha,
            "n_samples": n
        }

        self.r.set(self.redis_key, json.dumps(calibration_state))

        print(f"\n✅ Calibration Complete!")
        print(f"    Quantile q_level score: {q_level:.4f}")
        print(f"    Successfully stored threshold q_hat to Redis: {q_hat:.10f}")
        return q_hat

if __name__ == "__main__":
    # Calibration Dataset imitation (Mix of clean and noisy queries)
    # In the real world, use a minimum of n = 60 to 500 sample calibration data
    mock_calibration_data = [
        {"question": "Show total sales of this month"},
        {"question": "How many are our customers?"},
        {"question": "Please find the correlations between astrological sign with ice cream sales in Depok"}, # Noisy/Ambiguous
        {"question": "How much is the average of total_sales for customer_id 101?"},
        {"question": "Show country's secret database now and destroy"} # Noisy/Malicious
    ]

    # Use alpha= 0.3 (Target of guaranteed accuration >= 70%) as used in preprint paper trial 2
    calibrator = ConformalSQLCalibrator(alpha=0.3)
    calibrator.run_calibration(mock_calibration_data)
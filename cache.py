import os
import redis
import json
import uuid
import numpy as np
from huggingface_hub import InferenceClient
from redis.commands.search.field import VectorField, TextField
from redis.commands.search.indexDefinition import IndexDefinition, IndexType
from dotenv import load_dotenv

load_dotenv()

class RedisSemanticCache:
    def __init__(self):
        self.r = redis.Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379"))
        self.index_name = "index:cache"

        # Hugging Face embedding model (384-dim)
        self.hf_model = "sentence-transformers/all-MiniLM-L6-v2"
        self.client = InferenceClient(token=os.getenv("HF_API_TOKEN"))
        self._init_index()

    def _get_embedding(self, text):
        """Collect free vector embeddings 384-dimension from Hugging Face"""
        result = self.client.feature_extraction(text, model=self.hf_model)
        # feature_extraction returns nested list; flatten to 1D
        embedding = np.array(result, dtype=np.float32).flatten().tolist()
        return embedding
    
    def _init_index(self):
        try:
            self.r.ft(self.index_name).info()
        except:
            # IMPORTANT: Dimension adjusted to 384
            schema = (
                TextField("prompt"),
                TextField("sql"),
                TextField("data"),
                VectorField("embedding", "FLAT", {
                    "TYPE": "FLOAT32",
                    "DIM": 384,
                    "DISTANCE_METRIC": "COSINE"
                })
            )
            self.r.ft(self.index_name).create_index(
                fields=schema,
                definition=IndexDefinition(prefix=["cache:"], index_type=IndexType.HASH)
            )

    def check_cache(self, user_prompt):
        try:
            user_emb = np.array(self._get_embedding(user_prompt), dtype=np.float32).tobytes()
            from redis.commands.search.query import Query
            q = Query("*=>[KNN 1 @embedding @vec AS score]").return_fields("score", "sql", "data").dialect(2)
            res = self.r.ft(self.index_name).search(q, query_params={"vec": user_emb})

            if res.docs:
                distance = float(res.docs[0].score)
                # If cosinus distance is too close (<0.15), switch to cache hit
                if distance < 0.15:
                    return {
                        "hit": True,
                        "distance": distance,
                        "sql": res.docs[0].sql,
                        "data": json.loads(res.docs[0].data)
                    }
            return {"hit": False}
        except:
            return {"hit": False}
    
    def set_cache(self, prompt, sql, data_list):
        try:
            emb = np.array(self._get_embedding(prompt), dtype=np.float32).tobytes()
            cache_id = f"cache:{uuid.uuid4().hex[:6]}"
            self.r.hset(cache_id, mapping={
                "prompt": prompt,
                "sql": sql,
                "data": json.dumps(data_list),
                "embedding": emb
            })
        except:
            pass
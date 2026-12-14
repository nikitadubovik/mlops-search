import json
import requests
import numpy as np
from pathlib import Path
from time import perf_counter
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    revision=Path("model_revision.txt").read_text().strip(),
    device="cpu"
)

queries = json.loads(Path("data/queries.json").read_text(encoding="utf-8"))

vectors = model.encode(
    [q["text"] for q in queries],
    normalize_embeddings=True
)

hits = 0
times = []

for q, vector in zip(queries, vectors):
    body = {
        "inputs": [{
            "name": "EMBEDDING",
            "shape": [384],
            "datatype": "FP32",
            "data": vector.tolist()
        }]
    }

    start = perf_counter()

    response = requests.post(
        "http://127.0.0.1:8010/v2/models/search/infer",
        json=body,
        timeout=30
    )

    times.append((perf_counter() - start) * 1000)
    response.raise_for_status()

    ids = response.json()["outputs"][0]["data"]
    hits += q["expected_id"] in ids

print(f"Hit@5: {hits / len(queries):.1%}")
print(f"Mean latency: {np.mean(times):.2f} ms")
print(f"P95 latency: {np.percentile(times, 95):.2f} ms")
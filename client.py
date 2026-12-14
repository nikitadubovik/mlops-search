import json
import requests
from pathlib import Path
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    revision=Path("model_revision.txt").read_text().strip(),
    device="cpu"
)

with open("data/catalog.json", encoding="utf-8") as f:
    catalog = json.load(f)

titles = {idx: text for text, idx in catalog.items()}

while True:
    query = input("\nYour question: ").strip()

    if not query:
        break

    vector = model.encode(query, normalize_embeddings=True)

    body = {
        "inputs": [{
            "name": "EMBEDDING",
            "shape": [384],
            "datatype": "FP32",
            "data": vector.tolist()
        }]
    }

    response = requests.post(
        "http://localhost:8010/v2/models/search/infer",
        json=body,
        timeout=30
    )

    response.raise_for_status()

    ids = response.json()["outputs"][0]["data"]

    for idx in ids:
        print(f"ID {idx}: {titles[idx]}")
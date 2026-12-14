import json
import random
import requests
from pathlib import Path
from sentence_transformers import SentenceTransformer

URL = "http://localhost:8010/v2/models/search/infer"

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    revision=Path("model_revision.txt").read_text().strip(),
    device="cpu"
)

with open("data/catalog.json", encoding="utf-8") as f:
    catalog = json.load(f)


def send(vector):
    return requests.post(URL, json={
        "inputs": [{
            "name": "EMBEDDING",
            "shape": [len(vector)],
            "datatype": "FP32",
            "data": vector
        }]
    }, timeout=30)


# Проверка неправильной размерности
response = send([0.0] * 100)
assert response.status_code == 400
print("Invalid dimension: OK")

# Проверка десяти случайных объектов
random.seed(42)
samples = random.sample(list(catalog.items()), 10)
valid_ids = set(catalog.values())

for text, expected_id in samples:
    vector = model.encode(text, normalize_embeddings=True)
    response = send(vector.tolist())
    response.raise_for_status()

    ids = response.json()["outputs"][0]["data"]

    assert len(ids) == 5
    assert all(idx in valid_ids for idx in ids)
    assert ids[0] == expected_id

    print(f"ID {expected_id}: OK")

print("All tests passed")
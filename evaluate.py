import json
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    revision=Path("model_revision.txt").read_text().strip(),
    device="cpu"
)

index = faiss.read_index("data/index.faiss")

with open("data/queries.json", encoding="utf-8") as f:
    queries = json.load(f)

vectors = model.encode(
    [q["text"] for q in queries],
    normalize_embeddings=True
)

scores, ids = index.search(vectors, 5)

hits = sum(
    q["expected_id"] in found
    for q, found in zip(queries, ids)
)

print(f"Hit@5: {hits / len(queries):.1%}")

with open("data/catalog.json", encoding="utf-8") as f:
    catalog = json.load(f)

titles = {idx: text for text, idx in catalog.items()}

for q, found in zip(queries, ids):
    if q["expected_id"] not in found:
        print("Query:", q["text"])
        print("Expected:", titles[q["expected_id"]])
        print("Retrieved:")

        for idx in found:
            print(titles[idx])

        break
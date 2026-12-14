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

with open("data/catalog.json", encoding="utf-8") as f:
    catalog = json.load(f)

titles = {idx: text for text, idx in catalog.items()}

while True:
    query = input("\nYour question: ").strip()

    if not query:
        break

    vector = model.encode(
        [query],
        normalize_embeddings=True
    )

    scores, ids = index.search(vector, 5)

    for score, idx in zip(scores[0], ids[0]):
        print(f"{score:.3f} | {titles[idx]}")
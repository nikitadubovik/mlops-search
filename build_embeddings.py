import json
import numpy as np
from pathlib import Path
from huggingface_hub import HfApi
from sentence_transformers import SentenceTransformer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"

revision_file = Path("model_revision.txt")

if not revision_file.exists():
    revision_file.write_text(HfApi().model_info(MODEL).sha)

model = SentenceTransformer(
    MODEL,
    revision=revision_file.read_text().strip(),
    device="cpu"
)

with open("data/catalog.json", encoding="utf-8") as f:
    catalog = json.load(f)

texts = sorted(catalog, key=catalog.get)

embeddings = model.encode(
    texts,
    batch_size=32,
    normalize_embeddings=True,
    show_progress_bar=True
)

np.save("data/embeddings.npy", embeddings)

print("Shape:", embeddings.shape)
print("Dtype:", embeddings.dtype)
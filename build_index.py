import faiss
import numpy as np
from pathlib import Path
from time import perf_counter

embeddings = np.load("data/embeddings.npy")
dimension = embeddings.shape[1]

start = perf_counter()

index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

faiss.write_index(index, "data/index.faiss")

print("Vectors:", index.ntotal)
print("Dimension:", index.d)
print("Build time:", perf_counter() - start)
print("Size (MB):", Path("data/index.faiss").stat().st_size / 1e6)
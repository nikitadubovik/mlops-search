import json
import random
from pathlib import Path

import faiss
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

URL = "http://127.0.0.1:8010/v2/models/search/infer"

catalog = json.loads(Path("data/catalog.json").read_text(encoding="utf-8"))
queries = json.loads(Path("data/queries.json").read_text(encoding="utf-8"))
titles = {idx: text for text, idx in catalog.items()}
index = faiss.read_index("data/index.faiss")
assert len(catalog) == len(titles) == index.ntotal == 100000
assert set(titles) == set(range(100000))
assert index.d == 384
assert len(queries) == 20
assert all(q["text"] not in catalog for q in queries)
assert len({q["text"] for q in queries}) == 20
assert all(q["expected_id"] in titles for q in queries)

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    revision=Path("model_revision.txt").read_text().strip(),
    device="cpu",
)


def send(vector):
    return requests.post(URL, json={"inputs": [{
        "name": "EMBEDDING",
        "shape": [len(vector)],
        "datatype": "FP32",
        "data": vector,
    }]}, timeout=30)


def search(text):
    vector = model.encode(text, normalize_embeddings=True)
    response = send(vector.tolist())
    response.raise_for_status()
    output = response.json()["outputs"][0]
    assert output["name"] == "NEIGHBOR_IDS"
    assert output["datatype"] == "INT64"
    assert output["shape"] == [5]
    ids = output["data"]
    assert len(ids) == len(set(ids)) == 5
    assert all(type(idx) is int and idx in titles for idx in ids)
    _, expected = index.search(np.asarray(vector, dtype=np.float32).reshape(1, -1), 5)
    # Compare scores when tied neighbors can appear in different orders.
    if ids != expected[0].tolist():
        actual_scores = [float(index.reconstruct(idx) @ vector) for idx in ids]
        expected_scores = [float(index.reconstruct(int(idx)) @ vector) for idx in expected[0]]
        np.testing.assert_allclose(actual_scores, expected_scores, atol=1e-6, rtol=1e-5)
    return ids


assert send([0.0] * 100).status_code == 400
samples = random.Random(42).sample(list(catalog.items()), 10)
checked = []
for text, idx in samples:
    assert search(text)[0] == idx, f"Self-search failed for ID {idx}"
    checked.append(idx)
    print(f"ID {idx}: OK")

hits = sum(q["expected_id"] in search(q["text"]) for q in queries)
query = "How to install Python packages?"
ids = search(query)
lines = [
    "- Каталог: 100 000 уникальных заголовков и ID; индекс: 100 000 × 384.",
    "- Все 20 отложенных запросов отсутствуют в каталоге.",
    "- Неверная размерность: HTTP 400; следующий корректный запрос успешен.",
    f"- Поиск себя: {len(checked)}/10. Проверенные ID: " + ", ".join(map(str, checked)) + ".",
    f"- Hit@5 через Triton: {hits}/{len(queries)} ({hits / len(queries):.1%}).",
    "- Сетевые ответы проверены на тип, размерность, допустимость ID и соответствие локальному FAISS (с допуском для равных оценок).",
    "",
    f"Запрос: `{query}`",
    "",
    f"Ответ `NEIGHBOR_IDS` (INT64[5]): `{json.dumps(ids)}`",
    "",
]
for rank, idx in enumerate(ids, 1):
    lines.append(f"{rank}. ID {idx}: {titles[idx]}")

path = Path("README.md")
readme = path.read_text(encoding="utf-8")
start = "<!-- CHECKS_START -->"
end = "<!-- CHECKS_END -->"
assert start in readme and end in readme
before = readme.split(start, 1)[0]
after = readme.split(end, 1)[1]
path.write_text(before + start + "\n" + "\n".join(lines) + "\n" + end + after, encoding="utf-8")
print(f"Hit@5: {hits / len(queries):.1%}")
print("All final checks passed. README updated.")

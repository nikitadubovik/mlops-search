import json
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import HfApi

SOURCE = "sentence-transformers/stackexchange-duplicates"
SIZE = 100000

revision_file = Path("dataset_revision.txt")

if not revision_file.exists():
    revision_file.write_text(HfApi().dataset_info(SOURCE).sha)

dataset = load_dataset(
    SOURCE,
    "title-title-pair",
    split="train",
    revision=revision_file.read_text().strip()
)

catalog = {}
queries = []
excluded = set()

for row in dataset:
    a = row["title1"].strip()
    b = row["title2"].strip()

    if not a or not b or a == b:
        continue

    if a in catalog or b in catalog:
        continue

    if a in excluded or b in excluded:
        continue

    catalog[a] = len(catalog)

    if len(queries) < 20:
        queries.append({
            "text": b,
            "expected_id": catalog[a]
        })
        excluded.add(b)

    if len(catalog) == SIZE:
        break

Path("data").mkdir(exist_ok=True)

with open("data/catalog.json", "w", encoding="utf-8") as f:
    json.dump(catalog, f, ensure_ascii=False)

with open("data/queries.json", "w", encoding="utf-8") as f:
    json.dump(queries, f, ensure_ascii=False)

print("Catalog:", len(catalog))
print("Queries:", len(queries))
print("Example:", queries[0])
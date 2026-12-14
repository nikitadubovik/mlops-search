from datasets import load_dataset

dataset = load_dataset(
    "sentence-transformers/stackexchange-duplicates",
    "title-title-pair",
    split="train"
)

print(dataset)

for row in dataset.select(range(5)):
    print(row["title1"])
    print(row["title2"])
    print()
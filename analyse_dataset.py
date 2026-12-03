
import json
from collections import Counter

DATA_PATH = "data/train.jsonl"

with open(DATA_PATH, encoding="utf-8") as f:
    data = [json.loads(line) for line in f]

print("Total examples:", len(data))

labels = Counter(x["label"] for x in data)
print("\nLabel distribution:")
print(labels)

print("\nScore distribution:")
scores = [x["score"] for x in data]

print("Minimum:", min(scores))
print("Maximum:", max(scores))
print("Average:", sum(scores) / len(scores))

print("\nError categories:")

errors = Counter()

for item in data:
    if item["error"]:
        errors[item["error"]] += 1

for error, count in errors.most_common(20):
    print(f"{count}: {error}")

print("\nUnique groups:", len(set(x["group"] for x in data)))

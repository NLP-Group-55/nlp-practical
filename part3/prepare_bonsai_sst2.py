"""Prepare paired SST-2 evaluation splits and fixed demonstration sets."""

import argparse
import json
from pathlib import Path
import random


def load_rows(split, arrow_root):
    if arrow_root:
        from datasets import Dataset

        matches = list(arrow_root.rglob(f"sst2-{split}.arrow"))
        if len(matches) != 1:
            raise ValueError(f"Expected one cached SST-2 {split} file in {arrow_root}; found {len(matches)}.")
        data = Dataset.from_file(str(matches[0]))
        if tuple(data.features["label"].names) != ("negative", "positive"):
            raise ValueError("Unexpected SST-2 label order.")
        return [
            {"id": row["idx"], "text": row["sentence"], "label": row["label"]}
            for row in data
        ]

    from data_loader import load_sst2_split

    texts, labels, names, _ = load_sst2_split(split)
    if tuple(names) != ("negative", "positive"):
        raise ValueError(f"Unexpected SST-2 labels: {names}")
    return [
        {"id": index, "text": text, "label": label}
        for index, (text, label) in enumerate(zip(texts, labels, strict=True))
    ]


def text_key(row):
    return " ".join(row["text"].casefold().split())


def sample_balanced(rows, per_label, seed):
    rng = random.Random(seed)
    negative = rng.sample([row for row in rows if row["label"] == 0], per_label)
    positive = rng.sample([row for row in rows if row["label"] == 1], per_label)
    return [row for pair in zip(negative, positive, strict=True) for row in pair]


def prepare(train, validation, dev_per_label):
    if len(train) != 67_349 or len(validation) != 872:
        raise ValueError("Expected the official SST-2 train and validation splits.")
    validation_keys = {text_key(row) for row in validation}
    unique_rows, conflicting = {}, set()
    for row in train:
        key = text_key(row)
        if not key or key in validation_keys:
            continue
        first = unique_rows.setdefault(key, row)
        if first["label"] != row["label"]:
            conflicting.add(key)
    pool = [row for key, row in unique_rows.items() if key not in conflicting]
    development = sample_balanced(pool, dev_per_label, seed=42)
    dev_ids = {row["id"] for row in development}
    pool = [row for row in pool if row["id"] not in dev_ids]
    demonstrations = {}
    for seed in (42, 7, 123):
        examples = sample_balanced(pool, 2, seed)
        demonstrations[str(seed)] = examples
        selected = {row["id"] for row in examples}
        pool = [row for row in pool if row["id"] not in selected]
    return {
        "dataset": "stanfordnlp/sst2", "development_seed": 42,
        "development": development, "validation": validation,
        "demonstrations": demonstrations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrow-root", type=Path, help="Use existing SST-2 Arrow files offline.")
    parser.add_argument("--dev-per-label", type=int, default=64)
    parser.add_argument("--output", type=Path, default=Path("results/part3/bonsai/sst2-input.json"))
    args = parser.parse_args()
    if args.dev_per_label < 1:
        parser.error("--dev-per-label must be positive.")
    prepared = prepare(load_rows("train", args.arrow_root), load_rows("validation", args.arrow_root), args.dev_per_label)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(prepared, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(prepared['development'])} development examples, {len(prepared['validation'])} official validation examples → {args.output}")


if __name__ == "__main__":
    main()

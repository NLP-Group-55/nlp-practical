"""Draw one reusable, balanced LoRA training sample from cached SST-2 train."""

import argparse
import hashlib
import json
from pathlib import Path

from .bonsai_prompting import ROOT, write_json
from .prepare_bonsai_sst2 import load_rows, sample_balanced, text_key

LORA_ROOT = ROOT.with_name("bonsai_lora")
SEED = 42


def training_pool(train, reference):
    held_out = reference["validation"] + reference["development"]
    excluded = {text_key(row) for row in held_out}
    unique_rows, conflicting = {}, set()
    for row in train:
        key = text_key(row)
        if not key or key in excluded:
            continue
        first = unique_rows.setdefault(key, row)
        if first["label"] != row["label"]:
            conflicting.add(key)
    return [row for key, row in unique_rows.items() if key not in conflicting]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrow-root", required=True, type=Path)
    parser.add_argument("--reference", type=Path, default=ROOT / "sst2-input.json")
    parser.add_argument("--output", type=Path, default=LORA_ROOT / "train.json")
    parser.add_argument("--per-label", type=int, default=500)
    args = parser.parse_args()
    if args.per_label < 1:
        parser.error("--per-label must be positive.")
    source = args.reference.read_bytes()
    reference = json.loads(source)
    train, validation = (load_rows(split, args.arrow_root) for split in ("train", "validation"))
    if len(train) != 67_349 or len(validation) != 872 or validation != reference["validation"]:
        raise ValueError("The cached SST-2 splits differ from the prompting experiment.")
    pool = training_pool(train, reference)
    rows = sample_balanced(pool, args.per_label, SEED)
    output = {
        "dataset": reference["dataset"],
        "split": "train",
        "seed": SEED,
        "class_counts": {"negative": args.per_label, "positive": args.per_label},
        "eligible_unique_reviews": len(pool),
        "reference_sha256": hashlib.sha256(source).hexdigest(),
        "manifest": rows,
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.output.exists() and json.loads(args.output.read_bytes()) != output:
        raise ValueError(f"Existing training manifest differs: {args.output}. Use a fresh path.")
    write_json(args.output, output)
    print(f"{len(rows)} balanced reviews from {len(pool):,} eligible SST-2 train reviews → {args.output}")


if __name__ == "__main__":
    main()

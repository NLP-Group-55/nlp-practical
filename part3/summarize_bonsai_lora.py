"""Verify paired alignment and report the eight Bonsai LoRA evaluations."""

import argparse
import json
from pathlib import Path
import re

import numpy as np

from .bonsai_prompting import ROOT, write_json
from .prepare_bonsai_lora_sst2 import LORA_ROOT
from .summarize_bonsai import contrasts, macro_f1

PAIRS = [(rank, epoch) for rank in (2, 4, 8, 16) for epoch in (1, 3)]


def collect(output, baseline_path):
    baseline = json.loads(baseline_path.read_bytes())
    base_meta = baseline["metadata"]
    if len(baseline["predictions"]) != 872 or base_meta["setting"]["name"] != "zero-shot":
        raise ValueError("The reference must be the 872-review zero-shot Bonsai 2B baseline.")
    reports = {"zero-shot": baseline}
    protocol = None
    missing = []
    for rank, epoch in PAIRS:
        name = f"rank-{rank}-epoch-{epoch}"
        path = output / "validation" / f"{name}.json"
        report = json.loads(path.read_bytes()) if path.exists() else {}
        if "metrics" not in report:
            missing.append(name)
            continue
        meta = report["metadata"]
        if (
            meta["rank"] != rank or meta["epoch"] != epoch
            or meta["model_revision"] != base_meta["model_revision"]
            or meta["reference_sha256"] != base_meta["input_sha256"]
            or meta["sampler"] != base_meta["sampler"]
            or meta["setting"] != "zero-shot"
        ):
            raise ValueError(f"Evaluation conditions differ from the baseline in {path}.")
        run_protocol = {
            key: meta[key] for key in (
                "train_sha256", "seed", "train_examples", "batch_size", "learning_rate",
                "weight_decay", "optimizer", "scaling", "target", "objective", "runtime",
            )
        }
        if protocol is None:
            protocol = run_protocol
        elif protocol != run_protocol:
            raise ValueError(f"Training protocol differs for {name}.")
        reports[name] = report
    return reports, missing, protocol


def training_stats(meta):
    history = meta["training_history"]
    return {
        "trainable_parameters": meta["trainable_parameters"],
        "training_seconds": sum(entry["seconds"] for entry in history),
        "peak_mlx_bytes": max(entry["peak_mlx_bytes"] for entry in history),
        "training_label_loss": history[-1]["label_loss"],
    }


def first_letter_f1(report):
    labels, predictions = [], []
    for row in report["predictions"]:
        match = re.match(r"^\s*([AB])(?=\W|$)", row["completion"])
        labels.append(row["label"])
        predictions.append("AB".index(match[1]) if match else -1)
    return float(macro_f1(np.asarray(labels), np.asarray(predictions)))


def present(reports, values, missing, protocol, first_letter):
    baseline = reports["zero-shot"]["metrics"]
    by_treatment = {value["target"]: value for value in values if value["control"] == "zero-shot"}
    lines = [
        "# Bonsai 2B LoRA on SST-2",
        "",
        "All scores use the same 872 official validation reviews, the original A/B zero-shot prompt, and greedy decoding.",
    ]
    if protocol:
        lines += [
            f"The training sample contains {protocol['train_examples']:,} balanced reviews drawn from SST-2 train "
            f"with seed {protocol['seed']}. Matching normalized texts from development and official validation were excluded.",
            f"The original 2-bit weights stayed frozen. LoRA updated the {protocol['target']} with effective scale "
            f"{protocol['scaling']}, batch size {protocol['batch_size']}, and {protocol['optimizer']} at learning rate "
            f"{protocol['learning_rate']:g} and weight decay {protocol['weight_decay']:g}.",
        ]
    lines += [
        "The loss scores only the next-token target letter. Validation counts invalid responses as wrong.",
        "",
        "Training time is cumulative through each checkpoint. Peak MLX memory covers training and excludes the validation pass. Paired 95% intervals use 2,000 label-stratified bootstrap samples of the same reviews.",
        "",
        "| Model | Epoch | Trainable parameters | Macro-F1 | Accuracy | Invalid | Training | Peak MLX memory | Δ F1 points (95% interval) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Untuned | — | — | {baseline['macro_f1']:.4f} | {baseline['accuracy']:.2%} | {baseline['invalid_rate']:.2%} | — | — | — |",
    ]
    for name, value in by_treatment.items():
        run = reports[name]
        meta, metrics = run["metadata"], run["metrics"]
        stats = training_stats(meta)
        low, high = value["interval"]
        lines.append(
            f"| Rank {meta['rank']} | {meta['epoch']} | {stats['trainable_parameters']:,} "
            f"| {metrics['macro_f1']:.4f} | {metrics['accuracy']:.2%} | {metrics['invalid_rate']:.2%} "
            f"| {stats['training_seconds']:.1f} s | {stats['peak_mlx_bytes'] / 2**30:.2f} GiB "
            f"| {100 * value['delta_macro_f1']:+.2f} ({100 * low:+.2f} to {100 * high:+.2f}) |"
        )
    if missing:
        lines += ["", f"Pending runs — {', '.join(missing)}."]
    lines += [
        "", "## First-letter diagnostic", "",
        "This post hoc check scores the initial standalone A or B in the decoded completion. "
        "For example, `B. Positive` contributes a B here and is invalid under the strict scoring rule.",
        "", "| Configuration | First-letter macro-F1 |", "| --- | ---: |",
    ]
    lines += [f"| {name} | {value:.4f} |" for name, value in first_letter.items()]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=LORA_ROOT)
    parser.add_argument("--baseline", type=Path, default=ROOT / "validation" / "zero-shot.json")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    reports, missing, protocol = collect(args.output, args.baseline)
    if missing and not args.allow_partial:
        parser.error(f"Pending runs: {', '.join(missing)}")
    comparisons = [(name, "zero-shot") for name in reports if name != "zero-shot"]
    for rank in (2, 4, 8, 16):
        rank_pair = (f"rank-{rank}-epoch-3", f"rank-{rank}-epoch-1")
        if all(name in reports for name in rank_pair):
            comparisons.append(rank_pair)
    values = contrasts(reports, comparisons, resamples=2_000)
    first_letter = {name: first_letter_f1(report) for name, report in reports.items()}
    suffix = "-partial" if missing else ""
    summary = present(reports, values, missing, protocol, first_letter)
    (args.output / f"summary{suffix}.md").write_text(summary, encoding="utf-8")
    result = {
        "examples": len(reports["zero-shot"]["predictions"]), "paired_alignment_verified": True,
        "baseline": reports["zero-shot"]["metrics"], "pending": missing, "comparisons": values,
        "training_protocol": protocol, "first_letter_macro_f1": first_letter,
        "runs": {name: {**report["metrics"], **training_stats(report["metadata"])}
                 for name, report in reports.items() if name != "zero-shot"},
    }
    write_json(args.output / f"summary{suffix}.json", result)
    print(summary, end="")


if __name__ == "__main__":
    main()

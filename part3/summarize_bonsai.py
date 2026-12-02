"""Summarize Bonsai SST-2 results and paired uncertainty."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from .bonsai_prompting import ROOT, SCREEN, validation_settings


def load_stage(output, stage, names, allow_partial):
    reports, pending = {}, []
    for name in names:
        path = output / stage / f"{name}.json"
        report = json.loads(path.read_bytes()) if path.is_file() else {}
        if "metrics" not in report:
            if allow_partial:
                pending.append(name)
                continue
            raise ValueError(f"{stage}/{name} is still in progress.")
        reports[name] = report
    return reports, pending


def predictions(report):
    return np.asarray([
        -1 if row["prediction"] is None else row["prediction"] for row in report["predictions"]
    ])


def macro_f1(gold, labels):
    scores = []
    for label in (0, 1):
        expected = gold == label
        actual = labels == label
        numerator = 2 * np.sum(expected & actual, axis=-1)
        denominator = np.sum(expected, axis=-1) + np.sum(actual, axis=-1)
        scores.append(np.divide(
            numerator, denominator, where=denominator != 0, out=np.zeros_like(numerator, dtype=float),
        ))
    return (scores[0] + scores[1]) / 2


def contrasts(reports, comparisons, resamples):
    reference_rows = reports["zero-shot"]["predictions"]
    reference = [(row["id"], row["label"]) for row in reference_rows]
    for name, run in reports.items():
        if [(row["id"], row["label"]) for row in run["predictions"]] != reference:
            raise ValueError(f"Mismatched SST-2 examples or labels in {name}.")
    gold = np.asarray([row["label"] for row in reference_rows])
    rng = np.random.default_rng(42)
    bootstraps = []
    for label in (0, 1):
        indices = np.flatnonzero(gold == label)
        bootstraps.append(rng.choice(indices, size=(resamples, len(indices)), replace=True))
    sample = np.concatenate(bootstraps, axis=1)
    parsed = {name: predictions(report) for name, report in reports.items()}
    boot_f1 = {name: macro_f1(gold[sample], labels[sample]) for name, labels in parsed.items()}
    values = []
    for target, control in comparisons:
        right, left = parsed[target], parsed[control]
        both_valid = (right >= 0) & (left >= 0)
        delta = reports[target]["metrics"]["macro_f1"] - reports[control]["metrics"]["macro_f1"]
        low, high = np.quantile(boot_f1[target] - boot_f1[control], (0.025, 0.975))
        values.append({
            "target": target, "control": control, "delta_macro_f1": delta,
            "interval": [float(low), float(high)], "pairs_with_valid_answers": int(both_valid.sum()),
            "flips": int(((right != left) & both_valid).sum()),
        })
    return values


def present(reports, values):
    lines = [
        "| Run | Macro-F1 | Accuracy | Invalid | Cap hits | Generation | Median per review |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, report in reports.items():
        m = report["metrics"]
        lines.append(
            f"| {name} | {m['macro_f1']:.4f} | {m['accuracy']:.2%} | {m['invalid_rate']:.2%} "
            f"| {m['cap_hits']} | {m['generation_seconds']:.1f} s | {m['median_review_seconds']:.3f} s |"
        )
    runs = [report["metrics"]["macro_f1"] for name, report in reports.items() if name.startswith("sampled-")]
    if len(runs) > 1:
        lines.extend([
            "", f"Across {len(runs)} sampling seeds, macro-F1 was {mean(runs):.4f} ± {stdev(runs):.4f} (sample SD).",
        ])
    lines.extend([
        "",
        "| Treatment | Control | Δ macro-F1 points | Paired 95% interval | Answer flips among valid pairs |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for value in values:
        low, high = value["interval"]
        lines.append(
            f"| {value['target']} | {value['control']} | {100 * value['delta_macro_f1']:+.2f} "
            f"| [{100 * low:+.2f}, {100 * high:+.2f}] "
            f"| {value['flips']}/{value['pairs_with_valid_answers']} |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "validation"))
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--allow-partial", action="store_true", help="Summarize completed runs and list pending runs.")
    args = parser.parse_args()
    screen = args.stage == "screen"
    settings = SCREEN if screen else validation_settings(args.output)
    reports, pending = load_stage(args.output, args.stage, [setting.name for setting in settings], args.allow_partial)
    if "zero-shot" not in reports:
        parser.error("Complete the zero-shot baseline before summarizing a stage.")
    comparisons = [
        ("thinking-128", "sampled-42"), ("4b-zero-shot", "zero-shot"),
        ("zero-shot-answer-cue", "zero-shot"),
    ]
    if screen:
        comparisons.extend([
            ("no-mistakes", "zero-shot"), ("make-mistakes", "zero-shot"), ("sol-high", "zero-shot"),
            ("two-shot", "zero-shot"), ("four-shot", "zero-shot"), ("four-shot", "two-shot"),
            ("four-shot-reverse", "four-shot"), ("four-shot-choice-7", "four-shot"),
            ("four-shot-choice-123", "four-shot"),
        ])
    else:
        comparisons += [(name, "zero-shot") for name in ("no-mistakes", "sol-high", "two-shot", "four-shot") if name in reports]
        comparisons.append(("four-shot", "two-shot"))
        comparisons += [(name, "four-shot") for name in reports if name.startswith("four-shot-")]
        few_shot_4b = [name for name in reports if name.startswith("4b-") and name != "4b-zero-shot"]
        for name in few_shot_4b:
            comparisons.extend([(name, name.removeprefix("4b-")), (name, "4b-zero-shot")])
    comparisons.extend((f"sampled-{seed}", "zero-shot") for seed in (42, 7, 123))
    comparisons = [(target, control) for target, control in comparisons if target in reports and control in reports]
    values = contrasts(reports, comparisons, resamples=2_000)
    title = "Development screen" if screen else "Official validation"
    progress = ""
    if pending:
        title += " (in progress)"
        progress = f"Pending runs — {', '.join(pending)}.\n\n"
    body = present(reports, values)
    text = (
        f"# Bonsai SST-2 prompting · {title}\n\n"
        "Invalid completions count as wrong. The intervals use 2,000 paired, label-stratified bootstrap samples. "
        "They describe example-level uncertainty and do not adjust for multiple comparisons. "
        "Generation time excludes initial model loading.\n\n"
        f"{progress}"
        f"{body}\n"
    )
    suffix = "-partial" if pending else ""
    output = args.output / f"{args.stage}{suffix}.md"
    output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

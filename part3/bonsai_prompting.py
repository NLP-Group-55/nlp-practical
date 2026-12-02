"""Run the SST-2 zero-shot and few-shot Bonsai comparisons with local MLX models."""

import argparse
from dataclasses import asdict, dataclass, replace
import fcntl
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

BASE_INSTRUCTION = "Classify the overall sentiment of this movie review."
SOL_INSTRUCTION = (
    "Classify the sentiment expressed by this movie-review excerpt. Decide whether the reviewer's "
    "overall evaluation of the movie or the aspect described is favorable or unfavorable. Read the "
    "phrase as a whole, taking negation and contrast into account. If it mixes praise and criticism, "
    "choose the sentiment that best captures its main judgment."
)
INSTRUCTIONS = {
    "baseline": BASE_INSTRUCTION,
    "no-mistakes": f"{BASE_INSTRUCTION} Make no mistakes.",
    "make-mistakes": f"{BASE_INSTRUCTION} Make mistakes.",
    "sol-high": SOL_INSTRUCTION,
}
LABELS = ("A", "B")
SAMPLER = {
    "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5,
    "presence_context_size": 64, "repetition_penalty": 1.0,
}
ROOT = Path("results/part3/bonsai")


@dataclass(frozen=True)
class Setting:
    name: str
    size: str = "2b"
    instruction: str = "baseline"
    shots: int = 0
    demo_seed: int = 42
    reverse: bool = False
    temperature: float = 0.0
    generation_seed: int = 42
    thinking_budget: int | None = None


BASE = Setting("zero-shot")
FEW_SHOT = (Setting("two-shot", shots=2), Setting("four-shot", shots=4))
FOUR_SHOT_VARIANTS = (
    Setting("four-shot-reverse", shots=4, reverse=True),
    Setting("four-shot-choice-7", shots=4, demo_seed=7),
    Setting("four-shot-choice-123", shots=4, demo_seed=123),
)
SAMPLED = tuple(Setting(f"sampled-{seed}", temperature=0.7, generation_seed=seed) for seed in (42, 7, 123))
THINKING = replace(SAMPLED[0], name="thinking-128", thinking_budget=128)
LARGER = Setting("4b-zero-shot", size="4b")
ANSWER_CUE = Setting("zero-shot-answer-cue")
SCREEN = (
    BASE,
    Setting("no-mistakes", instruction="no-mistakes"),
    Setting("make-mistakes", instruction="make-mistakes"),
    Setting("sol-high", instruction="sol-high"),
    *FEW_SHOT,
    *FOUR_SHOT_VARIANTS,
    *SAMPLED,
    THINKING,
    LARGER,
    ANSWER_CUE,
)


def demonstrations(data, setting):
    demos = data["demonstrations"][str(setting.demo_seed)][:setting.shots]
    return demos[::-1] if setting.reverse else demos


def text_prompt(row, demos, setting):
    opening = f"{INSTRUCTIONS[setting.instruction]}\nA. Negative\nB. Positive\nReply with only A or B."
    blocks = [f"Review: {demo['text']}\nAnswer: {LABELS[demo['label']]}" for demo in demos]
    target = f"Review: {row['text']}"
    if setting == ANSWER_CUE:
        target += "\nAnswer:"
    return "\n\n".join([opening, *blocks, target])


def parse_answer(text, thinking):
    if thinking:
        _, separator, text = text.rpartition("</think>")
        if not separator:
            return None
    letter = text.strip()
    return LABELS.index(letter) if letter in LABELS else None


def score(rows):
    f1 = []
    for label in (0, 1):
        correct = sum(row["label"] == row["prediction"] == label for row in rows)
        gold = sum(row["label"] == label for row in rows)
        predicted = sum(row["prediction"] == label for row in rows)
        f1.append(2 * correct / (gold + predicted) if gold + predicted else 0.0)
    elapsed = sum(row["seconds"] for row in rows)
    return {
        "examples": len(rows), "macro_f1": sum(f1) / 2,
        "accuracy": sum(row["label"] == row["prediction"] for row in rows) / len(rows),
        "invalid_rate": sum(row["prediction"] is None for row in rows) / len(rows),
        "cap_hits": sum(row["cap_hit"] for row in rows),
        "generation_seconds": elapsed, "reviews_per_second": len(rows) / elapsed,
        "median_review_seconds": median(row["seconds"] for row in rows),
        "mean_completion_tokens": sum(row["completion_tokens"] for row in rows) / len(rows),
    }


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def model_revision(path):
    metadata = path / ".cache/huggingface/download/model.safetensors.metadata"
    if metadata.is_file():
        return metadata.read_text(encoding="utf-8").splitlines()[0]
    return None


def run_setting(model, processor, setting, data, rows, report, checkpoint):
    import mlx.core as mx
    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template

    demos = demonstrations(data, setting)
    thinking = setting.thinking_budget is not None
    cap = setting.thinking_budget + 32 if thinking else 12
    predictions = report["predictions"]
    for index in range(len(predictions), len(rows)):
        row = rows[index]
        # Seed by example so interrupted runs and paired treatments use the same draws.
        mx.random.seed(setting.generation_seed + row["id"])
        start = perf_counter()
        prompt = apply_chat_template(
            processor, model.config, text_prompt(row, demos, setting),
            num_images=0, enable_thinking=thinking,
        )
        result = generate(
            model, processor, prompt, max_tokens=cap, temperature=setting.temperature,
            enable_thinking=thinking, thinking_budget=setting.thinking_budget, verbose=False,
            **SAMPLER,
        )
        elapsed = perf_counter() - start
        predictions.append({
            "id": row["id"], "label": row["label"], "prediction": parse_answer(result.text, thinking),
            "completion": result.text, "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.generation_tokens, "seconds": elapsed,
            "cap_hit": result.generation_tokens >= cap,
        })
        if (index + 1) % 32 == 0:
            write_json(checkpoint, report)
        if (index + 1) % 128 == 0 and index + 1 < len(rows):
            print(f"  {setting.name}: {index + 1}/{len(rows)} reviews", flush=True)
    report["metrics"] = score(predictions)
    write_json(checkpoint, report)
    metrics = report["metrics"]
    print(f"  {setting.name}: F1 {metrics['macro_f1']:.4f}, invalid {metrics['invalid_rate']:.1%}, {metrics['generation_seconds']:.1f}s", flush=True)


def validation_settings(output, digest=None):
    available = {setting.name: setting for setting in SCREEN}
    scores = {}
    for setting in SCREEN:
        report = json.loads((output / "screen" / f"{setting.name}.json").read_bytes())
        if digest and report["metadata"]["input_sha256"] != digest:
            raise ValueError(f"Development run {setting.name} used a different input file.")
        scores[setting.name] = report["metrics"]["macro_f1"]
    best_instruction = max(("zero-shot", "no-mistakes", "sol-high"), key=scores.__getitem__)
    best_few_shot = max((*FEW_SHOT, *FOUR_SHOT_VARIANTS), key=lambda setting: scores[setting.name])
    shortlist = [BASE]
    if best_instruction != BASE.name:
        shortlist.append(available[best_instruction])
    if best_instruction != "sol-high":
        shortlist.append(available["sol-high"])
    shortlist.extend([ANSWER_CUE, *FEW_SHOT])
    if best_few_shot not in FEW_SHOT:
        shortlist.append(best_few_shot)
    shortlist.extend([
        *SAMPLED, LARGER, replace(best_few_shot, name=f"4b-{best_few_shot.name}", size="4b"), THINKING,
    ])
    return shortlist


def run_stage(args, data, digest):
    from importlib.metadata import version

    from mlx_vlm import load

    stage = args.stage
    rows = data["validation" if stage == "validation" else "development"]
    settings = validation_settings(args.output, digest) if stage == "validation" else SCREEN
    if args.only:
        available = {setting.name: setting for setting in settings}
        unknown = set(args.only) - available.keys()
        if unknown:
            raise ValueError(f"Unknown {stage} settings: {', '.join(sorted(unknown))}")
        settings = [available[name] for name in dict.fromkeys(args.only)]
    directory = args.output / stage
    directory.mkdir(parents=True, exist_ok=True)
    runtime = {name: version(name) for name in ("mlx", "mlx-vlm")}
    current_size = None
    model, processor = None, None
    for setting in settings:
        checkpoint = directory / f"{setting.name}.json"
        model_path = args.models_dir / f"bonsai-2-{setting.size}"
        meta = {
            "setting": asdict(setting), "input_sha256": digest, "stage": stage,
            "model_revision": model_revision(model_path), "runtime": runtime,
            "instruction_text": INSTRUCTIONS[setting.instruction], "sampler": SAMPLER,
            "demonstrations": demonstrations(data, setting),
        }
        report = {"metadata": meta, "predictions": []}
        if checkpoint.is_file():
            report = json.loads(checkpoint.read_bytes())
            if report["metadata"] != meta:
                raise ValueError(f"Existing run settings differ in {checkpoint}. Use a fresh output directory.")
            if "metrics" in report:
                continue
        if current_size != setting.size:
            del model, processor
            model, processor = load(str(model_path))
            current_size = setting.size
        print(f"{stage}: {setting.name} on {len(rows)} reviews", flush=True)
        run_setting(model, processor, setting, data, rows, report, checkpoint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "validation"))
    parser.add_argument("--models-dir", type=Path, required=True, help="Directory with bonsai-2-2b and bonsai-2-4b.")
    parser.add_argument("--input", type=Path, default=ROOT / "sst2-input.json")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--only", nargs="+", help="Run only the named settings, in the given order.")
    args = parser.parse_args()
    source = args.input.read_bytes()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"A run already owns {args.output}.")
        run_stage(args, json.loads(source), hashlib.sha256(source).hexdigest())


if __name__ == "__main__":
    main()

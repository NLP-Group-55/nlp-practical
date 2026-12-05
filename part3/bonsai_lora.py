"""Train and evaluate adapter-only Bonsai 2B LoRA checkpoints on SST-2."""

import argparse
import fcntl
import hashlib
from importlib.metadata import version
import json
from math import isfinite, sqrt
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
from mlx_vlm import load
from mlx_vlm.prompt_utils import apply_chat_template

from .bonsai_prompting import BASE, LABELS, ROOT, SAMPLER, model_revision, run_setting, text_prompt, write_json
from .prepare_bonsai_lora_sst2 import LORA_ROOT, SEED

RANKS = (2, 4, 8, 16)
CHECKPOINT_EPOCHS = (1, 3)
BATCH_SIZE = 4
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01
TARGETS = 4


class FrozenProjectionAdapter(nn.Module):
    """Add a rank-r update, scaled by one, to a frozen packed linear projection."""

    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        output, packed_input = base.weight.shape
        in_features = packed_input * (32 // base.bits)
        bound = 1 / sqrt(in_features)
        self.adapter_a = mx.random.uniform(-bound, bound, (in_features, rank))
        self.adapter_b = mx.zeros((rank, output))

    def __call__(self, inputs):
        correction = (inputs.astype(mx.float32) @ self.adapter_a) @ self.adapter_b
        return self.base(inputs) + correction.astype(inputs.dtype)


def set_adapters(language, blocks, original, rank):
    mx.random.seed(SEED)
    for block, base in zip(blocks, original, strict=True):
        block.mlp.down_proj = FrozenProjectionAdapter(base, rank)
    language.freeze()
    for block in blocks:
        block.mlp.down_proj.unfreeze(recurse=False, keys=["adapter_a", "adapter_b"])
    adapters = tree_flatten(language.trainable_parameters())
    if len(adapters) != 2 * len(blocks) or any("adapter_" not in name for name, _ in adapters):
        raise ValueError("Training would update parameters outside the LoRA adapters.")
    return sum(value.size for _, value in adapters)


def tokenize_rows(rows, model, processor):
    tokenizer = processor.tokenizer
    labels = [tokenizer.encode(label, add_special_tokens=False) for label in LABELS]
    if any(len(tokens) != 1 for tokens in labels):
        raise ValueError("Both answer letters must tokenize to one token.")
    examples = []
    for row in rows:
        prompt = apply_chat_template(
            processor, model.config, text_prompt(row, [], BASE),
            num_images=0, enable_thinking=False,
        )
        tokens = tokenizer.encode(prompt, add_special_tokens=False)
        answer = LABELS[row["label"]]
        label = labels[row["label"]][0]
        if tokenizer.encode(prompt + answer, add_special_tokens=False) != tokens + [label]:
            raise ValueError(f"Answer-token boundary differs for review {row['id']}.")
        examples.append((tokens, label))
    return examples


def epoch_batches(examples, epoch, pad):
    indices = list(range(len(examples)))
    random.Random(SEED + epoch - 1).shuffle(indices)
    for offset in range(0, len(indices), BATCH_SIZE):
        batch = [examples[i] for i in indices[offset:offset + BATCH_SIZE]]
        width = max(len(tokens) for tokens, _ in batch)
        yield (
            mx.array([tokens + [pad] * (width - len(tokens)) for tokens, _ in batch]),
            mx.array([len(tokens) - 1 for tokens, _ in batch]),
            mx.array([label for _, label in batch]),
        )


def output_token_loss(language, batch):
    inputs, final_positions, targets = batch
    logits = language(inputs).logits[mx.arange(inputs.shape[0]), final_positions]
    return nn.losses.cross_entropy(logits.astype(mx.float32), targets, reduction="mean")


def load_adapter(language, path):
    expected = {name: arr.shape for name, arr in tree_flatten(language.trainable_parameters())}
    weights = mx.load(str(path / "adapter.safetensors"))
    if {name: arr.shape for name, arr in weights.items()} != expected:
        raise ValueError(f"The adapter tensors do not match {path}.")
    language.load_weights(list(weights.items()), strict=False)


def save_epoch(path, language, optimizer, metadata, history):
    with TemporaryDirectory(dir=path.parent) as temp:
        working = Path(temp) / "epoch"
        working.mkdir()
        mx.save_safetensors(str(working / "adapter.safetensors"), dict(tree_flatten(language.trainable_parameters())))
        if history[-1]["epoch"] < CHECKPOINT_EPOCHS[-1]:
            mx.save_safetensors(str(working / "optimizer.safetensors"), dict(tree_flatten(optimizer.state)))
        write_json(working / "training.json", {"metadata": metadata, "history": history})
        working.rename(path)


def train_rank(language, examples, pad, rank_dir, metadata, epochs):
    optimizer = optim.AdamW(learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    history = []
    completed = sorted(rank_dir.glob("epoch-?"))
    if completed:
        latest = completed[-1]
        record = json.loads((latest / "training.json").read_bytes())
        if record["metadata"] != metadata:
            raise ValueError(f"Existing training settings differ in {latest}.")
        history = record["history"]
        if history[-1]["epoch"] >= epochs:
            return
        load_adapter(language, latest)
        optimizer.state = tree_unflatten(list(mx.load(str(latest / "optimizer.safetensors")).items()))
    language.train()
    loss_and_gradients = nn.value_and_grad(language, output_token_loss)
    for epoch in range(len(history) + 1, epochs + 1):
        mx.reset_peak_memory()
        started = perf_counter()
        total_loss = 0.0
        for i, batch in enumerate(epoch_batches(examples, epoch, pad), 1):
            loss, gradients = loss_and_gradients(language, batch)
            optimizer.update(language, gradients)
            mx.eval(loss, language.trainable_parameters(), optimizer.state)
            loss_value = loss.item()
            if not isfinite(loss_value):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}, step {i}.")
            total_loss += loss_value * batch[0].shape[0]
            if i % 100 == 0:
                print(f"  rank {metadata['rank']}, epoch {epoch}: {min(i * BATCH_SIZE, len(examples))}/{len(examples)} training reviews", flush=True)
        result = {
            "epoch": epoch,
            "seconds": perf_counter() - started,
            "peak_mlx_bytes": mx.get_peak_memory(),
            "label_loss": total_loss / len(examples),
        }
        history.append(result)
        save_epoch(rank_dir / f"epoch-{epoch}", language, optimizer, metadata, history)
        print(f"  rank {metadata['rank']}, epoch {epoch} saved: {result['seconds']:.1f}s, label loss {result['label_loss']:.4f}", flush=True)


def evaluate_epoch(model, processor, reference, path, output, metadata, epoch):
    training = json.loads((path / "training.json").read_bytes())
    if training["metadata"] != metadata:
        raise ValueError(f"Existing training settings differ in {path}.")
    name = f"rank-{metadata['rank']}-epoch-{epoch}"
    destination = output / f"{name}.json"
    adapter_digest = hashlib.sha256((path / "adapter.safetensors").read_bytes()).hexdigest()
    config = {
        **metadata, "epoch": epoch, "training_history": training["history"],
        "adapter_sha256": adapter_digest, "sampler": SAMPLER, "setting": "zero-shot",
    }
    report = {"metadata": config, "predictions": []}
    if destination.exists():
        report = json.loads(destination.read_bytes())
        if report["metadata"] != config:
            raise ValueError(f"Existing evaluation settings differ in {destination}.")
        if "metrics" in report:
            return
    rows = reference["validation"]
    expected = [(row["id"], row["label"]) for row in rows[:len(report["predictions"])]]
    saved = [(row["id"], row["label"]) for row in report["predictions"]]
    if saved != expected:
        raise ValueError(f"Existing predictions do not match the official validation data in {destination}.")
    load_adapter(model.language_model, path)
    model.eval()
    print(f"  evaluating {name}: {len(saved)}/{len(rows)} reviews already scored", flush=True)
    run_setting(model, processor, BASE, reference, rows, report, destination)
    print(f"  {name} complete: F1 {report['metrics']['macro_f1']:.4f}", flush=True)


def run(args):
    source = args.reference.read_bytes()
    reference = json.loads(source)
    reference_digest = hashlib.sha256(source).hexdigest()
    training_source = args.train.read_bytes()
    training = json.loads(training_source)
    if training["reference_sha256"] != reference_digest or training["seed"] != SEED:
        raise ValueError("Training manifest and prompting reference differ.")
    if len(reference["validation"]) != 872:
        raise ValueError("Expected the 872 official SST-2 validation reviews.")
    model, processor = load(str(args.model))
    language = model.language_model
    blocks = list(language.model.layers[-TARGETS:])
    original = [block.mlp.down_proj for block in blocks]
    if len(blocks) != TARGETS or any(type(base).__name__ != "HadamardQuantizedLinear" for base in original):
        raise ValueError("Expected the packed Bonsai 2B projection layout.")
    rows = training["manifest"]
    examples = tokenize_rows(rows, model, processor) if args.stage != "evaluate" else []
    runtime = {name: version(name) for name in ("mlx", "mlx-vlm")}
    common = {
        "model_revision": model_revision(args.model), "runtime": runtime,
        "reference_sha256": reference_digest, "train_sha256": hashlib.sha256(training_source).hexdigest(),
        "seed": SEED, "train_examples": len(rows), "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
        "optimizer": "AdamW", "scaling": 1, "target": f"last {TARGETS} MLP down projections",
        "objective": "answer token cross-entropy",
    }
    if common["model_revision"] is None:
        raise ValueError("Expected the model's cached Hugging Face revision metadata.")
    for rank in args.ranks:
        params = set_adapters(language, blocks, original, rank)
        metadata = {**common, "rank": rank, "trainable_parameters": params}
        rank_dir = args.output / "checkpoints" / f"rank-{rank}"
        rank_dir.mkdir(parents=True, exist_ok=True)
        print(f"Rank {rank}, {params:,} trainable parameters, {len(rows):,} training examples", flush=True)
        if args.stage != "evaluate":
            train_rank(language, examples, processor.tokenizer.eos_token_id, rank_dir, metadata, args.epochs)
        if args.stage != "train":
            evaluation_dir = args.output / "validation"
            evaluation_dir.mkdir(exist_ok=True)
            for epoch in CHECKPOINT_EPOCHS:
                if epoch <= args.epochs:
                    evaluate_epoch(model, processor, reference, rank_dir / f"epoch-{epoch}", evaluation_dir, metadata, epoch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "train", "evaluate"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=ROOT / "sst2-input.json")
    parser.add_argument("--train", type=Path, default=LORA_ROOT / "train.json")
    parser.add_argument("--output", type=Path, default=LORA_ROOT)
    parser.add_argument("--ranks", type=int, nargs="+", choices=RANKS, default=RANKS)
    parser.add_argument("--epochs", type=int, choices=CHECKPOINT_EPOCHS, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"A run already owns {args.output}.")
        run(args)


if __name__ == "__main__":
    main()

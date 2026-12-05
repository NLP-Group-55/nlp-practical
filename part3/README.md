# Project 3

[Assignment](project.ipynb) · [Course tutorial](tutorial.ipynb) · [Prompting results](RESULTS.md) · [LoRA results](LORA_RESULTS.md) · [Presentation slides](nlp1-project-3.pptx)

The notebooks, `utils/`, and example scripts in `course_jobs/` come from the [NLP1 course starter at `614502a`](https://github.com/nlp-illc/nlp1-student/tree/614502a53c3f7370a4523fb8e1fd12947c2c3315/part3) under the [Apache 2.0 license](LICENSE). The tutorial uses news topic classification and references the instructor’s data and paths. Our dataset for the project is SST-2, loaded by [`data_loader.py`](../data_loader.py).

## Local setup

From the `nlp/` repo root, with `uv` installed:

```bash
uv sync --locked --project part3
cd part3
uv run --locked jupyter lab
```

Open `project.ipynb` for the assignment or `tutorial.ipynb` for the worked examples. From the repo root, you can also inspect the helper command-line arguments without downloading model weights:

```bash
uv run --locked --project part3 python part3/utils/generate.py --help
uv run --locked --project part3 python part3/utils/fine_tuning.py --help
uv run --locked --project part3 python part3/utils/paraphrase.py --help
```

## Snellius setup

From the repo root on the Snellius login node, with `uv` available:

```bash
uv sync --locked --project part3
mkdir -p results/part3
sbatch part3/run.job -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
```

`run.job` passes its arguments to the Part 3 Python environment. Read the GPU check in `results/part3/slurm-<job-id>.out`. Keep generated data, predictions, and checkpoints under `results/part3/`, which Git ignores.

## Bonsai prompting on SST-2

These commands use Pelta’s MLX environment on an Apple Silicon Mac with Metal access. Run from the `nlp/` repo root. Set `pelta_dir` to the local Pelta checkout, whose `models/` folder contains the `bonsai-2-2b` and `bonsai-2-4b` checkpoints. The runner also works with a Python environment containing MLX 0.32.4 and MLX-VLM 0.7.8 and the two checkpoint directories supplied via `--models-dir`. [Checkpoint revisions](RESULTS.md#setup)

```bash
part3/.venv/bin/python -m part3.prepare_bonsai_sst2 \
  --arrow-root results/validation/sst2/hf-cache/datasets/stanfordnlp___sst2

pelta_dir="$HOME/Projects/Pelta"
HF_HUB_OFFLINE=1 "$pelta_dir/.venv/bin/python" -m part3.bonsai_prompting \
  screen --models-dir "$pelta_dir/models"
part3/.venv/bin/python -m part3.summarize_bonsai screen

HF_HUB_OFFLINE=1 "$pelta_dir/.venv/bin/python" -m part3.bonsai_prompting \
  validation --models-dir "$pelta_dir/models"
part3/.venv/bin/python -m part3.summarize_bonsai validation
```

Omit `--arrow-root` to load SST-2 through the repo's shared dataset loader. The screen uses 64 examples per label sampled from SST-2 train. Demonstrations are drawn from a separate pool, and normalized duplicate texts are excluded across these sets and official validation. The validation stage evaluates every screened configuration on all 872 official examples. It also evaluates 4B with the same few-shot prompt as the highest-scoring 2B configuration on development.

An answer is valid when the final output is exactly `A` or `B` after trimming whitespace. For thinking mode, the answer must follow the closing thinking delimiter. Invalid answers count as wrong. The thinking comparison holds the seed and sampling settings fixed at `temperature=0.7` and permits a 128-token reasoning budget plus space for the answer. The Sol High instruction was generated from the task description before running the screen. The separate `Answer:` cue test was added after the initial development runs exposed frequent malformed answers.

Per-example completions, checkpoint progress, and summaries are saved under `results/part3/bonsai/`. Rerun the same stage to resume from its last checkpoint. Use `--only` followed by run names to prioritize specific configurations, or `--allow-partial` on the summary command to include the completed runs and list those still pending.

## Fine-tuning Bonsai 2B with LoRA

From the repo root, after preparing the prompting data and running the untuned zero-shot baseline:

```bash
part3/.venv/bin/python -m part3.prepare_bonsai_lora_sst2 \
  --arrow-root results/validation/sst2/hf-cache/datasets/stanfordnlp___sst2

HF_HUB_OFFLINE=1 "$pelta_dir/.venv/bin/python" -m part3.bonsai_lora run \
  --model "$pelta_dir/models/bonsai-2-2b"

part3/.venv/bin/python -m part3.summarize_bonsai_lora
```

The runner freezes the packed 2-bit weights and adapts the last four MLP down projections. It draws a fixed sample of 500 SST-2 training reviews per label. All four ranks (2, 4, 8, and 16) use the same sample, optimizer settings, and batch order. Training scores the next-token target letter. We evaluate checkpoints after epochs 1 and 3 with the original zero-shot prompt and greedy decoding on all 872 official validation reviews.

Training checkpoints, predictions, and the summary are saved under `results/part3/bonsai_lora/`. Repeat the run command to resume. To run only selected ranks, pass `--ranks` followed by their values.

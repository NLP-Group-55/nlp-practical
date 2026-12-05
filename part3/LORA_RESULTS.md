# Bonsai 2B LoRA on SST-2

Rank 16 after three epochs gave the highest strict macro-F1 (**0.4574**), up **6.92 points** from the untuned Bonsai 2B baseline of **0.3882** (paired 95% interval **+4.92 to +9.10**). It took **150.2 seconds** to train at **2.72 GiB** peak MLX allocation and returned invalid answers on **49.08%** of reviews.

The first-letter diagnostic moved from **0.5089** untuned to **0.8631** at rank 16, epoch 3. That checkpoint returned `B. Positive` **331 times**. Its opening letter can be correct even though the completion exceeds the one-letter response format. [Reproduction commands](README.md#fine-tuning-bonsai-2b-with-lora)

All scores use the same 872 official validation reviews, the original A/B zero-shot prompt, and greedy decoding.
The training sample contains 1,000 balanced reviews drawn from SST-2 train with seed 42. Matching normalized texts from development and official validation were excluded.
The original 2-bit weights stayed frozen. LoRA updated the last 4 MLP down projections with effective scale 1, batch size 4, and AdamW at learning rate 0.0001 and weight decay 0.01.
The loss scores only the next-token target letter. Validation counts invalid responses as wrong.

Training time is cumulative through each checkpoint. Peak MLX memory covers training and excludes the validation pass. Paired 95% intervals use 2,000 label-stratified bootstrap samples of the same reviews.

| Model | Epoch | Trainable parameters | Macro-F1 | Accuracy | Invalid | Training | Peak MLX memory | Δ F1 points (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Untuned | — | — | 0.3882 | 34.06% | 61.35% | — | — | — |
| Rank 2 | 1 | 65,536 | 0.3906 | 34.40% | 61.01% | 56.9 s | 2.72 GiB | +0.24 (-0.05 to +0.58) |
| Rank 2 | 3 | 65,536 | 0.3949 | 35.32% | 59.63% | 171.8 s | 2.72 GiB | +0.66 (+0.14 to +1.27) |
| Rank 4 | 1 | 131,072 | 0.3904 | 34.52% | 60.67% | 52.3 s | 2.72 GiB | +0.22 (-0.13 to +0.61) |
| Rank 4 | 3 | 131,072 | 0.4003 | 36.12% | 58.83% | 160.4 s | 2.72 GiB | +1.20 (+0.55 to +1.90) |
| Rank 8 | 1 | 262,144 | 0.4080 | 37.16% | 57.68% | 49.9 s | 2.72 GiB | +1.98 (+1.11 to +2.95) |
| Rank 8 | 3 | 262,144 | 0.4169 | 39.11% | 54.93% | 153.4 s | 2.72 GiB | +2.86 (+1.81 to +4.02) |
| Rank 16 | 1 | 524,288 | 0.4155 | 38.65% | 55.73% | 48.8 s | 2.72 GiB | +2.73 (+1.71 to +3.85) |
| Rank 16 | 3 | 524,288 | 0.4574 | 43.46% | 49.08% | 150.2 s | 2.72 GiB | +6.92 (+4.92 to +9.10) |

## First-letter diagnostic

This post hoc check scores the initial standalone A or B in the decoded completion. For example, `B. Positive` contributes a B here and is invalid under the strict scoring rule.

| Configuration | First-letter macro-F1 |
| --- | ---: |
| zero-shot | 0.5089 |
| rank-2-epoch-1 | 0.8623 |
| rank-2-epoch-3 | 0.8644 |
| rank-4-epoch-1 | 0.8658 |
| rank-4-epoch-3 | 0.8620 |
| rank-8-epoch-1 | 0.8669 |
| rank-8-epoch-3 | 0.8620 |
| rank-16-epoch-1 | 0.8681 |
| rank-16-epoch-3 | 0.8631 |

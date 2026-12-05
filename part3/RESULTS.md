# Project 3 results · Bonsai prompting on SST-2

Bonsai 4B zero-shot gave the highest official validation macro-F1 (**0.9126**). Bonsai 2B two-shot achieved **0.8467 macro-F1** with no invalid answers in about 60 seconds. The Project 1 linear SVM scored **0.7790**, and the Project 2 fine-tuned GloVe LSTM averaged **0.8446** across three seeds on the same split. [Prior results](../part2/RESULTS.md)

## Setup

We used the ternary 2-bit MLX checkpoints for Bonsai 2 2B and 4B on Apple Silicon with MLX 0.32.4 and MLX-VLM 0.7.8. The 2B checkpoint is quick enough to screen prompt variants locally. The 4B checkpoint provides a same-family size comparison. [2B checkpoint](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-mlx-2bit/tree/1c6cbae21f8c38830ce337972b46fdae7b18eaaa) · [4B checkpoint](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-mlx-2bit/tree/dff2caaa23fa8706164c44c10f1b58feb405f76a)

The development screen used 128 balanced examples from SST-2 train. Demonstrations came from a separate pool of training examples. We excluded normalized text duplicates between the development, demonstration, and official validation sets. All 16 validation configurations used the same 872 official reviews. The development screen selected the few-shot prompt for the matched 4B comparison. [Reproduction commands](README.md#bonsai-prompting-on-sst-2)

The prompt maps `A` to negative and `B` to positive. After trimming whitespace, we accept exactly one of those letters. For built-in thinking, we score the text after the final thinking delimiter. Invalid outputs count as wrong. The 2B thinking comparison uses a 128-token reasoning budget and the same sampling settings and seed as the thinking-off control. Generation times exclude initial model loading. Paired 95% intervals use 2,000 label-stratified bootstrap samples and are pointwise.

## Findings

- **Instruction and answer format.** The plain 2B zero-shot prompt returned an invalid answer on 61.35% of validation reviews. Adding “Make no mistakes” improved macro-F1 by 3.57 points. The Sol High instruction and the `Answer:` cue improved the score by 3.49 and 3.26 points, respectively. Adding “Make mistakes” changed none of the 337 predictions that were valid in both runs. Its higher score came from producing more valid answers.
- **Demonstrations.** The canonical two-shot prompt beat the canonical four-shot prompt by 4.83 macro-F1 points on validation. On official validation, four-shot scores ranged from 0.4757 to 0.8114 across example sets. Reversing the same four examples moved macro-F1 from 0.7985 to 0.7934, a change of −0.50 points (paired 95% interval −2.13 to +1.07).
- **Sampling and thinking.** For the plain 2B zero-shot prompt, temperature 0.7 scored 0.3576 ± 0.0007 across three seeds versus 0.3882 with greedy decoding. Built-in thinking raised the matched sampled score from 0.3570 to 0.8027 and took about 10 times as long.
- **Model size.** At the same four-shot prompt and decoding settings, 4B gained 10.01 macro-F1 points over 2B and took about twice as long. On 4B, adding those four examples changed macro-F1 by −0.11 points (paired 95% interval −2.07 to +1.86).

## Official validation

| Run | Macro-F1 | Accuracy | Invalid | Cap hits | Generation | Median per review |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| zero-shot | 0.3882 | 34.06% | 61.35% | 0 | 58.0 s | 0.066 s |
| no-mistakes | 0.4239 | 43.46% | 46.56% | 0 | 56.0 s | 0.063 s |
| make-mistakes | 0.4135 | 47.13% | 34.63% | 1 | 56.5 s | 0.064 s |
| sol-high | 0.4232 | 44.84% | 43.12% | 21 | 67.5 s | 0.075 s |
| two-shot | 0.8467 | 84.75% | 0.00% | 0 | 60.4 s | 0.070 s |
| four-shot | 0.7985 | 80.16% | 0.00% | 0 | 58.6 s | 0.067 s |
| four-shot-reverse | 0.7934 | 79.70% | 0.11% | 0 | 62.8 s | 0.071 s |
| four-shot-choice-7 | 0.4757 | 57.68% | 0.00% | 0 | 61.4 s | 0.069 s |
| four-shot-choice-123 | 0.8114 | 81.42% | 0.00% | 0 | 57.8 s | 0.066 s |
| sampled-42 | 0.3570 | 29.36% | 66.86% | 1 | 56.5 s | 0.063 s |
| sampled-7 | 0.3574 | 30.05% | 65.02% | 1 | 57.0 s | 0.064 s |
| sampled-123 | 0.3584 | 30.05% | 65.25% | 1 | 57.7 s | 0.065 s |
| thinking-128 | 0.8027 | 74.08% | 16.40% | 21 | 588.0 s | 0.710 s |
| 4b-zero-shot | 0.9126 | 91.28% | 0.00% | 0 | 95.1 s | 0.102 s |
| zero-shot-answer-cue | 0.4209 | 41.17% | 51.26% | 0 | 53.2 s | 0.060 s |
| 4b-four-shot-choice-123 | 0.9115 | 91.17% | 0.00% | 0 | 120.1 s | 0.138 s |

Across 3 sampling seeds, macro-F1 was 0.3576 ± 0.0007 (sample SD).

| Treatment | Control | Δ macro-F1 points | Paired 95% interval | Answer flips among valid pairs |
| --- | --- | ---: | ---: | ---: |
| thinking-128 | sampled-42 | +44.57 | [+41.83, +47.18] | 4/275 |
| 4b-zero-shot | zero-shot | +52.44 | [+50.32, +54.61] | 48/337 |
| zero-shot-answer-cue | zero-shot | +3.26 | [+2.13, +4.53] | 0/337 |
| no-mistakes | zero-shot | +3.57 | [+2.24, +5.05] | 0/337 |
| make-mistakes | zero-shot | +2.52 | [+0.87, +4.33] | 0/337 |
| sol-high | zero-shot | +3.49 | [+1.97, +5.08] | 0/337 |
| two-shot | zero-shot | +45.85 | [+43.49, +48.16] | 4/337 |
| four-shot | zero-shot | +41.02 | [+38.31, +43.74] | 3/337 |
| four-shot | two-shot | -4.83 | [-6.62, -3.05] | 58/872 |
| four-shot-reverse | four-shot | -0.50 | [-2.13, +1.07] | 41/871 |
| four-shot-choice-7 | four-shot | -32.28 | [-35.99, -28.56] | 492/872 |
| four-shot-choice-123 | four-shot | +1.30 | [-1.67, +4.30] | 215/872 |
| 4b-four-shot-choice-123 | four-shot-choice-123 | +10.01 | [+7.53, +12.76] | 155/872 |
| 4b-four-shot-choice-123 | 4b-zero-shot | -0.11 | [-2.07, +1.86] | 81/872 |
| sampled-42 | zero-shot | -3.12 | [-4.47, -1.74] | 0/273 |
| sampled-7 | zero-shot | -3.08 | [-4.44, -1.76] | 0/281 |
| sampled-123 | zero-shot | -2.98 | [-4.27, -1.74] | 0/285 |

## Development screen

| Run | Macro-F1 | Accuracy | Invalid | Cap hits | Generation | Median per review |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| zero-shot | 0.3495 | 28.12% | 69.53% | 0 | 7.2 s | 0.056 s |
| no-mistakes | 0.4154 | 42.19% | 48.44% | 0 | 7.1 s | 0.056 s |
| make-mistakes | 0.4076 | 50.00% | 27.34% | 0 | 6.8 s | 0.049 s |
| sol-high | 0.4167 | 46.88% | 37.50% | 0 | 9.1 s | 0.070 s |
| two-shot | 0.7875 | 78.91% | 1.56% | 0 | 9.0 s | 0.069 s |
| four-shot | 0.7659 | 77.34% | 0.00% | 0 | 8.4 s | 0.065 s |
| four-shot-reverse | 0.7355 | 75.00% | 0.00% | 0 | 8.4 s | 0.065 s |
| four-shot-choice-7 | 0.4101 | 53.12% | 0.00% | 0 | 8.9 s | 0.070 s |
| four-shot-choice-123 | 0.8354 | 83.59% | 0.00% | 0 | 8.1 s | 0.063 s |
| sampled-42 | 0.3299 | 25.00% | 74.22% | 2 | 8.0 s | 0.061 s |
| sampled-7 | 0.3434 | 26.56% | 72.66% | 0 | 7.7 s | 0.060 s |
| sampled-123 | 0.3300 | 25.78% | 71.88% | 0 | 7.8 s | 0.061 s |
| thinking-128 | 0.8320 | 79.69% | 9.38% | 6 | 85.9 s | 0.704 s |
| 4b-zero-shot | 0.8178 | 82.03% | 0.00% | 0 | 13.1 s | 0.099 s |
| zero-shot-answer-cue | 0.4160 | 40.62% | 52.34% | 0 | 7.8 s | 0.059 s |

Across three sampling seeds, macro-F1 was 0.3344 ± 0.0078 (sample SD).

| Treatment | Control | Δ macro-F1 points | Paired 95% interval | Answer flips among valid pairs |
| --- | --- | ---: | ---: | ---: |
| thinking-128 | sampled-42 | +50.21 | [+42.17, +57.78] | 0/33 |
| 4b-zero-shot | zero-shot | +46.83 | [+38.73, +55.46] | 5/39 |
| zero-shot-answer-cue | zero-shot | +6.65 | [+2.39, +11.29] | 0/39 |
| no-mistakes | zero-shot | +6.59 | [+2.09, +11.40] | 0/39 |
| make-mistakes | zero-shot | +5.81 | [+0.69, +11.36] | 0/39 |
| sol-high | zero-shot | +6.72 | [+1.88, +11.97] | 0/39 |
| two-shot | zero-shot | +43.80 | [+35.35, +51.70] | 1/39 |
| four-shot | zero-shot | +41.64 | [+33.03, +49.78] | 1/39 |
| four-shot | two-shot | -2.17 | [-5.75, +0.98] | 4/126 |
| four-shot-reverse | four-shot | -3.04 | [-7.57, +1.04] | 7/128 |
| four-shot-choice-7 | four-shot | -35.57 | [-44.51, -25.38] | 81/128 |
| four-shot-choice-123 | four-shot | +6.96 | [-0.35, +15.29] | 30/128 |
| sampled-42 | zero-shot | -1.96 | [-5.86, +1.67] | 0/31 |
| sampled-7 | zero-shot | -0.61 | [-4.36, +3.01] | 0/32 |
| sampled-123 | zero-shot | -1.95 | [-6.80, +2.23] | 0/31 |

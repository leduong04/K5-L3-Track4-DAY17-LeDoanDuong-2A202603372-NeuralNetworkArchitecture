# Day 17 – Neural Network Architectures Report

## 1. MLP vs CNN: Parameters and Accuracy

| Model | Parameters | Val accuracy (mean ± SD) |
|---|---:|---:|
| Raw MLP | 50,890 | 95.23 ± 0.41% |
| CNN | 9,098 | 98.09 ± 0.12% |

The CNN uses approximately 5.6 times fewer parameters than the MLP while achieving 2.86 percentage points higher validation accuracy. This advantage comes partly from convolutional weight sharing: the same kernel is applied at different spatial locations instead of learning separate weights for every image position. This reduces the number of parameters and allows the model to detect similar local patterns across the image.

## 2. Pixel Permutation Experiment

The permutation experiment uses the same fixed pixel permutation for training, validation, and test data.

| Model | Original val accuracy (seed 0) | Permuted val accuracy | Original test accuracy (seed 0) | Permuted test accuracy |
|---|---:|---:|---:|---:|
| Raw MLP | 94.82% | 95.28% | 95.52% | 95.86% |
| CNN | 98.18% | 94.56% | 98.48% | 94.92% |

The MLP is relatively insensitive to the fixed permutation because it processes the flattened pixel vector without relying on local spatial relationships. Its validation accuracy changes by only +0.46 percentage points.

The CNN loses 3.62 percentage points in validation accuracy after permutation. Convolutional kernels assume that neighboring pixels form meaningful local patterns. A fixed permutation disrupts these spatial relationships, making local convolution less effective. The CNN still learns from the permuted data, but its original spatial inductive bias is no longer as useful.

## 3. Architecture and Configuration Experiments

All configurations below were evaluated at seed 0. The selection threshold was based only on validation accuracy: the candidate must not fall more than 0.5 percentage points below the original CNN baseline (98.18%), giving a minimum threshold of 97.68%.

| Configuration | Val accuracy | Val shift-4 | Parameters | p95 latency (ms) | Train time (s) |
|---|---:|---:|---:|---:|---:|
| CNN baseline | 98.18% | 61.40% | 9,098 | 0.194 | 15.0 |
| CNN + Augmentation 2 px | 97.96% | **90.12%** | 9,098 | 0.186 | 17.5 |
| CNN + BatchNorm | 98.16% | 64.16% | 9,146 | 1.189 | 20.1 |
| LSTM | 96.98% | 49.82% | 24,714 | 1.986 | 14.2 |

The LSTM provides a non-CNN architecture comparison, but its validation accuracy is below the selection threshold. BatchNorm meets the threshold but provides only a small improvement in shift robustness. CNN + Augmentation 2 px also meets the threshold and achieves the highest validation shift-4 accuracy. Therefore, it was selected using validation metrics, not test accuracy.

The selected configuration was then evaluated across three seeds:

| Metric | Mean ± SD |
|---|---:|
| Validation accuracy | 97.92 ± 0.03% |
| Validation shift-4 accuracy | 90.01 ± 0.39% |
| Test accuracy | 98.46 ± 0.11% |
| Test shift-2 accuracy | 97.75 ± 0.06% |
| Test shift-4 accuracy | 91.44 ± 0.40% |

Compared with the original CNN baseline across three seeds, the selected configuration has slightly lower validation accuracy (97.92% vs 98.09%) but substantially higher validation shift-4 accuracy (90.01% vs 60.33%). The validation accuracy reduction is only 0.17 percentage points, within the allowed 0.5-point threshold.

## 4. Selected Model, Rationale, and Remaining Risk

**Selected model:** CNN  
**Selected configuration:** `w8-flatten-aug2` (`--augment 2`)

The model was selected because it satisfies the validation accuracy threshold and achieves the highest validation shift-4 accuracy among the eligible configurations. Across seeds 0, 1, and 2, its validation shift-4 accuracy remains consistently around 90%, indicating that the improvement is stable across random seeds.

The final test accuracy is 98.46% on average, while test shift-4 accuracy is 91.44% on average. These test metrics are reported only after selecting the configuration using validation data.

**Remaining risk:** Random translation augmentation improves robustness to small shifts, but it does not guarantee robustness to other distribution changes such as rotation, scaling, occlusion, handwriting-style variation, or different image backgrounds. The experiments also use only two training epochs on MNIST, so performance on more complex real-world handwriting datasets may differ.
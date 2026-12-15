# Experiment 11A development results

**Diagnostic only.** Epoch 2 was selected from 5 epochs. The acceptance criteria required at least 65% recall for each video class and 78% legacy crop balanced accuracy.

The epoch loop, including development validation, took 122.3 seconds. Peak allocated GPU tensor memory was 263.0 MiB.

## Same-split comparison

| Development metric | Experiment 9 parent | Experiment 11A |
|---|---:|---:|
| FF video balanced accuracy | 0.6625 | 0.6917 |
| Accuracy | 0.7188 | 0.7250 |
| Fake recall | 0.7750 | 0.7583 |
| Real recall | 0.5500 | 0.6250 |
| ROC-AUC | 0.7869 | 0.7815 |
| Macro-F1 | 0.6498 | 0.6686 |
| Decision coverage | 1.0000 | 1.0000 |
| Legacy crop balanced accuracy | 0.7728 | 0.7760 |

The two checkpoints used the same unaugmented crops and video decision rule. 148 of the 160 development videos had frames eligible for Experiment 9 training. This limits conclusions about transfer to unseen videos.

## Epochs

| Epoch | Loss | FF balanced accuracy | Fake recall | Real recall | ROC-AUC | Legacy balanced accuracy |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.5344 | 0.6708 | 0.7667 | 0.5750 | 0.7831 | 0.7760 |
| 2 | 0.5630 | 0.6917 | 0.7583 | 0.6250 | 0.7815 | 0.7760 |
| 3 | 0.5590 | 0.6917 | 0.7333 | 0.6500 | 0.7815 | 0.7741 |
| 4 | 0.5493 | 0.6833 | 0.7667 | 0.6000 | 0.7817 | 0.7867 |
| 5 | 0.5441 | 0.6750 | 0.7750 | 0.5750 | 0.7802 | 0.7911 |

## Data and protocol

Adaptation used 7,667 face crops from 640 FF-C23 videos in 80 components, plus 11,885 legacy crops. Validation used 2,560 face crops from 160 FF-C23 videos in 20 disjoint components and 1,589 legacy crops.
Each epoch drew 480 examples per class from each domain. Within FF-C23, shuffled video cycles gave each video a turn before sampling another frame. The history records actual counts by source and class.

Only the last two EfficientNet-B0 feature blocks and the existing classifier were trainable. Feature BatchNorm running statistics stayed frozen. The objective was face-crop cross-entropy with AdamW, feature LR 2e-6 and classifier LR 2e-5, batch 16 and seed 42.

Validation averaged face fake probabilities across up to 16 cached crops per video. The decision threshold was 0.50 and minimum face coverage was 0.25.

## Supplementary development monitor

The selected weights decided 75 of 75 videos in one evaluation after selection. Balanced accuracy was 63.89%, fake recall 77.78%, real recall 50.00% and ROC-AUC 0.7148. The monitor covers three identities. Cross-corpus portrait identity independence is unverified.

All seven manifest hashes passed preflight. Protected artifacts matched their hashes after training. Both historical test sets were excluded.

Checkpoint SHA-256 is `df64b00afe0492d2d5b8765699386371607a717292ae31f630c9ec7d566c4307`. Full augmentation ranges and software versions are in [the configuration](config.json). The [validation metrics](validation_metrics.json) include per-method recall and confusion matrices.

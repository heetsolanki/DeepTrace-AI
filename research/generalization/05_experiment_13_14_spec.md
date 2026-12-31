# Experiments 13 and 14

**Status: Experiment 13 approved on 31 December 2026. Experiment 14 is proposed and may not start without approval.** Settings are in `configs/exp13.json` and `configs/exp14_proposed.json`.

The two experiments differ in one respect: how much of the network is trained.

## Hypothesis

Blocks 0 to 6 have kept their ImageNet weights in every model through Experiment 11A. Generation traces are often fine texture, which those blocks process. Training them should improve detection of hidden generators.

**It could be wrong.** With 6,600 training images, a fully trainable network may memorise the known generators and transfer worse. Either result is informative.

## Specification

| Setting | Experiment 13 (control) | Experiment 14 |
|---|---|---|
| Trainable layers | Blocks 7 and 8, classifier | **All blocks, classifier** |
| Rate, classifier | 1e-3 | 1e-3 |
| Rate, blocks 7 and 8 | 1e-4 | 1e-4 |
| Rate, blocks 0 to 6 | Frozen | **1e-4 × 0.7 per block going down (7e-5 to 8.2e-6)** |

Shared by both:

| Setting | Value |
|---|---|
| Architecture | EfficientNet-B0, two outputs, fake = 0 and real = 1 |
| Starting weights | ImageNet, same file and hash for all runs |
| Data | `logo_manifest_v1.csv`, 6,600 training images per fold |
| Training input | Equalised view: centre square, 224 pixels, JPEG quality 90 |
| Augmentation | Horizontal flip and light colour jitter, as in Experiment 9 |
| Batch normalisation | Running statistics frozen |
| Loss | Cross-entropy; no pair ranking or label smoothing |
| Optimiser | AdamW, weight decay 1e-4, gradient clipping at 1.0 |
| Schedule | One warm-up epoch, then cosine decay to 1% |
| Length | 12 epochs, no early stopping |
| Batch size | 32, mixed precision |
| Epoch choice | Best average ROC-AUC on known-generator validation images, equalised view; earliest epoch wins ties |
| Seeds | 101, 202 and 303 |
| Runs | 4 folds × 3 seeds = 12 per experiment |

## Differences from Experiment 9

Experiment 13 is a fair control for Experiment 14. It is not a repeat of Experiment 9.

- **Higher learning rates.** Experiment 9 used 2e-6 and 2e-5 to nudge a trained model. Starting from ImageNet at those rates would undertrain the control and flatter Experiment 14. The project's own first runs used 1e-3 for the classifier.
- **Equalised input.** Experiment 9 trained on raw files, whose size and format reveal the label.
- **No video frames.** Face swaps are a different task and would blur the question.
- **Full image only.** Experiment 9 also trained on face crops.

## Decision rule

Experiment 14 succeeds only if all of these hold:

1. Average hidden-generator ROC-AUC is at least 0.05 above Experiment 13, and the 95% interval excludes zero.
2. No single hidden generator falls by more than 0.03.
3. Known-generator ROC-AUC falls by no more than 0.02.
4. The gain is also positive in the strict view.
5. Specificity on the FaceForensics++ authentic frames falls by no more than 3 points.

Report separately, for each fold, whether the model beats the single-statistic value in the protocol.

| Result | Next step |
|---|---|
| All five hold | Carry full training into Experiment 15 |
| Gain in the raw view only | Treat as shortcut learning, not as success |
| Gain under 0.05 or an interval including zero | Keep the simpler control; look at data before architecture |
| Hidden generators get worse | Full training is overfitting; try fewer trainable blocks or stronger augmentation |

**Success here does not put a model into production.** These are fold models that each lack one generator. Production needs a final model trained on all sources, then the sealed comparison with Experiment 9.

## Known limitation

Equalising removes size, shape and file-format cues, but not smoothness or differences in subject and background. Experiment 14 has more capacity to learn those too. The single-statistic values, the strict view and the new-source diagnostics are there to expose this.

The 31 December roadmap had both experiments train on raw images and left equalising to Experiment 15. This version moves it forward, because raw training would mix shortcut learning into the comparison. Experiment 15 then tests random compression and resizing only.

## Compute

Experiment 12A handled about 8,500 image passes in 65 seconds per epoch, at a peak of 407 MB of GPU memory. Scaling from that gives rough figures only:

| | Experiment 13 | Experiment 14 |
|---|---|---|
| Image passes per epoch | About 7,800 | About 7,800 |
| Time for 12 runs | About 2 to 4 hours | About 4 to 8 hours |
| GPU memory | Under 1 GB | Expected to fit in 8 GB; not measured |
| Checkpoints | About 200 MB | About 200 MB |

A one-epoch trial of each will replace these estimates before the full runs. If Experiment 14 runs out of memory, use batches of 16 with two accumulation steps in **both** experiments.

## Outputs for each run

Configuration, Git commit, `pip freeze`, manifest and weight hashes, epoch log, chosen epoch, scores for every image in every view, metrics, confusion matrices, duration and peak memory.

- Results: `research/generalization/results/exp13/` and `exp14/`
- Checkpoints: `data/generalization/checkpoints/` (ignored by Git)
- Nothing is written to `models/`. Scripts refuse to overwrite existing files.

## Order of work after approval

1. Commit Step 0 and run the existing tests.
2. Write the training and scoring scripts with tests, including a test that hidden images cannot reach training.
3. Run a one-epoch trial and the same-seed repeat.
4. Run Experiment 13 and check that every run finished.
5. Run Experiment 14, then score and compare both together.

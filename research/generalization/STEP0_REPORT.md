# Step 0 report: unseen-generator generalisation

**31 December 2026. Awaiting approval. No model has been trained.**

The project is ready for Experiment 13 once three decisions are made. There is enough unopened local data for a fair four-fold test, and the image lists are frozen and checked. The sealed 400-image cohort still has to be collected by hand.

## Findings

1. **Existing work is safe, but only on one disk.** Experiment 12A is intact, and its hash and scores match its records. Neither it nor the production checkpoint is in Git. Both are now backed up locally, along with all uncommitted files.
2. **The earlier audit mislabelled the Kaggle set.** It holds 3,000 images each from SD1.5, SD2.1 and SDXL, not three sizes of SD2.1. Two of those groups have never been used. They let the protocol separate "new generator" from "new dataset".
3. **File properties identify known sources almost perfectly.** Format, size and JPEG settings alone classify every known source except StyleGAN, and miss every hidden generator. Training and testing must use equalised images.
4. **Equalising does not remove everything.** After it, image smoothness alone still separates SD2.1 fakes from real photos with a ROC-AUC of 0.89. A model has to beat that figure before its SD2.1 result means anything.
5. **Experiment 9 cannot be judged on the new folds.** It has already used many of the images. It can only be compared fairly on the sealed cohort.
6. **The environment can be rebuilt from `requirements-lock.txt` only.** `requirements.txt` is wrong, and the lock file does not say where to download PyTorch.

## Proposed evaluation

Train four models, each hiding one generator, and repeat with three seeds. The main result is ROC-AUC on the hidden generator, against 1,200 real photos, on equalised images. The hidden generator never influences training, epoch choice or thresholds. Details are in [03_evaluation_protocol.md](03_evaluation_protocol.md).

## Proposed experiments

| | Experiment 13 | Experiment 14 |
|---|---|---|
| Purpose | Control | Test the main hypothesis |
| Trains | Last two blocks and classifier | Whole network |
| Everything else | Same | Same |
| Runs | 12 | 12 |
| Rough time on the RTX 4060 | 2 to 4 hours | 4 to 8 hours |

Experiment 14 succeeds if hidden-generator ROC-AUC rises by at least 0.05, with four further conditions. Details are in [05_experiment_13_14_spec.md](05_experiment_13_14_spec.md).

## Decisions needed

1. **Train both experiments on equalised images?** Recommended. The earlier roadmap used raw images until Experiment 15. Raw images would let the models learn file properties and would blur the comparison.
2. **Leave video frames and face crops out of Experiments 13 and 14?** Recommended. Face-swap detection is a separate problem with its own data.
3. **Accept the success limits as written?** They must be fixed before training starts.

The sealed cohort can be collected in parallel. It is needed before any production decision, not before Experiment 13.

## Unresolved risks

| Risk | Effect | Response |
|---|---|---|
| Only four generators, three from one family | A good result may not carry over to Gemini, FLUX and others | Report each fold; rely on the sealed cohort for the final claim |
| SD2.1 has one source, and many images from it were retouched | The SD2.1 fold may measure retouching or smoothness | Compare with the 0.89 value; treat this fold as the weakest evidence |
| SDXL images were stored at 224 pixels | Fine generation traces may be missing | Use the untouched 1024-pixel SDXL set as a diagnostic |
| Two real-photo sources, both portraits | False alarms on ordinary phone photos are unknown | FaceForensics++ frames now; the sealed cohort later |
| Evaluation images are reused across experiments | Scores drift upwards with each experiment | One planned comparison here; the final claim comes from the sealed cohort |
| Sealed cohort is small | Gains under about 8 points may go undetected | Stated in advance; collect more if a small gain matters |
| Generation services and phones edit images in unknown ways | Labels or cues may be unclear | Log version, settings and capture mode |
| Backup is on the same disk | A disk failure loses everything | Copy it to another device |
| Tests were not run | An existing fault could go unnoticed | Run the suite before Experiment 13 |

## What Step 0 changed

- **Added:** `research/generalization/` and `data/backups/step0_20261231/`.
- **Unchanged:** production code, weights, thresholds, existing data and Git history. Nothing was committed, pushed, downloaded, moved or deleted.
- **Not a model:** the shortcut check uses a lookup table and single image statistics. It involved no detector training.

**Work stops here until Experiment 13 is approved.**

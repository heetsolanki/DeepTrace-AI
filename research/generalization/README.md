# Unseen-generator generalisation

**Status: Experiments 13 and 14 are complete. Experiment 14 failed its success limits, and Experiment 9 stays in production. Results are in [EXPERIMENT_13_14_ANALYSIS.md](EXPERIMENT_13_14_ANALYSIS.md). Experiment 15 improved detection of unseen diffusion images but failed one limit: see [EXPERIMENT_15_ANALYSIS.md](EXPERIMENT_15_ANALYSIS.md). Experiment 16 is ready to run.**

To run it, follow [RUN_EXPERIMENT_13.md](RUN_EXPERIMENT_13.md). For the background, read [STEP0_REPORT.md](STEP0_REPORT.md).

| File | Contents |
|---|---|
| [STEP0_REPORT.md](STEP0_REPORT.md) | Findings, decisions needed and open risks |
| [01_repository_and_backup.md](01_repository_and_backup.md) | Git state, backups and how to restore them |
| [02_dataset_inventory.md](02_dataset_inventory.md) | What data exists and how each part has been used |
| [03_evaluation_protocol.md](03_evaluation_protocol.md) | Leave-one-generator-out design, metrics, leakage checks, shortcut checks |
| [04_sealed_cohort_spec.md](04_sealed_cohort_spec.md) | Specification for the new 400-image sealed test |
| [05_experiment_13_14_spec.md](05_experiment_13_14_spec.md) | Technical specifications for Experiments 13 and 14 |
| [06_environment.md](06_environment.md) | Dependencies and reproducibility |
| [07_protocol_v2.md](07_protocol_v2.md) | Evaluation rules for Experiment 15 |
| [08_experiment_15_design.md](08_experiment_15_design.md) | Matched-pairs experiment |
| [09_experiment_16_design.md](09_experiment_16_design.md) | Experiment 16 design and how to run it |
| [APP_WORDING_DRAFT.md](APP_WORDING_DRAFT.md) | Wording now used in the application |
| [CHANGELOG.md](CHANGELOG.md) | Approvals and changes |
| `configs/` | Machine-readable protocol and experiment settings |
| `manifests/` | Frozen image lists, opened-test list, sealed cohort template |
| `results/` | Shortcut diagnostics |
| `tools/` | Manifest builder, verifier and shortcut diagnostics |
| `pairs/` | Making and checking matched pairs |
| `training/` | Image preparation, training, scoring and comparison |
| `tests/` | Tests on synthetic images |

Check the frozen data at any time, from the repository root:

```powershell
.\venv\Scripts\python.exe research\generalization\tools\verify_manifests.py
```

# Unseen-generator generalisation

**Status: Experiment 13 is approved and its code is ready. No model has been trained. Experiment 14 is not approved.**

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
| [CHANGELOG.md](CHANGELOG.md) | Approvals and changes |
| `configs/` | Machine-readable protocol and experiment settings |
| `manifests/` | Frozen image lists, opened-test list, sealed cohort template |
| `results/` | Shortcut diagnostics |
| `tools/` | Manifest builder, verifier and shortcut diagnostics |
| `training/` | Image preparation, training, scoring and comparison |
| `tests/` | Tests on synthetic images |

Check the frozen data at any time, from the repository root:

```powershell
.\venv\Scripts\python.exe research\generalization\tools\verify_manifests.py
```

# Changelog

## 31 December 2026: approval

Approved by the project owner before any training:

1. Experiments 13 and 14 train on equalised images.
2. Video frames and face crops are left out of both.
3. The success limits are fixed. They are now stored in `configs/logo_protocol_v1.json`.

`configs/exp13.json` is the approved configuration. `configs/exp13_proposed.json` is kept as a record. Experiment 14 remains proposed.

## 31 December 2026: Experiment 13 code

- Added `training/`, `tests/` and `RUN_EXPERIMENT_13.md`.
- **Clarified:** the same-seed repeat check uses one epoch, not a full 12-epoch run.
- Added `.gitattributes` for this folder only, so that Git cannot change line endings in hashed files.

## 1 January 2027: Experiment 14 approved

- Experiment 13 finished all 12 runs. It had not been scored when Experiment 14 was approved.
- `configs/exp14.json` has the same settings as `configs/exp14_proposed.json`. Only the status and approval date differ.

## 1 January 2027: results

- Experiments 13 and 14 were scored and compared with the locked limits. Experiment 14 failed four of five.
- Added `EXPERIMENT_13_14_ANALYSIS.md` and the exploratory `tools/analyse_13_14.py`.

## 2 January 2027: proposals

- Added protocol version 2, the Experiment 15 design and draft wording for the application. All three await approval.

## 2 January 2027: Experiment 15 approved

- Approved: the Experiment 15 design, protocol version 2 and the new application wording.
- Added `pairs/`, the Experiment 15 training and scoring code, tests, `RUN_EXPERIMENT_15.md` and `manifests/eval_manifest_v2.csv`.
- Changed text only in the application's frontend and PDF report, with matching tests.

Details settled while writing the code, before any result:

- **Epoch choice:** equal validation AUCs are decided by the lower validation loss. The design took the earliest epoch, which could pick a barely trained model if the AUC reaches 1.0 early.
- **Very small photos** (nearest to 224 pixels) are trimmed slightly and enlarged, because they cannot be shrunk.
- **Autoencoder version** is pinned to revision `31f26fde`.

## 2 January 2027: Experiment 15 results

- Fixed `pairs/make_pairs.py`, which failed to load the autoencoder file.
- Experiment 15 passed three of its four limits and failed on authentic video frames. Added `EXPERIMENT_15_ANALYSIS.md`.

## 2 January 2027: Experiment 16 approved

- Added the Experiment 16 design, configuration, code, tests, one-step runner and `manifests/eval_manifest_v3.csv`.
- `train_pairs.py` can now take another set of training images. Its behaviour for Experiment 15 is unchanged.
- `score_modern.py` also scores Experiment 16 once it is trained.

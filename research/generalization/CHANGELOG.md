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

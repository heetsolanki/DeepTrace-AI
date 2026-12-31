# Repository and backup

All existing work is intact and now has a local backup. The backup is on the same disk as the originals, so copy it to another device.

## Git state on 31 December 2026

- Current branch: `research/final-model-refinement`, at the same commit as `main` and `origin/main` (`c2b3b66`). It has no remote copy.
- No tracked file has a content change. There are no stashes.
- Seven items are untracked: `research/experiment12/`, four `tests/test_phase7*.py` files, `image_result.json` and `video_result.json`.
- One local commit was never pushed: `ed1b8c4` on `feature/video-deepfake-detection`. Later versions of its main files are in `main`. Its root-level `test_video_inference.py` is not.
- There is no `.gitattributes`. The files use Windows line endings, so Git on Linux reports 223 files as modified when nothing has changed. Git on Windows with `core.autocrlf=true` does not.

## Checkpoints

**The production checkpoint is not in Git.** `.gitignore` excludes `models/*.pth` and `data/`, so the repository held only one copy each of Experiments 9 and 12A, both on this disk. The Experiment 11A checkpoint is the only one Git tracks.

| Checkpoint | SHA-256 (first 16) | Verified |
|---|---|---|
| Experiment 9 (production) | `ad7a3d5644c591b0` | Matches the hash in every evaluation record |
| Experiment 12A (candidate) | `a6f9a4ca10a23d7a` | Matches its provenance record and candidate lock |

Experiment 12A also passed a content check. It has 360 tensors with finite values and the correct class mapping. Its recorded parent is Experiment 9. Re-scoring 100 archived images gave no label changes and a largest score difference of 0.0015.

## Backup

Location: `data/backups/step0_20261231/` (ignored by Git, 62 MB).

| File | Contents |
|---|---|
| `efficientnet_b0_exp12a_selected.pth` | Experiment 12A |
| `efficientnet_b0_experiment9_best.pth` | Experiment 9 |
| `uncommitted_work.zip` | All 54 untracked files, checked byte for byte |
| `local_branches.bundle` | Every local branch with full history, including the unpushed commit |
| `SHA256SUMS.txt` | Hashes of the four files above |

Verify in PowerShell with `Get-FileHash <file>`. To recover branches, run `git clone local_branches.bundle <new folder>`.

## Recommended, not done

1. Copy the backup folder to an external drive or cloud storage.
2. Review and commit `research/experiment12/`, its tests and `research/generalization/`.
3. Add a `.gitattributes` file in a separate commit, to fix the line-ending noise.

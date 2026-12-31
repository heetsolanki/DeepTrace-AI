# Environment and reproducibility

`requirements-lock.txt` matches the working environment. `requirements.txt` does not, and should not be used to rebuild it.

| File | Compared with `venv` |
|---|---|
| `requirements-lock.txt` | Every listed version matches. Missing: pytest 9.2.0 and its helpers iniconfig and pluggy |
| `requirements.txt` | Lists NumPy 2.5.4, Pillow 13.0.0 and fsspec 2026.9.0; installed are 1.26.4, 10.2.0 and 2025.3.0. Lists torchaudio, which is not installed. Omits FastAPI, OpenCV, pandas and scikit-learn |

Reference environment: Python 3.12.10 (Microsoft Store build), PyTorch 2.5.1+cu121, torchvision 0.20.1+cu121, OpenCV 4.10.0.84, scikit-learn 1.5.2.

## Problems

1. **The lock file does not say where to find PyTorch.** The `+cu121` builds are not on PyPI. A rebuild needs `--extra-index-url https://download.pytorch.org/whl/cu121`.
2. **Unused heavy packages.** TensorFlow, Keras and mtcnn are installed, but no project file imports them. One file imports `facenet_pytorch`, which is not installed.
3. **Uneven determinism.** Experiment 11A enforces deterministic operations. Experiment 12A only sets the cuDNN flags. Experiment 9 sets seeds alone, so an exact retrain is not guaranteed.
4. **ImageNet weights are unrecorded.** The original run used torchvision's `EfficientNet_B0_Weights.DEFAULT`. No hash of that file is stored.
5. **Training data loads on one thread** (`num_workers=0`), which is reproducible but slow.

## Rules for Experiments 13 and 14

- Use the existing `venv` with no upgrades. Save `pip freeze`, the GPU driver version and the Git commit with each run.
- Refuse to start if the Git tree has uncommitted code, or if a manifest hash differs.
- Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before importing PyTorch, and call `torch.use_deterministic_algorithms(True)`.
- Seed Python, NumPy, PyTorch, the sampler and each data worker from the run seed.
- Record the SHA-256 of the ImageNet weights. All runs must share it.
- Train the first fold for one epoch twice with the same seed. Scores must agree within 0.0001 before the other runs begin.

## Tests

The automated tests were not run in Step 0, because the audit environment has no PyTorch. The last cached pytest record lists 272 tests and no failures. Run this before Experiment 13, and save the output:

```powershell
.\venv\Scripts\python.exe -m pytest tests -q
```

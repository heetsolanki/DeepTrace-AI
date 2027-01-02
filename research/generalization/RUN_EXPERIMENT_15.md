# Running Experiment 15

Run every command in PowerShell from `D:\GitHub\DeepTrace-AI`. Stop at any step that fails.

## 1. Test and commit

```powershell
.\venv\Scripts\python.exe -m pytest research\generalization\tests -q
```

This should end with `35 passed`. Then commit, because training refuses to start from uncommitted code:

```powershell
git checkout -b research/experiment-15
git add research/generalization frontend/src frontend/tests
git status
git commit -m "research: add Experiment 15; clarify result wording in the app"
```

## 2. Create the separate environment (once)

```powershell
.\venv\Scripts\python.exe -m venv data\generalization\venv-pairs
data\generalization\venv-pairs\Scripts\python.exe -m pip install -r research\generalization\pairs\requirements-pairs.txt
```

This installs a second copy of PyTorch, which takes several GB of disk space. The application's own environment is not touched.

## 3. Make the pairs

```powershell
data\generalization\venv-pairs\Scripts\python.exe -m research.generalization.pairs.make_pairs
```

The first run downloads the autoencoder (335 MB). It then makes 3,600 pairs in `data/generalization/pairs_v1/`. If interrupted, run it again.

## 4. Check the pairs for shortcuts

```powershell
.\venv\Scripts\python.exe -m research.generalization.pairs.check_pairs
```

**If it prints `PAIR CHECK FAILED`, stop and send me the output.** Training is blocked in that case, on purpose.

## 5. Preflight

```powershell
.\venv\Scripts\python.exe -m research.generalization.training.train_pairs --preflight
```

Continue only after `PREFLIGHT PASSED`. It also prints the expected total time.

## 6. Train

```powershell
.\venv\Scripts\python.exe -m research.generalization.training.train_pairs --all
```

There are 6 runs. If interrupted, add `--restart-incomplete`. The pair AUC shown here only says whether the model can tell a photo from its own copy.

## 7. Score once

```powershell
.\venv\Scripts\python.exe -m research.generalization.training.score_pairs
```

It scores Experiment 15 and the Experiment 13 control on the new images, and applies the locked limits.

## 8. Try current AI tools

Put original files in these folders, then run the command:

```text
data\modern_diagnostic\gemini\
data\modern_diagnostic\chatgpt\
data\modern_diagnostic\flux\
data\modern_diagnostic\real\
```

```powershell
.\venv\Scripts\python.exe -m research.generalization.training.score_modern
```

Use JPG, PNG or WebP files. iPhone HEIC files are skipped, so set the camera to "Most Compatible" or export as JPG. The command compares Experiment 9, as the application runs it, with Experiment 15.

Nothing here changes the application's model. It keeps using Experiment 9.

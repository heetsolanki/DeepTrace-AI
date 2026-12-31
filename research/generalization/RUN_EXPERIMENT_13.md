# Running Experiment 13

Run every command in PowerShell from `D:\GitHub\DeepTrace-AI`. Stop at any step that fails.

## 1. Run the tests

```powershell
.\venv\Scripts\python.exe -m pytest tests -q
.\venv\Scripts\python.exe -m pytest research\generalization\tests -q
```

The first command checks the existing project. The second checks the new code on synthetic images and takes a few minutes. It should end with `19 passed`.

## 2. Commit the work

Training refuses to start from uncommitted code, so that every result can be traced.

```powershell
git checkout -b research/generalization
git add research/generalization research/experiment12 tests/test_phase7b_data.py tests/test_phase7c_infra.py tests/test_phase7d_training.py tests/test_phase7e_eval.py
git status
git commit -m "research: add generalization protocol and Experiment 13 code"
```

Review the `git status` list before committing.

## 3. Prepare the equalised images

```powershell
.\venv\Scripts\python.exe -m research.generalization.training.prepare_cache
```

This writes about 23,200 small files to `data/generalization/cache/`. It checks every source image against the frozen list first.

## 4. Run the preflight

```powershell
.\venv\Scripts\python.exe -m research.generalization.training.train_logo --experiment 13 --preflight
```

It trains one fold for one epoch, twice, then prints the peak GPU memory, an estimated total time and `PREFLIGHT PASSED`. A failure means the two runs did not match, so do not continue.

If it reports that the ImageNet weights are missing, download them once (about 20 MB):

```powershell
.\venv\Scripts\python.exe -c "from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights as W; efficientnet_b0(weights=W.DEFAULT)"
```

## 5. Train

```powershell
.\venv\Scripts\python.exe -m research.generalization.training.train_logo --experiment 13 --all
```

Keep the laptop plugged in and stop it from sleeping. If training is interrupted, run the same command with `--restart-incomplete`. Finished runs are skipped. The unfinished run is renamed and trained again.

The AUC shown during training covers known generators only. It says nothing yet about unseen ones.

## 6. Stop

**Do not score Experiment 13 yet.** The protocol scores Experiments 13 and 14 together, so that the control's results cannot influence Experiment 14. Experiment 14 needs its own approval, and the code refuses to run it until then.

After both are trained:

```powershell
.\venv\Scripts\python.exe -m research.generalization.training.score_logo --experiment 13
.\venv\Scripts\python.exe -m research.generalization.training.score_logo --experiment 14
.\venv\Scripts\python.exe -m research.generalization.training.compare_logo
```

## Where the output goes

| Output | Location |
|---|---|
| Logs, chosen epoch, run details | `research/generalization/results/exp13/` |
| Preflight reports | `research/generalization/results/preflight/` |
| Checkpoints and equalised images | `data/generalization/` (ignored by Git) |

Nothing is written to `models/`, and the application keeps using Experiment 9.

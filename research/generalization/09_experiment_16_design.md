# Experiment 16: pairs processed together

**Status: approved on 2 January 2027. Not trained yet.** Settings are in `configs/exp16.json`. To run it, see the end of this page.

## Idea

Experiment 15 wrongly flagged 32% of authentic video frames, and fell to guessing on SD1.5 images shrunk by half. It appears to rely partly on smoothness, which compression and resizing also cause.

Here, both images in a pair get the same random shrinking, blur and compression. Smooth images are then equally likely to be real or fake.

**Hypothesis:** the model will flag far fewer authentic video frames, and will work better on resized images, without losing much on clean ones.

## The one change

| Processing, identical for both images in a pair | Chance | Range |
|---|---:|---|
| Shrink (enlarged again only if under 224 pixels) | 50% | To 50% to 100% of its size |
| Blur | 30% | Radius 0.2 to 1.5 |
| Compression, half JPEG and half WebP | 70% | Quality 30 to 95 |

WebP compresses in a similar way to video, so it stands in for video compression. No video frame is used for training.

Everything else matches Experiment 15B: the same pairs, network, learning rates, 12 epochs and three seeds. The epoch is chosen on validation pairs, both untouched and after one fixed processing step.

## Evaluation

`manifests/eval_manifest_v3.csv` lists 3,800 images that no image model in this project has used.

| Source | Images |
|---|---:|
| FFHQ and Wiki photos | 600 each |
| SD1.5, DeepFakeFace | 1,100 |
| SDXL, Kaggle | 1,100 |
| Authentic video frames, one per video | 400 |

Experiment 15B is scored on the same images as the control. The 8clabs SDXL images are used up, so this list uses Kaggle SDXL. Those images were retouched, so treat that result with care.

## Limits, fixed before training

1. At least 85% of authentic video frames are kept.
2. At least 90% of ordinary photos are kept.
3. SD1.5 ROC-AUC at half size is at least 0.70. Experiment 15B scored 0.49 on the version 2 images.
4. Average clean ROC-AUC falls by no more than 0.05 from Experiment 15B.
5. ROC-AUC falls by no more than 0.10 after JPEG quality 75.

## Risks

- Heavy processing may erase the decoder traces as well, which would lower clean detection.
- Harder training may need more than 12 epochs. Keeping 12 makes the comparison with 15B fair.
- It still covers only Stable Diffusion autoencoders. StyleGAN will still be missed.

## Running it

In VS Code, open the `DeepTrace-AI` folder, open the terminal (Ctrl+`) and run:

```powershell
.\venv\Scripts\python.exe -m research.generalization.run_16
```

It runs the tests, commits the research folder on the branch `research/experiment-16`, then runs the preflight, training and scoring. It stops at the first problem, and continues from there when started again. It never pushes and never changes the application.

If `data/modern_diagnostic/` contains images, it also tests Experiments 9, 15 and 16 on them. To run only that part later:

```powershell
.\venv\Scripts\python.exe -m research.generalization.training.score_modern
```

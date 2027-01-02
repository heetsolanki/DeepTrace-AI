# Experiment 15: matched pairs

**Status: approved on 2 January 2027. Nothing has been generated or trained yet.** Settings are in `configs/exp15.json`. Testing follows [07_protocol_v2.md](07_protocol_v2.md).

## Idea

Experiments 13 and 14 learned what each dataset looks like. Here, every fake is a copy of a real photo that has passed through a Stable Diffusion autoencoder. The pair shares its person, background, size and source. Only the traces of the decoder differ.

**Hypothesis:** with the dataset cue removed, the model will learn decoder traces, and will detect latent diffusion images from datasets it has never seen.

## Evidence

[Rajan et al. (ICLR 2025)](https://arxiv.org/html/2410.11835v3) trained this way, and report strong results on several diffusion models without using any images those models generated. Two of their findings shaped this design:

- **They trained on small crops at full resolution.** Experiments 13 and 14 shrank whole images, which may erase decoder traces.
- **They report weak results on FLUX:** about 10% of its images detected, or 26% with their best variant. FLUX uses a different type of autoencoder.

**So this experiment may not fix Gemini or ChatGPT images.** Their internals are not public. It tests whether the training method works. If it does, adding more autoencoders is the way to widen coverage.

## Making the pairs

Source photos: the 3,300 real training photos and 300 real validation photos already used in Experiments 13 and 14.

1. Crop each photo to a centre square.
2. Shrink it to a random size that is a multiple of 8 and at least 224 pixels: 224 to 248 for FFHQ, and up to 512 for Wiki. This is the **base image**.
3. **Real:** the base image. **Fake:** the base image passed once through the autoencoder.
4. Save both as JPEG at the same quality, drawn from 75 to 95 for each pair.

**Step 2 prevents a hidden shortcut.** The source photos are already JPEG files. Without it, each real image would be compressed twice and each fake only once, and the model could learn that instead.

**Autoencoder:** [`stabilityai/sd-vae-ft-mse`](https://huggingface.co/stabilityai/sd-vae-ft-mse), MIT licence, 335 MB. It is a fine-tuned version of the Stable Diffusion 1 decoder and gives slightly smoother output.

**Separate environment.** The autoencoder needs the `diffusers` package. It will go in its own `venv-pairs`, so the application's environment does not change.

## Check before training

Measure every single image statistic from Step 0 on the pairs. If any of them separates real from fake with a ROC-AUC outside 0.40 to 0.60, stop and review. That would mean the pairs contain a simple shortcut. Smoothness is the most likely problem.

## Two versions

| | 15A | 15B (main) |
|---|---|---|
| Input | Whole image shrunk to 224 | 224-pixel crop at full resolution |
| Scoring | One view | Average of five crops (corners and centre) |
| Tests | Pairs alone | Pairs plus preserved detail |

Shared settings are those of Experiment 14: the whole network trained from ImageNet, the same learning rates and schedule, 12 epochs, batch size 32, and seeds 101, 202 and 303. Each batch holds 16 complete pairs, and both images in a pair get the same crop, flip and colour change. The epoch is chosen by ROC-AUC on validation pairs, and equal scores are decided by the lower validation loss.

**Why train the whole network, when Experiment 14 failed?** That failure was with data that rewarded the wrong cue. Decoder traces are fine texture, and the paper also trained its whole network.

## Success limits

15B succeeds only if all four hold:

1. Average ROC-AUC on SD1.5 and SDXL is at least 0.10 above the Experiment 13 control, and the 95% interval excludes zero.
2. Each of the two beats its control and its best single statistic, measured again on the new images.
3. Specificity on the FaceForensics++ authentic frames is at least 85%.
4. ROC-AUC falls by no more than 0.10 after JPEG compression at quality 75.

| Result | Next step |
|---|---|
| Succeeds, and the modern images improve | Train a final model, then open the sealed set |
| Succeeds, but the modern images do not improve | Add autoencoders from newer model families |
| 15A matches 15B | Keep the simpler whole-image input |
| Pairs are learned, but SD1.5 and SDXL do not improve | The traces do not transfer; move to frozen CLIP features |
| Pairs are not learned | The traces do not survive processing; use less shrinking and compression |

## Cost

| | Estimate |
|---|---|
| Download | 335 MB, plus the `diffusers` package |
| Creating 3,600 copies | Minutes, not hours; not yet measured |
| Training | 6 runs, about 1 to 1.5 hours, scaled from Experiment 14 |
| Disk | Under 1 GB |

## Risks

- **Shortcuts inside the pairs**, such as smoothness. The check above is the main defence.
- **Traces may be too weak** once SD1.5 images are shrunk or compressed.
- **The SDXL images are stored at 224 pixels**, so their traces were probably damaged before this project.
- **Only 3,300 pairs**, against about 179,000 in the paper. If the model overfits, 25,000 more Wiki photos are available.
- **Face swaps are not covered.** Those need a separate face model, starting from Experiment 12A.

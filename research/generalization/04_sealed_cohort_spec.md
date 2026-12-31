# Sealed evaluation cohort, v1

**Purpose:** one final, independent comparison between Experiment 9 and one locked candidate. The cohort does not exist yet and must be collected.

## Composition

400 images from 40 scene briefs. Each brief produces ten images: five fake and five real.

| Class | Images | Sources |
|---|---:|---|
| Fake | 200 | 5 generator families, 40 images each |
| Real | 200 | 5 or more cameras or phones, about 40 images each |

**Fakes.** Use five current generator families from different developers. Google Gemini, ChatGPT image generation, Midjourney and FLUX are reasonable candidates, with a fifth of your choice. Exclude StyleGAN and every Stable Diffusion model. Record the exact product, model version, date and settings.

**Reals.** Use original camera files taken by you or by people who agree in writing. Do not use images from the web, social media or existing datasets.

**Briefs.** Each brief fixes the subject type, setting, lighting, framing and shape. Every brief includes at least one visible adult face, because all training data is portraits.

| Property | Distribution across the 40 briefs |
|---|---|
| Framing | 16 close-up, 14 half-body, 10 full-body or group |
| Setting | 20 indoor, 20 outdoor |
| Shape | 10 each of 1:1, 4:5, 3:4 and 16:9 |
| Lighting | 24 ordinary, 16 difficult (low light, backlight, flash) |

Real and fake images in a brief use the same shape. If a generator cannot produce it, crop both classes in the same way.

## Collection rules

1. Write and date all 40 briefs before collecting any image.
2. Keep the first valid output for each prompt. Regenerate only if there is no face, the wrong subject or a refusal, and log every attempt.
3. Do not pick images for looking realistic or fake.
4. Save the original download or camera file. Do not send it through messaging apps, which recompress images.
5. Do not use beauty filters, AI erasers or generative edits on real photos. Record portrait mode and HDR.
6. Vary apparent age, gender and skin tone across briefs, with the same mix in both classes.

## Privacy

- Get written consent from everyone recognisable, and photograph adults only.
- Keep the images out of Git and off public storage. `data/sealed_v1/` is already ignored.
- Remove location data from working copies. Put no names in the manifest.

## Sealing

1. Fill in `manifests/sealed_cohort_template.csv` with a hash for every file.
2. Check for exact and near-duplicates against all project images. This check uses hashes only.
3. Commit the manifest hash and the analysis plan. Keep a second copy of the images off this computer.
4. Run no detector on any sealed image, including through the web application.
5. Ideally, someone other than the person training the models holds the files.

## Opening

Open once, after the candidate checkpoint, preprocessing, threshold and analysis script are locked by hash. Score both models in the same run.

- **Primary:** difference in ROC-AUC between the candidate and Experiment 9, in the equalised view.
- **Secondary:** balanced accuracy, recall and specificity at each model's locked threshold; results per generator and per camera; the raw view.
- **Uncertainty:** resample whole briefs, not single images, because the ten images in a brief are related.

After opening, the cohort is closed for good. Another candidate needs a new cohort.

## What 400 images can show

| Quantity | Approximate precision (95%) |
|---|---|
| Specificity of 90% on 200 real images | 85% to 93% |
| Recall of 50% on one generator (40 images) | 35% to 65% |
| Gain of 10 points in accuracy | Detected at least 95% of the time |
| Gain of 8 points in accuracy | Detected 83% to 95% of the time |
| Gain of 5 points in accuracy | Detected 45% to 61% of the time |

The last three rows assume the two models disagree on 20% to 30% of images. Grouping by brief will lower these figures somewhat. The cohort can confirm a clear improvement, but not a small one, and per-generator results are only indicative.

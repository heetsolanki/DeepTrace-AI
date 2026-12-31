# Dataset inventory

There is enough unopened local data for all four folds. SDXL is the limit: exactly 1,600 of its 1,920 images were never opened as test data.

**Correction to the 31 December audit.** That report called the Kaggle set 3,000 SD2.1 portraits at three sizes. Its README says otherwise: the 512-pixel images come from SD1.5, the 768-pixel images from SD2.1 and the 1024-pixel images from SDXL 1.0. That leaves 6,000 fakes no experiment has used, and a second source for SD1.5 and SDXL.

## Still images

"Opened" means scored at least once as test data. A machine-readable copy is in `manifests/dataset_inventory_v1.csv`.

| Pool | Images | Past training | Past selection | Opened | Role now |
|---|---:|---|---|---:|---|
| FFHQ (real) | 70,000 | 50,000 | 10,000 | 10,000 | Train, validation, evaluation |
| StyleGAN | 70,000 | 50,000 | 10,000 | 10,000 | Train, validation, evaluation |
| Wiki portraits (real) | 30,000 | 3,000 | 1,000 | 2,120 | Train, validation, evaluation |
| SD1.5, DeepFakeFace | 30,000 | 3,000 | 1,000 | 2,120 | Train, validation, evaluation |
| SD2.1, Kaggle 768 | 3,000 | 1,500 | 100 | 420 | Train, validation, evaluation |
| SDXL, 8clabs | 1,920 | 1,500 | 100 | 320 | Train, validation, evaluation |
| SD1.5, Kaggle 512 | 3,000 | None | None | 0 | New-source diagnostic |
| SDXL, Kaggle 1024 | 3,000 | None | None | 0 | New-source diagnostic |
| Independent benchmark | 300 | None | None | 300 | Closed |
| Manual and external sets | 24 files, 12 per folder | None | None | 24 | Closed |

The multigenerator and Experiment 7 to 10 runs used subsets of these pools. `data/finetuning` and `data/multigenerator` hold copies, not extra data.

## Video

| Pool | Videos | Past use | Role now |
|---|---:|---|---|
| FaceForensics++, first download | 1,200 | Experiments 7 to 11A; 240 opened as the first sealed test | 200 authentic frames as a diagnostic |
| FaceForensics++, second download | 2,624 | Experiment 12A; 552 opened as the second sealed test | Not used |
| Celeb-DF v2 | 518 | Opened; 75 more clips used as a development monitor | Not used |

DFDC and GenImage are not on this computer.

## What limits the conclusions

- **Origin and label are linked.** FFHQ and StyleGAN share one packager, and so do Wiki and DeepFakeFace SD1.5. The other two sources are fakes only.
- **The Kaggle images were retouched.** The author edited many of them with Photoshop, GFPGAN and upscalers. SD2.1 has no other source, so SD2.1 results mix the generator with that editing.
- **SDXL (8clabs) is stored at 224 pixels.** Its native detail was already lost before this project.
- **Everything is a portrait.** Results will not cover landscapes, objects or documents.
- **Two older results also point to weak transfer.** On the 300-image independent benchmark, Experiments 3 and 4 scored 47.7% and 45.7%, and caught 11.3% of the fakes.
- **Licences:** the Kaggle set is CC BY 4.0. The others have no licence recorded in the repository. Check them before publishing results or images.

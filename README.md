# Visual Defect Detection

Finds defective screws in photos and shows where the defect is. The model learns **only from good parts**, so it needs no labelled defects. It is a compact PyTorch implementation of [PatchCore](https://arxiv.org/abs/2106.08265), tested on the screw category of [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad).

> **Türkçe özet:** Vida fotoğraflarında kusur bulan ve yerini gösteren bir kalite kontrol projesi. Model yalnız sağlam vidalardan öğrenir. Arka planı silmek yanlış alarmları 5/123'ten 0/123'e indirdi. Son hâliyle kusurlu vidaların %85'ini yanlış alarm vermeden yakalıyor.

![Four defective screws: input, background removed, anomaly map](docs/examples.jpg)

## Results

Screw category, 320 good training images. The test set has 119 defective and 41 good screws. Each number covers 3 runs with different random seeds on that same test set, so the totals are out of 357 and 123.

| Input size | Image AUROC | AU-PRO | Defects caught | False alarms | Time per image |
|---|---|---|---|---|---|
| **320 px (default)** | **99.5** | 95.8 | **302/357 (85%)** | **0/123** | ~110 ms |
| 512 px | 99.7 | 96.0 | 296/357 (83%) | 0/123 | ~250 ms |

Time is measured on an Apple M4 laptop, one image at a time, including file reading and background removal.

**Second machine.** On an RTX 3060 Ti the same 320 px runs give 99.5 AUROC, 298/357 caught and 0/123 false alarms, at ~70 ms per image. The small difference comes from floating-point rounding, which changes which patches are kept in memory.

**Check against the paper.** With the paper's 224 px setup and a 1% memory bank, this code reaches 96.3 image AUROC. The paper reports 96.4.

### Choosing the threshold

The alarm threshold is set with 5-fold cross-validation on good training images only. I fixed the target at 1% false alarms before looking at the test results. A looser target catches more defects:

| Target false alarm rate | 320 px: caught / false alarms | 512 px: caught / false alarms |
|---|---|---|
| **1% (default)** | **85%** / 0 of 123 | 83% / 0 of 123 |
| 5% | 91% / 0 of 123 | 97% / 3 of 123 |
| 10% | 96% / 4 of 123 | 99% / 6 of 123 |

The right row depends on what costs more: shipping a bad part or re-checking a good one.

## What worked and what did not

All rows use 320 px, 280 training images, and a threshold from 40 held-out good images. Values are over the same 3 splits.

| Change | Image AUROC | False alarms | Outcome |
|---|---|---|---|
| Baseline | 97.5 | 5/123 | |
| Ignore scores outside a rough mask | 97.5 | 6/123 | No gain: dust and shadow next to the screw stayed inside the mask |
| Brightness × 1.3 | 94.0 | 10/123 | Worse: faint corner shadows became more visible |
| Gamma 0.6 | 97.3 | 8/123 | No gain |
| **Remove the background from the image** | **99.3** | **0/123** | Kept |

In the baseline, the most suspicious spot was in the background for 8 to 12 of the 41 good screws. That is why removing the background helped.

## How it works

1. **Remove the background.** Otsu thresholding finds the dark part, and edge strength separates the metal from its soft shadow. Everything else is painted flat grey.
2. **Extract features.** A WideResNet-50 pretrained on ImageNet describes each small patch of the image.
3. **Build the memory.** Greedy coreset selection keeps 22,400 representative patches from the good screws.
4. **Score.** A patch that is far from everything in memory is suspicious. The highest patch score is the image score, and the patch scores form the anomaly map.

## Run it

Tested with Python 3.12 on macOS (Apple M4) and Ubuntu 24.04 (NVIDIA RTX 3060 Ti). The code picks CUDA, Apple GPU or CPU automatically.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python agirlik_hazirla.py
```

`agirlik_hazirla.py` downloads the pretrained weights (138 MB) and verifies their checksum.

Download MVTec AD from the [official page](https://www.mvtec.com/company/research/datasets/mvtec-ad) and point to the folder that contains `screw/`:

```bash
export MVTEC_AD=/path/to/mvtec_ad
python patchcore.py --boyut 320 --kirp 320 --hafiza 22400 --kat 5 --arkasiz
python gorsellestir.py screw_320_320_h22400_k5_t0_arkasiz
python ozet.py
```

The first command trains and tests, the second draws example results, and the third lists all saved runs. Code comments and option names are in Turkish:

| Option | Meaning |
|---|---|
| `--boyut`, `--kirp` | Resize and centre-crop size in pixels |
| `--hafiza` | Number of patches kept in memory |
| `--kat`, `--hedef` | Cross-validation folds and target false alarm rate |
| `--arkasiz` | Remove the background |
| `--tohum` | Random seed |

Scores for every run are in [`sonuclar/`](sonuclar/).

## Limitations

- **Small thread damage is the weak spot.** At the default setting, 40 of 69 side-thread defects are caught.
- **Background removal expects a dark part on a plain, light surface.**
- **The scores may be slightly optimistic.** The idea of removing the background came from studying errors on the test set. New photos are needed to confirm it.
- **Only one category is tested so far.**

## Next steps

- Compare with a supervised YOLO detector, including a defect type it has never seen
- Test on my own screw photos
- Export to ONNX and run inference in C++

## Data and licence

The images in `docs/` are adapted (resized, annotated, background removed) from MVTec AD and are shared under the same licence, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Commercial use is not allowed. The dataset itself is not included.

- P. Bergmann, M. Fauser, D. Sattlegger, C. Steger. *MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.* CVPR 2019.
- K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, P. Gehler. *Towards Total Recall in Industrial Anomaly Detection.* CVPR 2022.

# Visual Defect Detection

Finds defects in product photos and shows where they are. The model learns **only from good parts**, so it needs no labelled defects. It is a compact PyTorch implementation of [PatchCore](https://arxiv.org/abs/2106.08265), tested on all 15 categories of [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad). Screws are studied in detail.

> **Türkçe özet:** Ürün fotoğraflarında kusur bulan ve yerini gösteren bir kalite kontrol projesi. Model yalnız sağlam ürünlerden öğrenir. 15 ürün türünde ortalama AUROC 99,4. Makalenin ayarıyla çalıştırınca makaledeki ortalamanın aynısını (99,0) veriyor. Vidada arka planı silmek yanlış alarmları 5/123'ten 0/123'e indirdi.

![One defect from each of the 15 categories with its anomaly map](docs/categories.jpg)

*Green: the labelled defect. Orange: where the model sees a problem. Each example is the defect with the median score in its category, not the best-looking one.*

## Results on all 15 categories

One setting for every product: 320 px, 22,400 patches in memory, threshold from good training images at a 1% false alarm target. One run per category on an RTX 3060 Ti.

| Category | Background removed | Image AUROC | AU-PRO | Defects caught | False alarms | Paper setup: this code / paper |
|---|---|---|---|---|---|---|
| Bottle |  | 100.0 | 96.7 | 63/63 (100%) | 0/20 | 100.0 / 100.0 |
| Cable |  | 98.9 | 94.8 | 73/92 (79%) | 0/58 | 99.7 / 99.3 |
| Capsule |  | 98.9 | 96.4 | 83/109 (76%) | 0/23 | 97.7 / 98.0 |
| Carpet |  | 99.0 | 96.2 | 87/89 (98%) | 11/28 | 98.5 / 98.0 |
| Grid |  | 99.8 | 96.0 | 54/57 (95%) | 0/21 | 98.4 / 98.6 |
| Hazelnut |  | 100.0 | 96.1 | 70/70 (100%) | 0/40 | 100.0 / 100.0 |
| Leather |  | 100.0 | 98.3 | 92/92 (100%) | 8/32 | 100.0 / 100.0 |
| Metal nut | yes | 99.1 | 91.1 | 90/93 (97%) | 0/22 | 99.4 / 99.7 |
| Pill | yes | 97.1 | 94.9 | 90/141 (64%) | 0/26 | 97.4 / 97.0 |
| Screw | yes | 99.4 | 95.9 | 101/119 (85%) | 0/41 | 96.3 / 96.4 |
| Tile |  | 100.0 | 91.1 | 75/84 (89%) | 0/33 | 98.9 / 99.4 |
| Toothbrush | yes | 100.0 | 93.7 | 29/30 (97%) | 0/12 | 100.0 / 100.0 |
| Transistor |  | 99.5 | 85.4 | 37/40 (92%) | 1/60 | 99.9 / 99.9 |
| Wood |  | 99.1 | 93.2 | 58/60 (97%) | 1/19 | 99.2 / 99.2 |
| Zipper |  | 99.6 | 97.2 | 118/119 (99%) | 2/32 | 99.6 / 99.2 |
| **All** | | **99.4** | **94.4** | **1120/1258 (89%)** | **23/467** | **99.0 / 99.0** |

- **The implementation matches the paper.** With the paper's 224 px setup and a 1% memory bank, the average is the same.
- **The 1% false alarm target does not hold everywhere.** Carpet and leather cause 19 of the 23 false alarms. See [what goes wrong](#what-goes-wrong-and-why).

### When is it safe to remove the background?

Removing the background only helps if the product is found correctly. The `--oto` option decides this from good training images: it removes the background only if the product area varies by less than 10% between images. It picked screw, pill, metal nut and toothbrush, and left the textures and cluttered scenes alone.

| Category | Image AUROC: before → after | Defects caught | False alarms |
|---|---|---|---|
| Toothbrush | 91.9 → **100** | 29 → 29 of 30 | 3 → **0** of 12 |
| Pill | 96.4 → **97.1** | 79 → **90** of 141 | 0 → 0 of 26 |
| Metal nut | **99.8** → 99.1 | **91** → 90 of 93 | 0 → 0 of 22 |

All three toothbrush false alarms came from a fibre lying in the corner of the photo. The metal nut got slightly worse, mostly on bent parts. There is also a cost in locating the defect: AU-PRO fell from 96.8 to 94.9 on the pill and from 96.4 to 91.1 on the metal nut.

### What goes wrong, and why

- **Carpet: 11 of 28 good images raise an alarm.** In 10 of them the fabric lies about 90° rotated compared with the training images. Rotating those 11 images back leaves 3 alarms. Rotating the other 17 creates 6 new ones. Adding copies of the training images rotated by 90° (`--dondur 90`) solves most of it: over three runs, false alarms fall from 37 of 84 to 4 of 84, and 260 instead of 262 of 267 defects are caught. The idea came from looking at the test errors, so this number may be slightly optimistic. The table above still shows the run without the copies.
- **Leather: 8 of 32.** The test photos are about 15% brighter than the training photos, but that is not the main cause: adding darker and brighter copies to the training set barely helped (18 of 96 false alarms over three runs before, 15 after). In 31 of the 32 good photos the most suspicious patch lies close to the image border, so a border effect is the likely cause. It is not fixed yet.
- **Cable: 10 of 12 swapped cables are missed.** Two wires have the same colour. In 9 of the 10 misses the anomaly map does point at the wrong wire, but the score stays just below the threshold. Each small patch looks almost normal on its own, and PatchCore scores an image by its single most unusual patch.
- **Pill: only 64% caught.** Good pills have natural red speckles that differ from pill to pill, which probably pushes the threshold up.

**Most misses are a threshold problem, not a localisation problem.** Across all categories 138 defects are missed. In 119 of them the most suspicious spot is on the real defect, and in 113 the score is within 10% of the threshold.

## Screws in detail

![Four defective screws: input, background removed, anomaly map](docs/examples.jpg)

320 good training images. The test set has 119 defective and 41 good screws. Each number covers 3 runs with different random seeds on that same test set, so the totals are out of 357 and 123.

| Input size | Image AUROC | AU-PRO | Defects caught | False alarms | Time per image |
|---|---|---|---|---|---|
| **320 px (default)** | **99.5** | 95.8 | **302/357 (85%)** | **0/123** | ~110 ms |
| 512 px | 99.7 | 96.0 | 296/357 (83%) | 0/123 | ~250 ms |

Time is measured on an Apple M4 laptop, one image at a time, including file reading and background removal.

**Second machine.** On an RTX 3060 Ti the same 320 px runs give 99.5 AUROC, 298/357 caught and 0/123 false alarms, at ~70 ms per image. The small difference comes from floating-point rounding, which changes which patches are kept in memory.

### Choosing the threshold

The alarm threshold is set with 5-fold cross-validation on good training images only. I fixed the target at 1% false alarms before looking at the test results. A looser target catches more defects:

| Target false alarm rate | 320 px: caught / false alarms | 512 px: caught / false alarms |
|---|---|---|
| **1% (default)** | **85%** / 0 of 123 | 83% / 0 of 123 |
| 5% | 91% / 0 of 123 | 97% / 3 of 123 |
| 10% | 96% / 4 of 123 | 99% / 6 of 123 |

The right row depends on what costs more: shipping a bad part or re-checking a good one.

### What worked and what did not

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

1. **Remove the background, if it is safe.** Otsu thresholding separates the product from a plain light or dark surface. On a light surface, edge strength also separates the product from its soft shadow. Everything else is painted in one flat tone.
2. **Extract features.** A WideResNet-50 pretrained on ImageNet describes each small patch of the image.
3. **Build the memory.** Greedy coreset selection keeps 22,400 representative patches from the good parts.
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

The first command trains and tests, the second draws example results, and the third lists all saved runs. For another category, let the code decide about the background:

```bash
python patchcore.py --kategori bottle --boyut 320 --kirp 320 --hafiza 22400 --kat 5 --oto
python kategoriler.py --ciz
```

`kategoriler.py` prints the 15-category table. With `--ciz` it also draws the categories you have run yourself. Code comments and option names are in Turkish:

| Option | Meaning |
|---|---|
| `--kategori` | Product category |
| `--boyut`, `--kirp` | Resize and centre-crop size in pixels |
| `--hafiza` | Number of patches kept in memory |
| `--kat`, `--hedef` | Cross-validation folds and target false alarm rate |
| `--arkasiz` | Always remove the background |
| `--oto` | Remove it only if the product is found reliably |
| `--tohum` | Random seed |

Scores for every run are in [`sonuclar/`](sonuclar/). The 15-category runs were done two at a time, so their saved timings are slower than normal.

## Limitations

- **A new camera angle or new lighting can break the threshold**, as the rotated carpet shows. It should be set again with good parts photographed under the real conditions.
- **Small thread damage is the weak spot on screws.** At the default setting, 40 of 69 side-thread defects are caught.
- **Background removal needs a plain surface.**
- **The scores may be slightly optimistic.** The idea of removing the background, and its extension to dark surfaces, came from studying errors on the test set. New photos are needed to confirm it.
- **Each category except screw was run once.**

## Next steps

- Compare with a supervised YOLO detector, including a defect type it has never seen
- Test on my own screw photos
- Export to ONNX and run inference in C++

## Data and licence

The images in `docs/` are adapted (resized, annotated, background removed) from MVTec AD and are shared under the same licence, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Commercial use is not allowed. The dataset itself is not included.

- P. Bergmann, M. Fauser, D. Sattlegger, C. Steger. *MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.* CVPR 2019.
- K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, P. Gehler. *Towards Total Recall in Industrial Anomaly Detection.* CVPR 2022.

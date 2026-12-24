# Visual Defect Detection

**Finds defects in product photos and shows where they are, after seeing only good parts.**

In a factory, good parts are easy to photograph and defects are rare and never look the same twice. So this model is not trained on defects at all. It remembers what good parts look like and raises an alarm when a new photo contains something it has never seen.

It is a compact PyTorch implementation of [PatchCore](https://arxiv.org/abs/2106.08265), written without an anomaly detection library and tested on all 15 product categories of [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), the standard benchmark for this task.

![One defect from each of the 15 categories with its anomaly map](docs/categories.jpg)

*Green: the labelled defect. Orange: where the model sees a problem. Each example is the defect with the median score in its category, not the best-looking one.*

## At a glance

| Measure | Result |
|---|---|
| Separating good from defective photos (average image AUROC) | **99.4** out of 100 |
| Defects caught | **1130 of 1258** (90%) |
| Good products flagged by mistake | **7 of 467** (1.5%, the target was 1%) |
| Same setup as the paper | **99.0**, the paper reports 99.0 |
| Speed on an RTX 3060 Ti | about 70 ms per image |

> **Türkçe özet:** Ürün fotoğraflarında kusur bulan ve yerini gösteren bir kalite kontrol projesi. Model kusurlu örnek görmez, yalnız sağlam ürünlerden öğrenir. PatchCore yöntemi hazır bir anomali kütüphanesi kullanılmadan PyTorch ile yazıldı ve MVTec AD'nin 15 ürün türünün tamamında test edildi: ortalama AUROC 99,4, kusurların %90'ı yakalandı. Makalenin ayarında sonuç makaleyle aynı (99,0). Hataların nedenleri tek tek araştırıldı. Örneğin halıda yanlış alarmların kumaşın yönünden geldiği bulundu ve üç denemenin toplamında 84 sağlam görüntüde 37'den 4'e indirildi.

## How it works

1. **Remove the background, if it is safe.** Otsu thresholding separates the product from a plain light or dark surface. On a light surface, edge strength also separates the product from its soft shadow. Everything else is painted in one flat tone.
2. **Describe the image in small patches.** A WideResNet-50 pretrained on ImageNet turns each patch into a feature vector.
3. **Build the memory.** Carpet, leather, tile and grid have no fixed direction, so rotated copies of their good photos are added first. Greedy coreset selection keeps 22,400 representative patches from the good parts.
4. **Score.** A patch that is far from everything in memory is suspicious. The highest patch score is the image score, and the patch scores form the anomaly map.
5. **Set the alarm threshold.** 5-fold cross-validation on the good training images picks the threshold for a 1% false alarm target. No defective image is used.

## Results on all 15 categories

Every product uses 320 px and 22,400 patches in memory. *Background* means it was removed, *rotated copies* means they were added to the good training photos. One run per category on an RTX 3060 Ti. The last column repeats the paper's setup (224 px, 1% of the patches in memory).

| Category | Extra step | Image AUROC | AU-PRO | Defects caught | False alarms | Paper setup: this code / paper |
|---|---|---|---|---|---|---|
| Bottle |  | 100.0 | 96.7 | 63/63 (100%) | 0/20 | 100.0 / 100.0 |
| Cable |  | 98.9 | 94.8 | 73/92 (79%) | 0/58 | 99.7 / 99.3 |
| Capsule |  | 98.9 | 96.4 | 83/109 (76%) | 0/23 | 97.7 / 98.0 |
| Carpet | rotated copies | 99.8 | 97.1 | 88/89 (99%) | 2/28 | 98.5 / 98.0 |
| Grid | rotated copies | 100.0 | 95.9 | 56/57 (98%) | 0/21 | 98.4 / 98.6 |
| Hazelnut |  | 100.0 | 96.1 | 70/70 (100%) | 0/40 | 100.0 / 100.0 |
| Leather | rotated copies | 100.0 | 98.3 | 92/92 (100%) | 1/32 | 100.0 / 100.0 |
| Metal nut | background | 99.1 | 91.1 | 90/93 (97%) | 0/22 | 99.4 / 99.7 |
| Pill | background | 97.1 | 94.9 | 90/141 (64%) | 0/26 | 97.4 / 97.0 |
| Screw | background | 99.4 | 95.9 | 101/119 (85%) | 0/41 | 96.3 / 96.4 |
| Tile | rotated copies | 100.0 | 91.1 | 82/84 (98%) | 0/33 | 98.9 / 99.4 |
| Toothbrush | background | 100.0 | 93.7 | 29/30 (97%) | 0/12 | 100.0 / 100.0 |
| Transistor |  | 99.5 | 85.4 | 37/40 (92%) | 1/60 | 99.9 / 99.9 |
| Wood |  | 99.1 | 93.2 | 58/60 (97%) | 1/19 | 99.2 / 99.2 |
| Zipper |  | 99.6 | 97.2 | 118/119 (99%) | 2/32 | 99.6 / 99.2 |
| **All** | | **99.4** | **94.5** | **1130/1258 (90%)** | **7/467** | **99.0 / 99.0** |

Without the rotated copies the totals were 1120/1258 caught and 23/467 false alarms, 19 of them on carpet and leather. The single leather run above is a lucky one: over three runs it averages 3 false alarms in 32 photos.

### Compared with the paper

Averages over the 15 categories. A row that starts with + adds one step to the row above it.

| Setup | Image AUROC | AU-PRO | Errors in 1725 images* |
|---|---|---|---|
| Paper, 224 px, 1% memory | 99.0 | 93.1 | 49 |
| This code, same setup | 99.0 | 91.8 | 47 |
| + 320 px and 22,400 patches | 98.7 | 95.0 | 45 |
| + remove the background when it is safe | **99.4** | 94.5 | **39** |
| + rotated copies for carpet, leather, tile and grid | **99.4** | 94.5 | **38** |
| *Paper, larger network (WideResNet-101, 280 px)* | 99.4 | 94.4 | not reported |
| *Paper, three networks together, 320 px* | 99.6 | 94.9 | not reported |

*\*Missed defects plus false alarms at the threshold with the best F1 score, as in the paper. That threshold is picked with the test labels. With the realistic threshold used everywhere else in this README, there are more errors.*

- **Larger images** locate defects better, but did not raise the image score on their own: the toothbrush fell from 100 to 91.9.
- **Background removal** brought most of the gain in image AUROC, mainly on screws (97.9 → 99.4) and toothbrushes (91.9 → 100).
- **Rotated copies** barely move these averages, because the four categories were already close to 100. With the realistic threshold they cut the total false alarms from 23 to 7 of 467 and catch 10 more defects.
- **Still behind the paper:** cable, metal nut and transistor by 0.4 to 0.6 points of image AUROC, and AU-PRO in the paper's own setup.

The differences are small and each of my numbers comes from a single run. The fair summary is that a smaller network reaches the level of the paper's larger one.

## What went wrong, and what I tried

I looked at every error and tested the likely causes one by one. Several of my first guesses were wrong.

### Carpet: solved with rotated copies

11 of 28 good carpets raised an alarm. In 10 of them the fabric lies about 90° rotated compared with the training photos. Totals over three runs:

| Change | Image AUROC | Defects caught | False alarms | Outcome |
|---|---|---|---|---|
| Baseline | 98.9 | 262/267 | 37/84 | |
| Gamma 0.7 on all images | 98.9 | 262/267 | 33/84 | No clear gain: single runs vary by about this much |
| 512 px instead of 320 px | 98.2 | 252/267 | 8/84 | Fewer false alarms, but visible stains are missed |
| **Add training copies rotated by 90°** | **99.8** | **260/267** | **4/84** | Kept as the best carpet setting (`--dondur 90`) |

A photo and its rotated copy are always held out together when the threshold is set.

### Rotated copies on the other products: only for surfaces without a direction

After carpet I tried the same idea on 11 more products. Bottle and hazelnut were skipped because they had no errors. Products that always lie the same way got a small tilt of ±5° instead of a full turn. Totals over three runs:

| Category | Copies | Image AUROC: before → after | Defects caught | False alarms | Outcome |
|---|---|---|---|---|---|
| Tile | 90°, 180°, 270° | 100 → 100 | 231 → **241** of 252 | 0 → 0 of 99 | Kept |
| Leather | 90°, 180°, 270° | 100 → 100 | 276 → 276 of 276 | 18 → **9** of 96 | Kept |
| Grid | 90°, 180°, 270° | 99.8 → 99.9 | 162 → **168** of 171 | 0 → 1 of 63 | Kept |
| Pill | ±5° | 97.1 → 97.2 | 265 → **287** of 423 | 0 → 0 of 78 | Not kept: +6, +19 and −3 in single runs, too unstable |
| Screw | 90°, 180°, 270° | **99.5** → 98.4 | 298 → **311** of 357 | 0 → 0 of 123 | Not kept: catches more, but separates good from bad worse in every run |
| Capsule | ±5° | 98.9 → 98.9 | 248 → 249 of 327 | 0 → 0 of 69 | No gain, and AU-PRO fell from 96.4 to 95.2 |

Metal nut, wood, cable, toothbrush, transistor and zipper were run once and changed by at most one defect or one false alarm.

### Leather: brightness was not the cause

8 of 32 good leather photos raised an alarm. They are about 15% brighter than the training photos, so I added darker and brighter training copies. It barely helped: 18 of 96 false alarms over three runs before, 15 with brightness copies and 16 with gamma copies. All defects are caught in every run.

In 31 of the 32 good photos the most suspicious patch lies close to the image border, so a border effect is the more likely cause. The rotated copies above halved the false alarms, but the border effect itself is not fixed yet.

### Background removal: only when it is safe

It only helps if the product is found correctly. The `--oto` option decides this from good training images: it removes the background only if the product area varies by less than 10% between images. It picked screw, pill, metal nut and toothbrush, and left the textures and cluttered scenes alone.

| Category | Image AUROC: before → after | Defects caught | False alarms |
|---|---|---|---|
| Toothbrush | 91.9 → **100** | 29 → 29 of 30 | 3 → **0** of 12 |
| Pill | 96.4 → **97.1** | 79 → **90** of 141 | 0 → 0 of 26 |
| Metal nut | **99.8** → 99.1 | **91** → 90 of 93 | 0 → 0 of 22 |

All three toothbrush false alarms came from a fibre lying in the corner of the photo. The metal nut got slightly worse, mostly on bent parts. There is also a cost in locating the defect: AU-PRO fell from 96.8 to 94.9 on the pill and from 96.4 to 91.1 on the metal nut.

### Missed defects: mostly just below the threshold

This count was made before the rotated copies were added, which brought the misses from 138 down to 128. In 119 of the 138 the most suspicious spot is on the real defect, and in 113 the score is within 10% of the threshold. The model usually looks at the right place but is not sure enough.

- **Pill: 64% caught.** Good pills have natural red speckles that differ from pill to pill, which probably pushes the threshold up.
- **Cable: 10 of 12 swapped cables are missed.** Two wires have the same colour. In 9 of the 10 misses the anomaly map does point at the wrong wire, but each small patch looks almost normal on its own, and PatchCore scores an image by its single most unusual patch.

## Screws in detail

Screws were the first category and were studied in the most depth.

![Four defective screws: input, background removed, anomaly map](docs/examples.jpg)

<details>
<summary><b>Image size, threshold choice and experiments on screws</b></summary>

320 good training images. The test set has 119 defective and 41 good screws. Each number covers 3 runs with different random seeds on that same test set, so the totals are out of 357 and 123.

| Input size | Image AUROC | AU-PRO | Defects caught | False alarms | Time per image |
|---|---|---|---|---|---|
| **320 px (default)** | **99.5** | 95.8 | **302/357 (85%)** | **0/123** | ~110 ms |
| 512 px | 99.7 | 96.0 | 296/357 (83%) | 0/123 | ~250 ms |

Time is measured on an Apple M4 laptop, one image at a time, including file reading and background removal.

**Second machine.** On an RTX 3060 Ti the same 320 px runs give 99.5 AUROC, 298/357 caught and 0/123 false alarms, at ~70 ms per image. The small difference comes from floating-point rounding, which changes which patches are kept in memory.

#### Choosing the threshold

The alarm threshold is set with 5-fold cross-validation on good training images only. I fixed the target at 1% false alarms before looking at the test results. A looser target catches more defects:

| Target false alarm rate | 320 px: caught / false alarms | 512 px: caught / false alarms |
|---|---|---|
| **1% (default)** | **85%** / 0 of 123 | 83% / 0 of 123 |
| 5% | 91% / 0 of 123 | 97% / 3 of 123 |
| 10% | 96% / 4 of 123 | 99% / 6 of 123 |

The right row depends on what costs more: shipping a bad part or re-checking a good one.

#### What worked and what did not

All rows use 320 px, 280 training images, and a threshold from 40 held-out good images. Values are over the same 3 splits.

| Change | Image AUROC | False alarms | Outcome |
|---|---|---|---|
| Baseline | 97.5 | 5/123 | |
| Ignore scores outside a rough mask | 97.5 | 6/123 | No gain: dust and shadow next to the screw stayed inside the mask |
| Brightness × 1.3 | 94.0 | 10/123 | Worse: faint corner shadows became more visible |
| Gamma 0.6 | 97.3 | 8/123 | No gain |
| **Remove the background from the image** | **99.3** | **0/123** | Kept |

In the baseline, the most suspicious spot was in the background for 8 to 12 of the 41 good screws. That is why removing the background helped.

</details>

## Run it

Tested with Python 3.12 on macOS (Apple M4) and Ubuntu 24.04 (NVIDIA RTX 3060 Ti). The code picks CUDA, Apple GPU or CPU automatically.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python agirlik_hazirla.py
```

`agirlik_hazirla.py` downloads the pretrained weights (138 MB) and verifies their checksum.

Download MVTec AD from the [official page](https://www.mvtec.com/company/research/datasets/mvtec-ad) and point to the folder that contains `screw/`. Then test any category and let the code decide about the background:

```bash
export MVTEC_AD=/path/to/mvtec_ad
python patchcore.py --kategori bottle --boyut 320 --kirp 320 --hafiza 22400 --kat 5 --oto
python kategoriler.py --ciz
```

`kategoriler.py` prints the 15-category table. With `--ciz` it also draws the categories you have run yourself. Two more examples, tile with rotated copies and the screw test with its pictures:

```bash
python patchcore.py --kategori tile --boyut 320 --kirp 320 --hafiza 22400 --kat 5 --dondur 90 180 270
python patchcore.py --kategori screw --boyut 320 --kirp 320 --hafiza 22400 --kat 5 --arkasiz
python gorsellestir.py screw_320_320_h22400_k5_t0_arkasiz
```

`python ozet.py` lists all saved runs. Code comments and option names are in Turkish:

| Option | Meaning |
|---|---|
| `--kategori` | Product category |
| `--boyut`, `--kirp` | Resize and centre-crop size in pixels |
| `--hafiza` | Number of patches kept in memory |
| `--kat`, `--hedef` | Cross-validation folds and target false alarm rate |
| `--oto` | Remove the background only if the product is found reliably |
| `--arkasiz` | Always remove the background |
| `--dondur` | Add rotated training copies: `90 180 270` for surfaces without a direction (the carpet runs use only `90`), or a small tilt such as `-5 5` |
| `--parlak_kopya`, `--gama_kopya` | Add training copies with changed brightness or gamma |
| `--parlaklik`, `--gama` | Change the brightness or gamma of every image |
| `--tohum` | Random seed |

Scores for every run are in [`sonuclar/`](sonuclar/). Many runs were done in parallel, so their saved timings are slower than normal.

## Limitations

- **Tested only on MVTec AD so far.** Real production photos will differ.
- **A new camera angle or new lighting can break the threshold**, as the rotated carpet shows. It should be set again with good parts photographed under the real conditions.
- **Some scores may be slightly optimistic.** Background removal and the rotated carpet copies are ideas that came from studying errors on the test set, and the products that keep rotated copies were chosen after seeing their test results. New photos are needed to confirm them.
- **Most categories were run once.** Only screw, carpet, leather, tile, grid, pill and capsule were run three times.
- **Background removal needs a plain surface.**
- **Small thread damage is the weak spot on screws.** At the default setting, 40 of 69 side-thread defects are caught.

## Next steps

- A live demo that anyone can try
- Test on photos of my own parts
- Compare with a supervised YOLO detector, including a defect type it has never seen
- Fix the border effect on leather

## Data and licence

The images in `docs/` are adapted (resized, annotated, background removed) from MVTec AD and are shared under the same licence, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Commercial use is not allowed. The dataset itself is not included.

- P. Bergmann, M. Fauser, D. Sattlegger, C. Steger. *MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.* CVPR 2019.
- K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, P. Gehler. *Towards Total Recall in Industrial Anomaly Detection.* CVPR 2022.

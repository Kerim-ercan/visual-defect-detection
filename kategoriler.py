"""15 MVTec AD kategorisinin sonuçlarını tek tabloda toplar, her birinden bir örnek çizer.

Kullanım: python kategoriler.py [--ciz]
Örnek seçimi: her kategoride skoru ortanca olan kusurlu görüntü (en güzel çıkan değil).
"""
import json
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation

from patchcore import KOK, VERI, goruntu_ac, maske_oku, test_listesi

# PatchCore makalesi, Tablo S1, "PatchCore-1" satırı (görüntü AUROC)
MAKALE = dict(bottle=100, cable=99.3, capsule=98.0, carpet=98.0, grid=98.6, hazelnut=100, leather=100, metal_nut=99.7,
              pill=97.0, screw=96.4, tile=99.4, toothbrush=100, transistor=99.9, wood=99.2, zipper=99.2)
# Belli bir yönü olmayan yüzeyler: eğitime döndürülmüş kopyalar eklenir (--dondur)
KOPYA = dict(carpet="_r90", leather="_r90_r180_r270", tile="_r90_r180_r270", grid="_r90_r180_r270")
S = KOK / "sonuclar"


def oku(ad):
    yol = S / ad / "sonuc.json"
    return json.loads(yol.read_text()) if yol.exists() else None


def kosu(k):
    """Kategorinin 320 piksel testi. Yönsüz yüzeylerde kopyalı test. Arka planı silinmiş sürüm varsa (--oto öyle karar verdiyse) o."""
    if k == "screw":
        return "rtx3060ti_320_t0"  # diğer 14 kategoriyle aynı makine ve aynı ayar
    ad = f"{k}_320_320_h22400_k5_t0"
    if k in KOPYA and oku(ad + KOPYA[k]):
        return ad + KOPYA[k]
    return ad + "_arkasiz" if oku(ad + "_arkasiz") else ad


toplam, satir = [], []
print(f"{'kategori':11} {'ek adım':10}  AUROC  AU-PRO  yakalanan      y.alarm   | makale ayarı: biz / makale")
for k in MAKALE:
    ad = kosu(k)
    r = oku(ad)
    if not r:
        continue
    silinen = r["ayar"]["arkasiz"]
    au, pro = 100 * r["goruntu_auroc"], 100 * r["au_pro"]
    y, f = r["yakalanan"], r["yanlis_alarm"]
    ys, fs = ([int(v) for v in x.split("/")] for x in (y, f))
    m = oku(f"{k}_256_224_c0.01_d0_t0")
    biz = 100 * m["goruntu_auroc"] if m else float("nan")
    toplam.append((au, pro, *ys, *fs, biz, MAKALE[k]))
    satir.append((k, ad))
    print(f"{k:11} {'arkasiz' if silinen else 'kopyali' if r['ayar'].get('dondur') else '-':10}  {au:5.1f}  {pro:5.1f}   {y:>8} %{100 * ys[0] / ys[1]:<4.0f} {f:>7}   | {biz:5.1f} / {MAKALE[k]}")
t = np.array(toplam)
print(f"{'ORTALAMA':24}{t[:, 0].mean():5.1f}  {t[:, 1].mean():5.1f}   {t[:, 2].sum():.0f}/{t[:, 3].sum():.0f} %{100 * t[:, 2].sum() / t[:, 3].sum():.0f}"
      f"  {t[:, 4].sum():.0f}/{t[:, 5].sum():.0f}   | {t[:, 6].mean():.1f} / {t[:, 7].mean():.1f}")

if "--ciz" in sys.argv:
    B, U = 210, 26
    tuval = Image.new("RGB", (5 * (2 * B + 14) - 14, 3 * (B + U + 8) - 8), "white")
    c = ImageDraw.Draw(tuval)
    font = ImageFont.load_default(17)
    for n, (k, ad) in enumerate(satir):
        if k == "screw" and not (S / ad / "haritalar.npz").exists():
            ad = "screw_320_320_h22400_k5_t0_arkasiz"
        if not (S / ad / "haritalar.npz").exists():  # haritalar depoda yok, test bu bilgisayarda çalışınca oluşur
            print(k, "çizilmedi: önce patchcore.py ile test edilmeli")
            continue
        r, H = oku(ad), np.load(S / ad / "haritalar.npz")["harita"].astype(np.float32)
        liste = test_listesi(VERI / k)
        skor = np.array([s["skor"] for s in r["skorlar"]])
        hatali = np.array([t != "good" for _, t, _ in liste])
        i = np.where(hatali)[0][np.argsort(skor[hatali])[hatali.sum() // 2]]
        alt, ust = np.percentile(H[~hatali], 99), np.percentile(H[hatali], 99.8)
        img = np.array(goruntu_ac(liste[i][0], 320, 320)).astype(float)
        g = np.clip((H[i] - alt) / (ust - alt), 0, 1)[..., None]
        isi = img * (1 - .7 * g) + np.array([255, 60, 0]) * .7 * g
        m = maske_oku(liste[i][2], 320, 320)
        img[binary_dilation(m, iterations=3) & ~binary_dilation(m, iterations=1)] = [0, 210, 80]
        X, Y = (n % 5) * (2 * B + 14), (n // 5) * (B + U + 8)
        c.text((X + 2, Y + 3), f"{k}: {liste[i][1].replace('_', ' ')}", "black", font)
        for q, im in enumerate((img, isi)):
            tuval.paste(Image.fromarray(im.astype(np.uint8)).resize((B, B), Image.LANCZOS), (X + q * B, Y + U))
    tuval.save(KOK / "docs" / "categories.jpg", quality=86)
    print(KOK / "docs" / "categories.jpg")

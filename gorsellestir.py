"""Bir test sonucundan örnek ısı haritaları çizer: yakalanan, kaçan, yanlış alarm.

Kullanım: python gorsellestir.py screw_320_320_c0.05_d40_t0
"""
import collections
import json
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation

from patchcore import KOK, VERI, maske_oku, ortadan_kirp, test_listesi

TUR = dict(manipulated_front="uç bozuk", scratch_head="başta çizik", scratch_neck="boyunda çizik",
           thread_side="diş (yan)", thread_top="diş (üst)", good="sağlam")
ad = sys.argv[1]
r = json.loads((KOK / "sonuclar" / ad / "sonuc.json").read_text())
harita = np.load(KOK / "sonuclar" / ad / "haritalar.npz")["harita"].astype(np.float32)
boyut, kirp, esik = r["ayar"]["boyut"], r["ayar"]["kirp"], r["esik"]
liste = test_listesi(VERI / r["ayar"]["kategori"])
skor = np.array([s["skor"] for s in r["skorlar"]])
tur = np.array([t for _, t, _ in liste])
hatali = tur != "good"
kacan = np.where(hatali & (skor <= esik))[0]
yanlis = np.where(~hatali & (skor > esik))[0]
print("kaçan", collections.Counter(tur[kacan].tolist()), "| yanlış alarm", [liste[i][0].name for i in yanlis])

urun = harita[~hatali]
alt, ust = np.percentile(urun[urun > 0.5 * np.median(urun[urun > 0])], 60), np.percentile(harita[hatali], 99.9)
S = 300


def kare(i):
    img = Image.open(liste[i][0]).convert("RGB").resize((boyut, boyut))
    img = np.array(ortadan_kirp(img, kirp) if kirp < boyut else img).astype(float)
    g = np.clip((harita[i] - alt) / (ust - alt), 0, 1)[..., None]
    isi = img * (1 - 0.65 * g) + np.array([255, 60, 0]) * 0.65 * g
    m = maske_oku(liste[i][2], boyut, kirp)
    img[binary_dilation(m, iterations=3) & ~binary_dilation(m, iterations=2)] = [0, 170, 60]
    return [Image.fromarray(a.astype(np.uint8)).resize((S, S)) for a in (img, isi)]


def sec(ids, n):
    ids = ids[np.argsort(skor[ids])]
    return ids[np.linspace(0, len(ids) - 1, min(n, len(ids))).astype(int)]


satirlar = [("Yakalandı", sec(np.where(hatali & (skor > esik))[0], 3)),
            ("Kaçtı", sec(kacan, 3)), ("Yanlış alarm", sec(yanlis, 3))]
try:
    font = ImageFont.truetype("Arial.ttf", 20)
except OSError:
    font = ImageFont.load_default(20)
tuval = Image.new("RGB", (3 * (2 * S + 24) + 24, 3 * (S + 44) + 50), "white")
c = ImageDraw.Draw(tuval)
c.text((24, 14), f"Eşik {esik:.2f}. Yeşil çizgi: gerçek kusur. Turuncu: modelin şüphelendiği yer.", "black", font)
for y, (baslik, ids) in enumerate(satirlar):
    for x, i in enumerate(ids):
        X, Y = 24 + x * (2 * S + 24), 50 + y * (S + 44)
        c.text((X, Y + 8), f"{baslik}: {TUR.get(tur[i], tur[i])}, skor {skor[i]:.2f}", "black", font)
        for k, im in enumerate(kare(i)):
            tuval.paste(im, (X + k * S, Y + 36))
cikti = KOK / "sonuclar" / ad / "ornekler.jpg"
tuval.save(cikti, quality=88)
print(cikti)

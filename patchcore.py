"""PatchCore (Roth ve diğerleri, CVPR 2022) - sade bir uygulama.

Fikir: yalnız sağlam ürünlerin küçük parçalarını (patch) hafızaya al. Yeni bir
görüntüde hafızadaki hiçbir parçaya benzemeyen yer varsa orası kusurludur.

Kullanım:
    python patchcore.py --kategori screw --boyut 256 --kirp 224 --coreset 0.01
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from scipy.ndimage import gaussian_filter, label
from sklearn.metrics import roc_auc_score
from torchvision.models import wide_resnet50_2

KOK = Path(__file__).resolve().parent
VERI = Path(os.environ.get("MVTEC_AD", KOK.parent / "dataset"))  # içinde screw/ gibi klasörler olmalı
AGIRLIK = KOK / "agirliklar" / "wide_resnet50_2.pt"
ORT = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def cihaz_sec():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# --- veri -------------------------------------------------------------------
def ortadan_kirp(img, k):
    w, h = img.size
    x, y = (w - k) // 2, (h - k) // 2
    return img.crop((x, y, x + k, y + k))


def goruntu_ac(yol, boyut, kirp):
    img = Image.open(yol).convert("RGB").resize((boyut, boyut), Image.BILINEAR)
    return ortadan_kirp(img, kirp) if kirp < boyut else img


def cevir(img, aci):
    """Görüntüyü derece cinsinden çevirir. Eğik açılarda boş kalan köşeler ayna görüntüsüyle dolar."""
    if aci % 90 == 0:
        return img.rotate(aci)
    pay = img.width // 4
    x = np.pad(np.array(img), ((pay, pay), (pay, pay), (0, 0)), mode="reflect")
    return ortadan_kirp(Image.fromarray(x).rotate(aci, Image.BICUBIC), img.width)


def tensore(img, parlaklik=1.0, gama=1.0):
    x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255
    x = (x * parlaklik).clamp(0, 1) ** gama  # gama < 1 koyu yerleri daha çok açar
    return (x - ORT) / STD


def otsu(gri):
    """Açık ve koyu pikselleri en iyi ayıran gri değer."""
    p = np.bincount(gri.astype(np.uint8).ravel(), minlength=256) / gri.size
    w, m = np.cumsum(p), np.cumsum(p * np.arange(256))
    return int(((m[-1] * w - m) ** 2 / np.maximum(w * (1 - w), 1e-9))[:-1].argmax())


def en_buyuk_parca(m):
    etiket, adet = label(m)
    if adet == 0:
        return m
    return ndimage.binary_fill_holes(etiket == 1 + np.bincount(etiket.ravel())[1:].argmax())


def zemin_koyu(gri):
    """Görüntünün kenarları koyu taraftaysa zemin koyudur."""
    kenar = np.concatenate([gri[:5].ravel(), gri[-5:].ravel(), gri[:, :5].ravel(), gri[:, -5:].ravel()])
    return np.median(kenar) <= otsu(gri)


def urun_bul(img):
    """Düz zemindeki ürünün maskesi. Gölgeyi ve tozu dışarıda bırakır, küçük bir pay ekler."""
    gri = gaussian_filter(np.array(img.convert("L")).astype(np.float32), 0.7)
    k = gri.shape[0] / 320  # adımlar 320 piksele göre ayarlandı

    def kapat(m, n):
        n = max(1, round(n * k))
        return ndimage.binary_closing(np.pad(m, 2 * n), iterations=n)[2 * n:-2 * n, 2 * n:-2 * n]

    def genislet(m, n):
        return ndimage.binary_dilation(m, iterations=max(1, round(n * k)))

    if zemin_koyu(gri):  # koyu zeminde gölge görünmez, parlak olan en büyük parça yeter
        return genislet(en_buyuk_parca(kapat(gri > otsu(gri), 4)), 3)
    # 1) kaba bölge: zeminden koyu olan her şey (gölge dahil)
    kaba = en_buyuk_parca(kapat(gri <= otsu(gri), 4))
    if not kaba.any():
        return np.ones(gri.shape, bool)  # ürün bulunamadıysa her yere bak
    # 2) ince sınır: koyu metal veya keskin kenar (gölgenin kenarı yumuşaktır)
    kenar = ndimage.gaussian_gradient_magnitude(gri, 1)
    kenar_esik = otsu(np.clip(kenar[genislet(kaba, 4)] * 4, 0, 255)) / 4
    ince = ((gri <= otsu(gri[kaba])) | (kenar > kenar_esik)) & genislet(kaba, 3)
    ince = en_buyuk_parca(kapat(ince, 1))  # yakındaki tozlar boşluk kapatmadan önce elensin
    ince = ndimage.binary_opening(en_buyuk_parca(kapat(ince, 3)))
    return genislet(en_buyuk_parca(ince), 3)


def arka_plani_sil(img):
    """Ürünün dışını düz bir tonla doldurur. Görüntüyü ve maskeyi döndürür."""
    m = urun_bul(img)
    x = np.array(img)
    x[~m] = 20 if zemin_koyu(np.array(img.convert("L"))) else 200
    return Image.fromarray(x), m


def maske_kararli(yollar, boyut, kirp):
    """Arka plan silme bu üründe güvenli mi? Yalnız sağlam eğitim görüntülerine bakar.

    Ürünün kapladığı alan görüntüden görüntüye %10'dan az oynuyorsa maske ürünü doğru buluyordur.
    """
    alan = np.array([urun_bul(goruntu_ac(y, boyut, kirp)).mean() for y in yollar])
    ortanca = np.median(alan)
    return bool(ortanca < 0.9 and np.ptp(alan) / ortanca < 0.1)


def parca_maskesi(maske, h, w):
    """Hangi parçalar ürüne değiyor? (h*w uzunlukta bool)"""
    m = torch.from_numpy(maske).float()[None, None]
    return F.adaptive_max_pool2d(m, (h, w))[0, 0].flatten() > 0


def maske_oku(yol, boyut, kirp):
    if yol is None:
        return np.zeros((kirp, kirp), bool)
    img = Image.open(yol).convert("L").resize((boyut, boyut), Image.NEAREST)
    if kirp < boyut:
        img = ortadan_kirp(img, kirp)
    return np.array(img) > 127


def test_listesi(kok):
    liste = []
    for yol in sorted((kok / "test").glob("*/*.png")):
        tur = yol.parent.name
        maske = None if tur == "good" else kok / "ground_truth" / tur / f"{yol.stem}_mask.png"
        liste.append((yol, tur, maske))
    return liste


# --- özellik çıkarma ---------------------------------------------------------
class Ozellik(torch.nn.Module):
    """ImageNet'te eğitilmiş ağın 2. ve 3. bloklarından parça özellikleri."""

    def __init__(self):
        super().__init__()
        ag = wide_resnet50_2(weights=None)
        ag.load_state_dict(torch.load(AGIRLIK, map_location="cpu", weights_only=True))
        self.govde = torch.nn.Sequential(ag.conv1, ag.bn1, ag.relu, ag.maxpool, ag.layer1)
        self.blok2, self.blok3 = ag.layer2, ag.layer3
        self.eval().requires_grad_(False)

    def forward(self, x):
        a = self.blok2(self.govde(x))
        b = self.blok3(a)
        # her parçaya komşularının ortalamasını kat
        a, b = (F.avg_pool2d(t, 3, 1, 1) for t in (a, b))
        b = F.interpolate(b, size=a.shape[-2:], mode="bilinear", align_corners=False)
        # makaledeki 1024 boyuta indirme: 3. bloğun kanalları ikişer ortalanır,
        # böylece küçük ayrıntıyı gören 2. blok uzaklıkta daha ağır basar
        b = b.unflatten(1, (-1, 2)).mean(2)
        return torch.cat([a, b], 1)  # N x 1024 x H x W


@torch.inference_mode()
def parcalari_topla(model, yollar, boyut, kirp, cihaz, arkasiz=False, isik=(1.0, 1.0), grup=16, aci=0):
    """Her görüntü için bir parça matrisi döndürür (liste). aci: görüntüyü önce bu kadar derece çevir."""
    parca = []
    for i in range(0, len(yollar), grup):
        imgler = [cevir(goruntu_ac(y, boyut, kirp), aci) for y in yollar[i:i + grup]]
        if arkasiz:
            imgler, maskeler = zip(*map(arka_plani_sil, imgler))
        o = model(torch.stack([tensore(m, *isik) for m in imgler]).to(cihaz))
        h, w = o.shape[-2:]
        o = o.permute(0, 2, 3, 1).flatten(1, 2).half().cpu()  # N x parça x özellik
        parca += [q[parca_maskesi(m, h, w)] for q, m in zip(o, maskeler)] if arkasiz else list(o)
    return parca


# --- hafıza: coreset seçimi --------------------------------------------------
@torch.inference_mode()
def coreset_sec(ozellik, oran, cihaz, tohum=0):
    """Açgözlü k-center: her adımda seçilenlere en uzak parçayı ekle."""
    uret = torch.Generator().manual_seed(tohum)
    n, d = ozellik.shape
    yansit = (torch.randn(d, 128, generator=uret) / 128 ** 0.5).to(cihaz)
    z = torch.cat([p.to(cihaz).float() @ yansit for p in ozellik.split(50_000)])
    kare = (z * z).sum(1)
    adet = max(1, int(n * oran))
    sec = torch.randint(n, (1,), generator=uret).to(cihaz)
    uzak = torch.full((n,), float("inf"), device=cihaz)
    secilen = []
    for _ in range(adet):
        secilen.append(sec)
        c = z[sec]
        uzak = torch.minimum(uzak, kare + (c * c).sum() - 2 * (z @ c.T).squeeze(1))
        sec = uzak.argmax().view(1)
    return ozellik[torch.cat(secilen).cpu()]


@torch.inference_mode()
def en_yakin(sorgu, hafiza, hafiza_kare):
    uz = (sorgu * sorgu).sum(1, keepdim=True) + hafiza_kare - 2 * sorgu @ hafiza.T
    return uz.min(1).values.clamp_min(0).sqrt()


def capraz_skorlar(parcalar, oran, cihaz, kat=5, tohum=0, kopya=1):
    """Her sağlam görüntüyü, onu hiç görmemiş bir hafızayla puanlar.

    kopya > 1: listede önce asıl görüntüler, sonra aynı sırayla değiştirilmiş kopyaları vardır.
    Bir görüntü ve kopyaları hep birlikte dışarıda kalır, yoksa hafıza onu önceden görmüş olurdu.
    """
    n = len(parcalar) // kopya
    sira = np.random.default_rng(tohum).permutation(n)
    skor = np.zeros(len(parcalar))
    for k in range(kat):
        disarida = {i + n * j for i in sira[k::kat].tolist() for j in range(kopya)}
        h = coreset_sec(torch.cat([p for i, p in enumerate(parcalar) if i not in disarida]),
                        oran, cihaz, tohum).to(cihaz).float()
        kare = (h ** 2).sum(1)
        for i in disarida:
            skor[i] = float(en_yakin(parcalar[i].to(cihaz).float(), h, kare).max())
    return skor


class PatchCore:
    def __init__(self, model, hafiza, boyut, kirp, cihaz, arkasiz=False, isik=(1.0, 1.0)):
        self.model, self.boyut, self.kirp, self.cihaz = model, boyut, kirp, cihaz
        self.arkasiz, self.isik = arkasiz, isik
        self.hafiza = hafiza.to(cihaz).float()
        self.kare = (self.hafiza ** 2).sum(1)

    @torch.inference_mode()
    def tahmin(self, yol):
        """Görüntü skoru ve piksel ısı haritası."""
        img = goruntu_ac(yol, self.boyut, self.kirp)
        if self.arkasiz:
            img, maske = arka_plani_sil(img)
        o = self.model(tensore(img, *self.isik)[None].to(self.cihaz))
        h, w = o.shape[-2:]
        uz = en_yakin(o[0].permute(1, 2, 0).reshape(h * w, -1), self.hafiza, self.kare)
        if self.arkasiz:
            uz = uz * parca_maskesi(maske, h, w).to(self.cihaz)
        harita = F.interpolate(uz.view(1, 1, h, w), size=(self.kirp, self.kirp),
                               mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        return float(uz.max()), gaussian_filter(harita, sigma=4)


# --- ölçüm -------------------------------------------------------------------
def au_pro(haritalar, maskeler, fpr_sinir=0.3):
    """Her kusur bölgesini eşit sayan yer bulma skoru (0-1)."""
    temiz = np.sort(np.concatenate([h[~m] for h, m in zip(haritalar, maskeler)]))
    esikler = temiz[::-1][np.linspace(0, int(len(temiz) * fpr_sinir) - 1, 400).astype(int)]
    fpr = 1 - np.searchsorted(temiz, esikler, "left") / len(temiz)
    kapsama = []
    for h, m in zip(haritalar, maskeler):
        etiket, adet = label(m, structure=np.ones((3, 3)))
        for k in range(1, adet + 1):
            v = np.sort(h[etiket == k])
            kapsama.append(1 - np.searchsorted(v, esikler, "left") / len(v))
    fpr, pro = np.r_[0, fpr], np.r_[0, np.mean(kapsama, 0)]
    tut = fpr <= fpr_sinir
    return float(np.trapezoid(pro[tut], fpr[tut]) / fpr[tut][-1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kategori", default="screw")
    p.add_argument("--boyut", type=int, default=256)
    p.add_argument("--kirp", type=int, default=224)
    p.add_argument("--coreset", type=float, default=0.01)
    p.add_argument("--dogrulama", type=int, default=0,
                   help="eşik seçmek için eğitimden ayrılacak sağlam görüntü sayısı")
    p.add_argument("--kat", type=int, default=0,
                   help="eşiği bu kadar gruplu çapraz doğrulamayla seç (--dogrulama yerine)")
    p.add_argument("--hedef", type=float, default=0.01,
                   help="--kat ile: sağlam ürünlerde razı olunan yanlış alarm oranı")
    p.add_argument("--arkasiz", action="store_true", help="arka planı sil, yalnız ürüne bak")
    p.add_argument("--oto", action="store_true", help="arka planı yalnız ürün maskesi kararlıysa sil")
    p.add_argument("--parlaklik", type=float, default=1.0, help="görüntüyü bu sayıyla çarp (1 = dokunma)")
    p.add_argument("--gama", type=float, default=1.0, help="1'den küçükse koyu yerleri açar (1 = dokunma)")
    p.add_argument("--dondur", type=int, nargs="*", default=[],
                   help="eğitime bu açılarda döndürülmüş kopyalar ekle: yönü önemsiz ürünlerde 90 180 270, "
                        "hep aynı yönde duranlarda küçük bir eğim, örnek: -5 5")
    p.add_argument("--parlak_kopya", type=float, nargs="*", default=[],
                   help="eğitime parlaklığı bu sayılarla çarpılmış kopyalar ekle, örnek: 0.85 1.15")
    p.add_argument("--gama_kopya", type=float, nargs="*", default=[],
                   help="eğitime bu gamalarla değiştirilmiş kopyalar ekle, örnek: 0.88 1.15")
    p.add_argument("--hafiza", type=int, default=None,
                   help="hafızadaki parça sayısı (verilirse --coreset yerine geçer)")
    p.add_argument("--tohum", type=int, default=0)
    p.add_argument("--ad", default=None)
    a = p.parse_args()
    if a.kat and a.dogrulama:
        p.error("--kat ve --dogrulama birlikte kullanılamaz")

    cihaz = cihaz_sec()
    kok = VERI / a.kategori
    egitim = sorted((kok / "train" / "good").glob("*.png"))
    test = test_listesi(kok)
    karisik = np.random.default_rng(a.tohum).permutation(len(egitim))
    dogrulama = [egitim[i] for i in karisik[:a.dogrulama]]
    egitim = [egitim[i] for i in sorted(karisik[a.dogrulama:])]

    if a.oto:
        a.arkasiz = maske_kararli(egitim, a.boyut, a.kirp)
        print("arka plan:", "silinecek" if a.arkasiz else "olduğu gibi kalacak", flush=True)

    model = Ozellik().to(cihaz)
    t0 = time.time()
    # (açı, parlaklık, gama): önce asıl görüntüler, sonra istenen kopyalar
    kopyalar = [(0, 1, 1), *((d, 1, 1) for d in a.dondur), *((0, p, 1) for p in a.parlak_kopya),
                *((0, 1, g) for g in a.gama_kopya)]
    parcalar = []
    for aci, pk, gk in kopyalar:
        parcalar += parcalari_topla(model, egitim, a.boyut, a.kirp, cihaz, a.arkasiz,
                                    (a.parlaklik * pk, a.gama * gk), aci=aci)
    ozellik = torch.cat(parcalar)
    t1 = time.time()
    oran = min(1, a.hafiza / len(ozellik)) if a.hafiza else a.coreset
    hafiza = coreset_sec(ozellik, oran, cihaz, a.tohum)
    t2 = time.time()
    print(f"{cihaz}: {len(egitim)} görüntü, {len(ozellik)} parça -> hafıza {len(hafiza)} | "
          f"özellik {t1 - t0:.0f} sn, coreset {t2 - t1:.0f} sn", flush=True)
    del ozellik  # aynı parçalar "parcalar" içinde duruyor, bellekte iki kez kalmasın

    pc = PatchCore(model, hafiza, a.boyut, a.kirp, cihaz, a.arkasiz, (a.parlaklik, a.gama))
    pc.tahmin(test[0][0])  # ısınma
    esik = max((pc.tahmin(y)[0] for y in dogrulama), default=None)
    capraz = None
    if a.kat:
        t3 = time.time()
        capraz = capraz_skorlar(parcalar, oran, cihaz, a.kat, a.tohum, len(kopyalar))
        esik = float(np.quantile(capraz, 1 - a.hedef, method="higher"))
        print(f"çapraz doğrulama: {len(capraz)} skor, eşik {esik:.3f} | {time.time() - t3:.0f} sn", flush=True)
    skor, harita, maske, sure = [], [], [], []
    for yol, _, m in test:
        t = time.perf_counter()
        s, h = pc.tahmin(yol)
        sure.append(time.perf_counter() - t)
        skor.append(s)
        harita.append(h)
        maske.append(maske_oku(m, a.boyut, a.kirp))
    skor = np.array(skor)
    tur = np.array([t for _, t, _ in test])
    hatali = tur != "good"

    sonuc = dict(
        ayar=vars(a), cihaz=str(cihaz), egitim=len(egitim), hafiza=len(hafiza),
        goruntu_auroc=roc_auc_score(hatali, skor),
        piksel_auroc=roc_auc_score(np.stack(maske).ravel(), np.stack(harita).ravel()),
        au_pro=au_pro(harita, maske),
        tur_auroc={t: roc_auc_score(hatali[(tur == t) | ~hatali], skor[(tur == t) | ~hatali])
                   for t in sorted(set(tur[hatali]))},
        ms_ortanca=1000 * float(np.median(sure)),
        kirpmada_kaybolan_kusur=int(sum(not m.any() for m, h in zip(maske, hatali) if h)),
    )
    if esik is not None:
        sonuc["esik"] = esik
        sonuc["yakalanan"] = f"{int((skor[hatali] > esik).sum())}/{int(hatali.sum())}"
        sonuc["yanlis_alarm"] = f"{int((skor[~hatali] > esik).sum())}/{int((~hatali).sum())}"
    ad = a.ad or (f"{a.kategori}_{a.boyut}_{a.kirp}_{f'h{a.hafiza}' if a.hafiza else f'c{a.coreset:g}'}"
                  f"_{f'k{a.kat}' if a.kat else f'd{a.dogrulama}'}_t{a.tohum}{'_arkasiz' if a.arkasiz else ''}"
                  f"{f'_p{a.parlaklik:g}' if a.parlaklik != 1 else ''}{f'_g{a.gama:g}' if a.gama != 1 else ''}"
                  f"{''.join(f'_r{d}' for d in a.dondur)}{''.join(f'_pk{x:g}' for x in a.parlak_kopya)}"
                  f"{''.join(f'_gk{x:g}' for x in a.gama_kopya)}")
    cikti = KOK / "sonuclar" / ad
    cikti.mkdir(parents=True, exist_ok=True)
    print(json.dumps(sonuc, indent=1, ensure_ascii=False))
    if capraz is not None:
        sonuc["capraz_skorlar"] = capraz.tolist()
    sonuc["skorlar"] = [dict(dosya=f"{t}/{y.name}", skor=float(s)) for (y, t, _), s in zip(test, skor)]
    (cikti / "sonuc.json").write_text(json.dumps(sonuc, indent=1, ensure_ascii=False))
    np.savez_compressed(cikti / "haritalar.npz", harita=np.stack(harita).astype(np.float16))
    torch.save(dict(hafiza=hafiza, ayar=vars(a), esik=esik), cikti / "model.pt")


if __name__ == "__main__":
    main()

"""Önceden eğitilmiş WideResNet-50-2 ağırlığını bir kez indirir ve hazırlar.

PyTorch'un resmî dosyası eski biçimdedir ve güvenli modda (weights_only=True)
açılmaz. Bu betik dosyanın özetini doğrular, içinde yalnız sayı dizileri
olduğunu kontrol eder ve yeni biçimde kaydeder.
"""
import hashlib
import pickletools
import urllib.request

import torch

from patchcore import AGIRLIK

URL = "https://download.pytorch.org/models/wide_resnet50_2-95faca4d.pth"
SHA256 = "95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8"
IZINLI = {"collections OrderedDict", "torch._utils _rebuild_tensor_v2",
          "torch FloatStorage", "torch HalfStorage", "torch LongStorage"}


def cagrilanlar(yol):
    """Dosya açılırken çağrılacak her şeyin adı (dosyayı çalıştırmadan)."""
    adlar = set()
    with open(yol, "rb") as f:
        for _ in range(4):  # eski biçim: arka arkaya dört pickle
            metin = []
            for islem, deger, _konum in pickletools.genops(f):
                if islem.name == "GLOBAL":
                    adlar.add(deger)
                elif "UNICODE" in islem.name:
                    metin.append(deger)
                elif islem.name == "STACK_GLOBAL":
                    adlar.add(" ".join(metin[-2:]))
    return adlar


def main():
    if AGIRLIK.exists():
        print("zaten hazır:", AGIRLIK)
        return
    AGIRLIK.parent.mkdir(exist_ok=True)
    ham = AGIRLIK.with_suffix(".pth.indiriliyor")
    urllib.request.urlretrieve(URL, ham)
    ozet = hashlib.sha256(ham.read_bytes()).hexdigest()
    if ozet != SHA256:
        raise SystemExit(f"özet tutmadı: {ozet}")
    fazla = cagrilanlar(ham) - IZINLI
    if fazla:
        raise SystemExit(f"beklenmeyen içerik: {fazla}")
    d = torch.load(ham, map_location="cpu", weights_only=False)
    torch.save({k: (v.float() if v.is_floating_point() else v).detach().clone() for k, v in d.items()}, AGIRLIK)
    ham.unlink()
    print("hazır:", AGIRLIK)


if __name__ == "__main__":
    main()

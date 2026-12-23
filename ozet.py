"""sonuclar/ altındaki testleri tek tabloda gösterir."""
import json
import sys

from patchcore import KOK

for yol in sorted((KOK / "sonuclar").glob(f"{sys.argv[1] if len(sys.argv) > 1 else '*'}/sonuc.json")):
    r = json.loads(yol.read_text())
    turler = " ".join(f"{k}={100 * v:.1f}" for k, v in r["tur_auroc"].items())
    print(f"{yol.parent.name:42} AUROC {100 * r['goruntu_auroc']:.1f}  AU-PRO {100 * r['au_pro']:.1f}  "
          f"{r['ms_ortanca']:.0f} ms  yakalanan {r.get('yakalanan', '-')}  yanlış alarm {r.get('yanlis_alarm', '-')}  {turler}")

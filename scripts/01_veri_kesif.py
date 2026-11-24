"""Redivis'teki veri setinin içinde ne olduğunu listeler. HİÇBİR ŞEY İNDİRMEZ.

Kullanım (proje klasöründeyken):
    python scripts/01_veri_kesif.py                 # CheXphoto
    python scripts/01_veri_kesif.py --dataset chexpert

İlk çalıştırmada tarayıcıda Redivis giriş sayfası açılır; onaylı hesabınla giriş yap.
Çıktı ayrıca results/kesif_<dataset>.txt dosyasına yazılır.
"""
import argparse
import collections
import os
import sys

import redivis

p = argparse.ArgumentParser()
p.add_argument("--org", default="AIMI")
p.add_argument("--dataset", default="chexphoto")
p.add_argument("--derinlik", type=int, default=2, help="yolun kaç klasör seviyesine göre gruplanacağı")
args = p.parse_args()

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(os.path.join(KOK, "results"), exist_ok=True)
RAPOR_ADI = "kesif_" + args.dataset.split(":")[0] + ".txt"   # Windows dosya adında ":" olamaz
rapor = open(os.path.join(KOK, "results", RAPOR_ADI), "w", encoding="utf-8")


def yaz(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    rapor.write(s + "\n")


ds = redivis.organization(args.org).dataset(args.dataset)
tablolar = ds.list_tables()
yaz(f"== {args.org}/{args.dataset}: {len(tablolar)} tablo ==")

for t in tablolar:
    pr = t.properties or {}
    n_rows, n_files = pr.get("numRows"), pr.get("numFiles") or pr.get("fileCount")
    yaz(f"\n--- tablo: {t.name} | satır: {n_rows} | dosya: {n_files}")
    try:
        vars_ = [v.name for v in t.list_variables()]
        yaz("sütunlar:", vars_)
    except Exception as e:  # noqa: BLE001
        yaz("sütunlar okunamadı:", e)

    # Dosya içeren tablolarda yolları grupla (sadece metadata, indirme yok)
    try:
        files = t.list_files()
    except Exception as e:  # noqa: BLE001
        yaz("dosya listesi yok / okunamadı:", type(e).__name__, e)
        continue
    if not files:
        continue
    say = collections.Counter()
    boyut = collections.Counter()
    for f in files:
        parcalar = f.path.as_posix().split("/")
        anahtar = "/".join(parcalar[: args.derinlik])
        say[anahtar] += 1
        boyut[anahtar] += f.size or 0
    yaz(f"toplam {len(files)} dosya, {sum(boyut.values()) / 1e9:.1f} GB")
    for k, n in say.most_common():
        yaz(f"   {k:<40s} {n:>7d} dosya  {boyut[k] / 1e9:6.1f} GB")
    yaz("örnek yollar:")
    for f in files[:5]:
        yaz("   ", f.path.as_posix())

rapor.close()
print("\nRapor kaydedildi: results/" + RAPOR_ADI, file=sys.stderr)

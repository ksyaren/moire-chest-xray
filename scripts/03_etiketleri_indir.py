"""Etiket tablolarını (train.csv, valid.csv) CSV olarak indirir. Birkaç MB'dır.

Kullanım:
    python scripts/03_etiketleri_indir.py
    python scripts/03_etiketleri_indir.py --dataset chexpert --tablolar train.csv valid.csv --hedef data/chexpert
"""
import argparse
import os

import redivis

p = argparse.ArgumentParser()
p.add_argument("--org", default="AIMI")
p.add_argument("--dataset", default="chexphoto")
p.add_argument("--tablolar", nargs="+", default=["train.csv", "valid.csv"])
p.add_argument("--hedef", default="data/chexphoto")
args = p.parse_args()

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
hedef = os.path.join(KOK, args.hedef, "labels")
os.makedirs(hedef, exist_ok=True)
ds = redivis.organization(args.org).dataset(args.dataset)
# Adında nokta olan tablolar (train.csv) ds.table("train.csv") ile bulunamıyor;
# list_tables() tam referansı (qualifiedReference) getirdiği için oradan seçiyoruz.
tablolar = {t.name: t for t in ds.list_tables()}
for ad in args.tablolar:
    if ad not in tablolar:
        print(f"{ad} bulunamadı. Mevcut tablolar: {list(tablolar)}")
        continue
    df = tablolar[ad].to_pandas_dataframe()
    yol = os.path.join(hedef, ad if ad.endswith(".csv") else ad + ".csv")
    df.to_csv(yol, index=False)
    print(f"{ad}: {len(df)} satır -> {yol}")
    print("   ilk yollar:", df["Path"].head(3).tolist() if "Path" in df else df.columns.tolist())

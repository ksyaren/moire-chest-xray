"""CheXpert Plus'tan etiket ve meta veri dosyalarını indirir (görüntü indirmez, ~0,3 GB).

Kullanım:
    python scripts/05_chexpert_etiket.py

Çıktı (data/chexpert/meta/):
    meta.csv                  her görüntünün yolu, ön/yan, AP/PA, yaş, cinsiyet, split (rapor metinleri hariç)
    impression_fixed.json     CheXpert etiketleri (rapor "impression" bölümünden)
    report_fixed.json         CheXpert etiketleri (raporun tamamından)
"""
import os

import redivis

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEDEF = os.path.join(KOK, "data", "chexpert", "meta")
os.makedirs(HEDEF, exist_ok=True)

ds = redivis.organization("AIMI").dataset("chexpert_plus:5yyj")
tablolar = {t.name: t for t in ds.list_tables()}       # adında boşluk olan tablolar için

# 1) Meta veri tablosu: rapor metinlerini almıyoruz (çok büyük)
meta = tablolar["df_chexpert_plus_240401"]
sutunlar = ["path_to_image", "path_to_dcm", "frontal_lateral", "ap_pa", "deid_patient_id",
            "patient_report_date_order", "age", "sex", "split"]
print("Meta veri indiriliyor...")
df = meta.to_pandas_dataframe(variables=sutunlar)
df.to_csv(os.path.join(HEDEF, "meta.csv"), index=False)
print(f"  meta.csv: {len(df)} satır")
print(df.head(3).to_string())
print("  split dağılımı:", df["split"].value_counts().to_dict())
print("  ön/yan:", df["frontal_lateral"].value_counts().to_dict())

# 2) Etiket JSON dosyaları
etiket = tablolar["CheXpert Labels"]
for f in etiket.list_files():
    ad = f.path.name
    if ad not in ("impression_fixed.json", "report_fixed.json"):
        continue
    hedef = os.path.join(HEDEF, ad)
    if os.path.exists(hedef):
        print(f"  {ad} zaten var")
        continue
    print(f"  {ad} indiriliyor ({(f.size or 0) / 1e6:.0f} MB)...")
    with open(hedef, "wb") as fh:
        fh.write(f.read())
    with open(hedef, "r", encoding="utf-8") as fh:
        print("    ilk 400 karakter:", fh.read(400).replace("\n", " "))
print("Bitti:", HEDEF)

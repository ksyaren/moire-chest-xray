# Degerlendirme protokolu (sonuclar gorulmeden sabitlendi: 24 Kasim 2026)

Bu belge, deneyler calistirilmadan ONCE yazildi. Sonradan degisiklik yapilirsa tarihiyle birlikte
"Degisiklikler" bolumune eklenir ve raporda belirtilir.

## Veri bolmesi
- Kaynak dosya: `data/splits.csv` (uretici: `scripts/07_splits.py`, tohum 42). Denetim: `scripts/08_veri_ozeti.py` -> `results/veri_ozeti.md`.
- Hasta duzeyinde bolme. train / val / test arasinda ortak hasta yok (denetlendi).
- CheXphoto fotograflari (Nokia, iPhone, OnePlus) yalnizca TEST icindir; egitimde ve hiperparametre seciminde kullanilmaz.
- Model secimi, erken durdurma ve esik secimi yalnizca `val` kumesiyle yapilir. Test kumesine bakarak hicbir ayar degistirilmez.
- Dislananlar: orijinali bulunmayan 2 fotograf (patient19242/study1, patient26031/study1).

## Etiketler
- Bulgular: Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion.
- Egitim: belirsiz (-1) etiket Atelectasis ve Edema icin 1 (U-Ones), digerleri icin 0 (U-Zeros); bos -> 0.
- Test: ham etiket kullanilir; -1 (belirsiz) ve bos degerler ilgili bulgu icin degerlendirmeden MASKELENIR.
- Etiket kaynaklari farklidir ve raporda belirtilir:
  - Egitim/val: CheXpert Plus `impression_fixed.json`.
  - Test (Nokia, iPhone, foto orijinalleri): CheXphoto `train.csv` (CheXpert otomatik etiketleyicisi).
    CheXpert Plus ile uyum (kesin etiketler): %94.8-97.8 (`results/veri_ozeti.md`).
  - Test (OnePlus ve dijital valid): CheXphoto `valid.csv`, radyolog etiketleri, belirsiz yok.
- Dijital-foto karsilastirmalari AYNI goruntu ve AYNI etiketle yapildigi icin etiket gurultusu farki etkilemez.

## Olcutler ve istatistik
- Birincil olcut: bulgu basina AUROC ve 5 bulgunun ortalamasi (makro AUROC).
- Dijital ile foto arasindaki fark (Delta AUROC): eslesmis (paired) bootstrap, 2000 yeniden ornekleme,
  %95 guven araligi (yuzdelik yontemi).
- Bootstrap HASTA duzeyinde yapilir (ayni hastanin birden fazla goruntusu birlikte secilir).
  Ayni rontgen hem Nokia hem iPhone ile cekilmis olabilir (186 rontgen); telefonlar AYRI raporlanir,
  birlestirildiginde de hasta duzeyinde ornekleme kullanilir.
- Q3 kosullari arasi karsilastirma: ayni test kumesinde eslesmis bootstrap Delta AUROC.
- Coklu karsilastirma: sonuclar guven araliklariyla raporlanir; "anlamli" iddiasi yalnizca GA sifiri icermiyorsa.

## Kontroller (sanity checks)
- Rastgele karistirilmis etiketle egitim -> test AUROC ~0.5 beklenir.
- TorchXRayVision icin yalnizca CheXpert gormemis agirliklar: `densenet121-res224-nih`, `-pc`, `-mimic_nb`.
  `-chex` ve `-all` KULLANILMAZ.

## Moire skoru
- Skor, 200 elle etiketlenmis fotografla dogrulanir. Etiketleme skor hesaplanmadan ONCE ve skora bakmadan yapilir.
- Moire'li / moire'siz alt grup esigi yalnizca bu 200 fotografla belirlenir, sonra sabitlenir.
  Alt grup analizleri raporda bu 200 fotograf haric tutularak da tekrarlanir.

## Degisiklikler
- (henuz yok)

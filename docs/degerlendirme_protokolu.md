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
- Degerlendirme (val ve test): ham etiket kullanilir; 1 = pozitif, 0 ve bos = negatif (CheXpert'te bos = raporda
  bahsedilmemis), -1 (belirsiz) ilgili bulgu icin MASKELENIR.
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

## Simulator kalibrasyonu (sizinti onlemi)
- Simulator parametre araliklari (a, theta, PSF, fill, tilt, JPEG) varsayilan olarak fiziksel on bilgiden gelir
  (`src/moire_aug.py`), test fotograflarina bakilarak secilmez.
- Gercek fotograflarla karsilastirma/kalibrasyon gerekirse YALNIZCA ayri bir "kalibrasyon" alt kumesi kullanilir
  (elle etiketlenen ~200 fotograf). Bu fotograflar ve ayni hastalarin diger fotograflari Q2 alt grup analizinde
  ayrica raporlanir, Q3 test degerlendirmesinden CIKARILIR.
- Desen bankasi, ilk Q3 egitimi baslamadan once sabitlenir ve Q3 egitimleri bitene kadar degistirilmez.

## Veri artirma kosullari (Q3)
- C2/C3/C4 ayni carpimsal uygulama fonksiyonunu kullanir (`apply_moire`, dogrusal isik alaninda).
- C4: fiziksel desenler kendi siddetleriyle ve 1:1 piksel olceginde uygulanir (yeniden olcekleme yok).
- C2, C3: her ornekte siddet, C4 bankasindaki desen siddetlerinden rastgele secilir -> uc kosulda siddet dagilimi ayni.
- Banka desenlerinin ~%20'si neredeyse moire'sizdir (fiziksel olarak beklenen: a~1.3-1.6 ve yuksek bulaniklik);
  bunlar bankadan cikarilmaz, cunku gercek fotograflarin bir kismi da moire'sizdir.

## Egitim (Q3)
- Model: DenseNet-121 (ImageNet), 320x320 (INTER_AREA), yalnizca frontal, 5 bulgu, cok etiketli ikili capraz entropi.
  Adam lr 1e-4, batch 16 (CheXpert makalesiyle ayni), karisik hassasiyet (AMP).
- Artirma: C1 = donme +-10, olcek 0.9-1.1, kaydirma +-%5, parlaklik/kontrast +-%10. C2/C3/C4 = C1 + moire (p=0.5);
  moire geometrik artirmadan sonra (sensor cercevesinde), parlaklik/kontrasttan once uygulanir. Boylece C2-C4'un
  C1'den farki yalnizca moire'dir.
- Akil sagligi: karistirilmis etiketle C0 (3 epoch), test AUROC ~0.5 beklenir.
- Tum kosullarda ayni ayarlar. Ust sinir 100 epoch; erken durdurma: val makro AUROC, sabir 3.
  Ogrenme hizi: ReduceLROnPlateau (val makro AUROC, carpan 0.5, sabir 1). Kullanilan model: en iyi val epoch'u.
- Model secimi ve erken durdurma yalnizca `val` (dijital) ile; test kumesine egitim bittikten sonra bir kez bakilir.
- Tohumlar: her kosul 5 tohum (0-4), tohum sirali kuyruk (once her kosula tohum 0, sonra tohum 1, ...).
- Raporlama: tohumlar arasi ortalama +- std; ayrica tohum basina eslesmis bootstrap GA.

## Gorsel ciktilar
- Her kosul icin artirma ornekleri (ayni 6 egitim rontgeni).
- Nitel ornekler ve Grad-CAM: ORNEK SECIM KURALI onceden sabit: hizalanmis fotograflar arasindan, ilgili bulgunun
  pozitif oldugu, moire skoru en yuksek 3 + rastgele 3 (tohum 42). Grad-CAM: DenseNet son konvolusyon katmani,
  C0 ve C4, dijital ve hizalanmis foto. Nicel olcu: dijital ve hizalanmis foto Grad-CAM haritalari arasindaki
  Pearson korelasyonu, tum test fotograflari ortalamasi. Grad-CAM yalnizca destekleyici kanit olarak raporlanir.
- Gercek goruntu iceren gorseller `figures/private/` altina yazilir (depoya girmez).

## Kalibrasyon kumesi ve moire olcumu (25 Kasim 2026, etiketlerden ONCE)
- Kume: `scripts/20_kalibrasyon_kumesi.py` -> 200 foto, 200 hasta (Nokia 161, iPhone 39), tohum 42, hasta basina tek foto.
  Bu 200 hastanin tum test fotograflari (479) Q3 test analizinden cikarilir (`15_q3_sonuclari.py --haric`).
- Elle etiket: `21_moire_etiketle.py`; 0 yok / 1 hafif / 2 belirgin / -1 emin degil; telefon adi gizli, sira karisik (tohum 7),
  otomatik skor gosterilmez. Kalibrasyon kumesinde otomatik olcum ETIKETLEME BITTIKTEN SONRA calistirilir.
- Hizalama: SIFT + RANSAC; kabul: inlier >= 40 ve NCC >= 0.75 (engelli/parlamali fotograflar olcum disi, sayisi raporlanir).
- Moire olcumu (`src/moire_olcum.py`): 320x320, merkez 192x192, fotografin orijinale gore spektral fazlaligi (3x3 yumusatma,
  15 kutu medyan taban, esik 2.0, |f| >= 0.04). Parametreler yalnizca kalibrasyon DISI verilerle ve yapay desenlerle sabitlendi
  (siddet AUROC 0.973, gercek-olculen siddet r = 0.991).
- Banka karari: etiketi >= 1 olan gercek fotograflarin medyan siddeti VE medyan tepe frekansi, ayni yontemle olculen banka
  orneklerinin (siddet > 0.002) %10-%90 araligindaysa banka oldugu gibi sabitlenir; degilse a/PSF araliklari kaydirilip banka
  bir kez yeniden uretilir ve ikinci karsilastirma da raporlanir (`23_banka_kalibrasyon.py`).
- Moire'li/moire'siz alt grup esigi: kalibrasyon kumesinde Youden J ile belirlenir, sonra sabitlenir.

## Degisiklikler
- 24 Kasim 2026: "Simulator kalibrasyonu" bolumu eklendi (hicbir deney sonucu gorulmeden).
- 24 Kasim 2026: "Veri artirma kosullari" bolumu eklendi (desen bankasi uretildi, hicbir egitim/test sonucu gorulmeden).
- 24 Kasim 2026: "Egitim (Q3)" ve "Gorsel ciktilar" bolumleri eklendi (hicbir egitim yapilmadan).
- 24 Kasim 2026: Degerlendirme etiket kurali duzeltildi: bos etiketler maskelenmek yerine negatif sayilir (standart
  CheXpert uygulamasi; maskeleme negatiflerin cogunu disarida birakip AUROC'u yanli kilardi). Hicbir sonuc gorulmeden.
- 24 Kasim 2026: Egitim ayrintilari (batch 16, artirma tanimi, akil sagligi kosusu) eklendi; kod sahte veriyle test edildi, gercek veriyle egitim yapilmadi.
- 25 Kasim 2026: Tohum sayisi 3 yerine 5 (0-4) olarak belirlendi. Gerekce: A100 ile kosu basina ~20 dk, 25 kosu zamana sigiyor. Karar hicbir test sonucuna bakilmadan, yalnizca sureye gore verildi.
- 25 Kasim 2026: "Kalibrasyon kumesi ve moire olcumu" bolumu eklendi (etiketleme baslamadan; yalnizca kalibrasyon disi veriyle gelistirildi).
- 25 Kasim 2026 (SAPMA, kalibrasyon sonrasi, hicbir egitim/test sonucu gorulmeden): Onceden yazilan banka karar kurali
  uygulanamaz cikti: banka orneklerini "siddet > 0.002" ile suzmek, 320 px'te gercek moire'li medyanin (0.0014) altindaki
  her ornegi disarida biraktigindan kural tanim geregi saglanamiyordu (kural hatasi, sonuca gore degistirilmedi; acikca raporlanir).
  Bulgu: insanin 1536 px'te gordugu moire'nin buyuk kismi 320 px'e kucultmede (INTER_AREA) suzuluyor (45 foto: AUROC 640 px 0.91,
  320 px 0.72). Bu yuzden karsilastirma 320 px model girdisinde, medyan ve %90 yuzdelik uzerinden yapildi (alt uc iki olcumun
  gurultu tabanindan etkileniyor). Gercek moire'li (n=114): medyan 0.0014, %90 0.0100. Banka v1 (500 desen): 0.0039 / 0.0220
  (ust uc ~2.2 kat guclu). Duzeltme (tek seferlik, onceden kurala uygun olarak "PSF araligini kaydir"): yeni desen uretmek yerine
  mevcut desenlerden PSF sigma >= 0.45 olanlar secildi -> banka v2, 174 desen: 0.0021 / 0.0092; KS 0.285 -> 0.264.
  Tepe frekansi uyumlu (gercek medyan 0.401 [0.316, 0.611], v2 0.422 [0.280, 0.600]). C4 bu bankayla egitilir;
  C2/C3 siddet dagilimi da v2'den alinir. v2 MD5 4b5873d3a82d622bb553a546cdcb8cd4. Cikti: `scripts/24_banka_rapor.py` ->
  `results/q1_gercek_vs_banka.md`, `figures/q1_gercek_vs_banka.png`.
- 5 Aralik 2026 (SONUCLAR GORULDUKTEN SONRA eklenen duyarlilik analizi, acikca boyle raporlanir): 15_q3_sonuclari.py'deki
  kosul farki GA'lari yalnizca test ornekleme belirsizligini icerir. Egitim (tohum) degiskenligi ayni buyuklukte oldugundan
  `scripts/25_q3_tohum_duyarli.py` eklendi: hiyerarsik bootstrap (hasta + tohum) ve tohum duzeyinde Welch t-testi, tum 10
  kosul cifti (secici raporlama yok). Bu analiz daha tutucudur; "anlamli" iddiasi icin hiyerarsik GA esas alinir.
- 5 Aralik 2026 (Q2 analizi): `scripts/27_q2_analiz.py` protokoldeki Q2 analizlerini uygular (dijital / ham / hizali foto,
  moire alt gruplari, kalibrasyon haric ve dahil). Ek olarak tahmin kaymasi ile moire siddeti iliskisi ve Q3 modellerinin
  moire alt gruplarindaki acigi raporlandi (sonuclardan once tanimli olmayan ek analizler; boyle etiketlenir).
- 5 Aralik 2026 (KESIF, sonuclar goruldukten sonra): Grad-CAM incelemesinde Nokia fotograflarinin ~%50'sinin rontgeni ~90 derece
  donuk gosterdigi fark edildi. `scripts/28_q2_donukluk.py` bu alt grubu ayri raporlar. Donukluk moire'li ve moire'siz
  gruplarda esit (%49.5 / %49.3), dolayisiyla moire karsilastirmasini karistirmiyor. Kesif analizi olarak raporlanir.

## Ek deney: test aninda yon duzeltme (5 Aralik 2026; tanim sonuc gorulmeden yazildi)
- Gerekce: Q2 kesif analizi (28) Nokia kaybinin donuk fotograflarda yogunlastigini gosterdi. Bu deney, egitim yapmadan,
  test aninda fotografin 90 derecenin katlariyla dik konuma cevrilmesinin acigi ne kadar kapattigini olcer.
- Iki yontem: (1) ORACLE: k = round(-aci/90) mod 4, aci 22_hizalama_olcum.py homografisinden (dijitali kullanir; ust sinir).
  (2) OTOMATIK: oz-denetimli yon siniflandirici (ResNet-18, ImageNet), YALNIZCA CheXpert egitim bolumunun dijital
  goruntulerinden, 4 donusle (0/90/180/270) ve fotograf benzeri artirmalarla egitilir; etiket ve test verisi kullanilmaz.
  Secim icin val bolumu dijital goruntulerinde dogruluk raporlanir; test fotograflarinda oracle'a gore dogruluk ayrica raporlanir.
- Modeller: 25 Q3 modeli (C0-C4 x 5 tohum) ve 3 TorchXRayVision modeli; ham tahminler mevcut dosyalardan.
  Tutarlilik kontrolu: yeniden hesaplanan ham tahminler kayitli tahminlerle uyusmali.
- Analiz: hizalamasi kabul edilen fotograflar, kalibrasyon hastalari haric; acik (foto - ayni dijital) ham / oracle-dik /
  otomatik-dik; Q3 icin hiyerarsik bootstrap (hasta + tohum). Telefonlar ayri; Nokia donuk/duz alt gruplari ayrica.
- 6 Aralik 2026: Yon duzeltme deneyi calistirildi (29, yerel RTX 3050). Yon siniflandirici val dogrulugu %99.9; test fotograflarinda
  oracle ile uyum Nokia %100, iPhone %99.1, OnePlus %100. Analiz: `scripts/30_yon_analiz.py` -> `results/yon_ozet/`.
- 6 Aralik 2026 (SONUCLAR GORULDUKTEN SONRA, duyarlilik): olcum hatasi icin `scripts/31_moire_etiket_duyarlilik.py`:
  moire gruplari elle etiketlerle (kalibrasyon kumesi) ve olcum siniflamasinin zayiflatma katsayisi (PPV+NPV-1 = 0.48).

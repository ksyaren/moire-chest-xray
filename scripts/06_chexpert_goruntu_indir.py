"""CheXpert Plus'tan dijital röntgenleri PARALEL indirir, küçültüp PNG kaydeder.

İki mod:
  eslesik : İndirilmiş CheXphoto fotoğraflarının ORİJİNALLERİ (moiré payı ölçümü ve test için).
            Uzun kenar 1024 px. ~3.300 görüntü.
  egitim  : Model eğitimi için rastgele ÖN görünüm röntgenleri. Kısa kenar 320 px.
            CheXphoto'da fotoğrafı olan TÜM hastalar dışarıda bırakılır (sızıntı olmasın).

Kullanım:
    python scripts/06_chexpert_goruntu_indir.py --mod eslesik
    python scripts/06_chexpert_goruntu_indir.py --mod egitim --sayi 30000
    python scripts/06_chexpert_goruntu_indir.py --mod egitim --sayi 30000 --deneme 20   # önce deneme

Kopma olursa aynı komutu tekrar çalıştır; inmiş dosyaları atlar.
Çıktı: data/chexpert/<mod>/<train|valid>/patientX/studyY/viewZ_*.png  +  manifest_<mod>.csv
"""
import argparse
import csv
import glob
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
import redivis

p = argparse.ArgumentParser()
p.add_argument("--mod", choices=["eslesik", "egitim"], required=True)
p.add_argument("--sayi", type=int, default=30000, help="egitim modunda görüntü sayısı")
p.add_argument("--paralel", type=int, default=6)
p.add_argument("--deneme", type=int, default=0, help=">0 ise sadece ilk N dosya")
args = p.parse_args()

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOTO = os.path.join(KOK, "data", "chexphoto")
HEDEF = os.path.join(KOK, "data", "chexpert", args.mod)
os.makedirs(HEDEF, exist_ok=True)

ds = redivis.organization("AIMI").dataset("chexpert_plus:5yyj")
tablolar = {t.name: t for t in ds.list_tables()}


def anahtar(yol):
    """'.../patient00205/study1/view1_frontal.jpg' -> 'patient00205/study1/view1_frontal'"""
    parca = yol.replace("\\", "/").split("/")
    return "/".join(parca[-3:]).rsplit(".", 1)[0]


def dosya_listesi(tablo_adi):
    print(f"{tablo_adi} dosya listesi alınıyor (büyük tabloda birkaç dakika sürebilir)...")
    return {anahtar(f.path.as_posix()): f for f in tablolar[tablo_adi].list_files()}


isler = []   # (alt_klasor, anahtar, File)
if args.mod == "eslesik":
    for alt, tablo in (("train", "PNG_train"), ("valid", "PNG_valid")):
        fotolar = glob.glob(os.path.join(FOTO, "small", alt, "natural", "**", "*.jpg"), recursive=True)
        istenen = sorted({anahtar(f) for f in fotolar})
        if not istenen:
            continue
        liste = dosya_listesi(tablo)
        bulunan = [k for k in istenen if k in liste]
        print(f"  {alt}: {len(istenen)} fotoğraf, orijinali bulunan {len(bulunan)}")
        eksik = [k for k in istenen if k not in liste]
        if eksik:
            print("  orijinali bulunamayan örnekler:", eksik[:5])
        isler += [(alt, k, liste[k]) for k in bulunan]
    uzun_kenar, kisa_kenar = 1024, None
else:
    # CheXphoto'da (doğal fotoğrafı olan) bütün hastaları dışarıda bırak
    yasakli = set()
    for csv_ad in ("train.csv", "valid.csv"):
        yol = os.path.join(FOTO, "labels", csv_ad)
        with open(yol, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if "/natural/" in r["Path"]:
                    yasakli.add(r["Path"].split("/")[-3])
    print(f"Eğitimden çıkarılan CheXphoto hastası: {len(yasakli)}")
    liste = dosya_listesi("PNG_train")
    aday = sorted(k for k in liste if "frontal" in k and k.split("/")[0] not in yasakli)
    print(f"Uygun ön görünüm görüntüsü: {len(aday)}")
    secilen = sorted(random.Random(42).sample(aday, min(args.sayi, len(aday))))
    isler = [("train", k, liste[k]) for k in secilen]
    uzun_kenar, kisa_kenar = None, 320

if args.deneme:
    isler = isler[: args.deneme]
    print(f"DENEME MODU: {len(isler)} dosya")


def cikis_yolu(alt, k):
    return os.path.join(HEDEF, alt, k + ".png")


kalan = [(a, k, f) for a, k, f in isler if not os.path.exists(cikis_yolu(a, k))]
print(f"{len(isler) - len(kalan)} dosya zaten var, {len(kalan)} dosya inecek ({args.paralel} paralel).")


def isle(alt, k, f):
    for deneme in range(4):
        try:
            veri = f.read()
            break
        except Exception as e:  # noqa: BLE001
            son = e
            time.sleep(3 * (deneme + 1))
    else:
        raise RuntimeError(f"indirilemedi: {son}")
    img = cv2.imdecode(np.frombuffer(veri, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError("görüntü okunamadı")
    bit = str(img.dtype)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:                      # 16 bit gelirse 8 bite indir
        img = cv2.normalize(img.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    h, w = img.shape
    s = (uzun_kenar / max(h, w)) if uzun_kenar else (kisa_kenar / min(h, w))
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    dst = cikis_yolu(alt, k)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + f".part{os.getpid()}.png"
    cv2.imwrite(tmp, img)
    os.replace(tmp, dst)
    return [alt, k, h, w, img.shape[0], img.shape[1], bit]


man_yol = os.path.join(KOK, "data", "chexpert", f"manifest_{args.mod}.csv")
yeni = not os.path.exists(man_yol)
t0, yapilan, hata = time.time(), 0, 0
with open(man_yol, "a", newline="", encoding="utf-8") as man, \
        open(os.path.join(KOK, "data", "chexpert", f"hatalar_{args.mod}.txt"), "a", encoding="utf-8") as herr:
    mw = csv.writer(man)
    if yeni:
        mw.writerow(["split", "key", "orig_h", "orig_w", "saved_h", "saved_w", "orig_dtype"])
    with ThreadPoolExecutor(max_workers=args.paralel) as ex:
        gelecek = {ex.submit(isle, a, k, f): k for a, k, f in kalan}
        for fut in as_completed(gelecek):
            try:
                mw.writerow(fut.result()); man.flush(); yapilan += 1
            except Exception as e:  # noqa: BLE001
                hata += 1
                herr.write(f"{gelecek[fut]}\t{e}\n"); herr.flush()
                print("  HATA:", gelecek[fut], e)
            n = yapilan + hata
            if n % 100 == 0 or n in (1, 10):
                hiz = n / (time.time() - t0)
                print(f"[{n}/{len(kalan)}] {hiz:.2f} dosya/sn, kalan ~{(len(kalan) - n) / hiz / 60:.0f} dk, hata {hata}")

print(f"\nBitti: {yapilan} yeni, {hata} hata. Süre {(time.time() - t0) / 60:.1f} dk")
print("Kayıt yeri:", HEDEF)

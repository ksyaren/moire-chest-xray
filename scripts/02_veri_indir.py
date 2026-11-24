"""Redivis'ten dosyaları PARALEL indirir, küçültüp kaydeder; orijinali diske yazmaz.

Varsayılan: CheXphoto'daki doğal (natural/) fotoğraflar, uzun kenar 1536 piksel,
rastgele 500 tanesi ayrıca tam çözünürlükte. Aynı anda --paralel kadar dosya iner.

Örnekler (proje klasöründeyken):
    python scripts/02_veri_indir.py --tablo train --deneme 20      # deneme
    python scripts/02_veri_indir.py --tablo train                  # hepsi (6 paralel)
    python scripts/02_veri_indir.py --tablo valid --tam 234        # doğrulama, hepsi tam çözünürlük
    python scripts/02_veri_indir.py --tablo train --paralel 8      # daha hızlı (hata artarsa düşür)

Kopma olursa aynı komutu tekrar çalıştır; inmiş dosyaları atlar.

Çıktı:
    data/chexphoto/small/<tablo>/<orijinal yol>.jpg
    data/chexphoto/full/<tablo>/<orijinal yol>.jpg
    data/chexphoto/manifest_<tablo>.csv
"""
import argparse
import csv
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
import redivis

p = argparse.ArgumentParser()
p.add_argument("--org", default="AIMI")
p.add_argument("--dataset", default="chexphoto")
p.add_argument("--tablo", required=True)
p.add_argument("--onek", default="natural/", help="sadece bu önekle başlayan yollar ('' = hepsi)")
p.add_argument("--icermeli", default="", help="yolda geçmesi gereken metin, örn. 'nokia' (isteğe bağlı)")
p.add_argument("--boyut", type=int, default=1536, help="uzun kenar (piksel)")
p.add_argument("--kalite", type=int, default=92)
p.add_argument("--tam", type=int, default=500, help="tam çözünürlükte saklanacak rastgele dosya sayısı")
p.add_argument("--deneme", type=int, default=0, help=">0 ise sadece ilk N dosya")
p.add_argument("--paralel", type=int, default=6, help="aynı anda inen dosya sayısı")
p.add_argument("--hedef", default="data/chexphoto")
p.add_argument("--sayi", type=int, default=0, help=">0 ise rastgele (sabit tohumlu) N dosyalık alt küme")
p.add_argument("--sadece_frontal", action="store_true", help="sadece ön görünüm (view*_frontal) fotoğrafları")
args = p.parse_args()

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEDEF = os.path.join(KOK, args.hedef)

table = redivis.organization(args.org).dataset(args.dataset).table(args.tablo)
print("Dosya listesi alınıyor...")
files = [f for f in table.list_files()
         if f.path.as_posix().startswith(args.onek) and args.icermeli in f.path.as_posix()
         and not f.path.name.startswith("._")]   # macOS'un ürettiği gizli "._" dosyaları görüntü değil
if args.sadece_frontal:
    files = [f for f in files if "frontal" in f.path.name]
files.sort(key=lambda f: f.path.as_posix())
if args.sayi and args.sayi < len(files):
    files = sorted(random.Random(42).sample(files, args.sayi), key=lambda f: f.path.as_posix())
    print(f"ALT KÜME: rastgele {len(files)} dosya seçildi (tohum 42, her çalıştırmada aynı).")
print(f"Tablodaki uygun dosya: {len(files)} ({sum(f.size or 0 for f in files) / 1e9:.1f} GB orijinal boyut). "
      f"Orijinaller internetten geçer ama diske küçültülmüş kopya yazılır.")
if not files:
    raise SystemExit("Hiç dosya seçilmedi; --onek / --tablo değerlerini 01_veri_kesif.py çıktısıyla kontrol et.")

random.seed(0)
tam_idx = set(random.sample(range(len(files)), min(args.tam, len(files))))  # sıralı tam liste üzerinden: tekrar çalıştırmada aynı
isler = list(enumerate(files))
if args.deneme:
    isler = isler[: args.deneme]
    print(f"DENEME MODU: sadece ilk {len(isler)} dosya.")

def small_yolu(f):
    return os.path.join(HEDEF, "small", args.tablo, f.path.as_posix())

kalan = [(i, f) for i, f in isler if not os.path.exists(small_yolu(f))]
print(f"{len(isler) - len(kalan)} dosya zaten var, {len(kalan)} dosya inecek ({args.paralel} paralel).")


def isle(i, f):
    """Bir dosyayı indirip kaydeder. Manifest satırını döndürür; hata olursa istisna fırlatır."""
    rel = f.path.as_posix()
    dst = small_yolu(f)
    son_hata = None
    for deneme in range(4):
        try:
            veri = f.read()                       # bellekte; diske orijinal yazılmaz
            break
        except Exception as e:  # noqa: BLE001
            son_hata = e
            time.sleep(3 * (deneme + 1))
    else:
        raise RuntimeError(f"indirilemedi: {son_hata}")
    img = cv2.imdecode(np.frombuffer(veri, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("görüntü okunamadı")
    h, w = img.shape[:2]
    full = i in tam_idx
    if full:
        fd = os.path.join(HEDEF, "full", args.tablo, rel)
        os.makedirs(os.path.dirname(fd), exist_ok=True)
        with open(fd, "wb") as fh:                # tam çözünürlük: orijinal baytlar aynen
            fh.write(veri)
    s = args.boyut / max(h, w)
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + f".part{os.getpid()}.jpg"
    cv2.imwrite(tmp, small, [cv2.IMWRITE_JPEG_QUALITY, args.kalite])
    os.replace(tmp, dst)                          # yarım dosya kalmasın
    return [rel, h, w, small.shape[0], small.shape[1], int(full)]


os.makedirs(HEDEF, exist_ok=True)
man_yol = os.path.join(HEDEF, f"manifest_{args.tablo}.csv")
yeni_manifest = not os.path.exists(man_yol)
t0, yapilan, hata = time.time(), 0, 0
with open(man_yol, "a", newline="", encoding="utf-8") as man, \
        open(os.path.join(HEDEF, f"hatalar_{args.tablo}.txt"), "a", encoding="utf-8") as herr:
    mw = csv.writer(man)
    if yeni_manifest:
        mw.writerow(["path", "orig_h", "orig_w", "saved_h", "saved_w", "full_copy"])
    with ThreadPoolExecutor(max_workers=args.paralel) as ex:
        gelecek = {ex.submit(isle, i, f): f for i, f in kalan}
        try:
            for fut in as_completed(gelecek):
                f = gelecek[fut]
                try:
                    mw.writerow(fut.result())    # manifest sadece ana iş parçacığından yazılır
                    man.flush()
                    yapilan += 1
                except Exception as e:  # noqa: BLE001
                    hata += 1
                    herr.write(f"{f.path.as_posix()}\t{e}\n"); herr.flush()
                    print("  HATA:", f.path.as_posix(), e)
                n = yapilan + hata
                if n % 100 == 0 or n in (1, 10):
                    gecen = time.time() - t0
                    hiz = n / gecen
                    print(f"[{n}/{len(kalan)}] {hiz:.2f} dosya/sn, geçen {gecen / 60:.0f} dk, "
                          f"kalan ~{(len(kalan) - n) / hiz / 60:.0f} dk, hata {hata}")
        except KeyboardInterrupt:
            print("\nDurduruluyor... (bekleyen işler iptal ediliyor; tekrar çalıştırınca devam eder)")
            for g in gelecek:
                g.cancel()
            raise

print(f"\nBitti: {yapilan} yeni, {hata} hata. Süre {(time.time() - t0) / 60:.1f} dk")
if hata:
    print("Hatalı dosyalar için aynı komutu tekrar çalıştır (inmiş olanları atlar).")
print("Kayıt yeri:", HEDEF)

"""
14_colab_paketi.py - Colab egitimi icin tek parca, hizli okunan veri paketi.

Calistirma (proje klasorunde):  python scripts\\14_colab_paketi.py
Deneme (kucuk):                 python scripts\\14_colab_paketi.py --sayi 200 --cikti data\\colab_deneme

Cikti: data/colab/
  trainval_x.npy  uint8 (N,320,320)   egitim + dogrulama goruntuleri
  trainval.csv    satir sirasi = dizi indeksi; key, patient, split, 5 egitim etiketi, 5 ham etiket
  test_x.npy      uint8 (M,320,320)   test: Nokia/iPhone/OnePlus fotograflari + dijital orijinaller
  test.csv        satir sirasi = dizi indeksi; key, patient, source, orig_key, 5 ham etiket
  bank_physical.npy float16 (500,400,400)   C4 desen bankasi
  bank_physical_params.csv
  kod/            train.py, moire_aug.py, moire_simulator.py + 15/17/18 analiz betikleri (Colab bunlari calistirir)
  manifest.json   dosya MD5'leri, splits.csv MD5'i, sayilar, olusturma zamani

On isleme (TUM kumeler icin ayni): 8 bit gri, cv2.INTER_AREA ile 320x320 (CheXpert standardi; en-boy orani
korunmaz). Fotograflar ham halleriyle (cerceve, arka plan dahil) kullanilir: Q3 gercek kullanim kosulunu olcer.
Dislanan (excluded=1) satirlar pakete girmez.
"""
import argparse, csv, hashlib, json, os, shutil, sys, time
import numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
S = 320

def md5(p, blk=1 << 22):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(blk), b""): h.update(b)
    return h.hexdigest()

def load(rel):
    im = cv2.imread(os.path.join(ROOT, rel), cv2.IMREAD_GRAYSCALE)
    if im is None: raise RuntimeError("okunamadi: " + rel)
    return cv2.resize(im, (S, S), interpolation=cv2.INTER_AREA)

def pack(rows, x_path, paralel):
    X = np.lib.format.open_memmap(x_path, mode="w+", dtype=np.uint8, shape=(len(rows), S, S))
    t = time.time()
    with ThreadPoolExecutor(paralel) as ex:
        for i, im in enumerate(ex.map(lambda r: load(r["path"]), rows)):
            X[i] = im
            if (i + 1) % 2000 == 0 or i + 1 == len(rows):
                print(f"    {i+1}/{len(rows)}  {time.time()-t:.0f} s", flush=True)
    X.flush(); del X

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cikti", default=os.path.join("data", "colab"))
    ap.add_argument("--sayi", type=int, default=0, help="deneme icin her kumeden en fazla bu kadar satir")
    ap.add_argument("--paralel", type=int, default=8)
    a = ap.parse_args()
    out = os.path.join(ROOT, a.cikti); os.makedirs(out, exist_ok=True)
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "data", "splits.csv"), encoding="utf-8")) if r["excluded"] == "0"]
    tv = [r for r in rows if r["split"] in ("train", "val")]
    te = [r for r in rows if r["split"] == "test"]
    if a.sayi:
        tv = [r for r in tv if r["split"] == "train"][:a.sayi] + [r for r in tv if r["split"] == "val"][:a.sayi]
        by = {}
        for r in te: by.setdefault(r["source"], []).append(r)
        te = [r for v in by.values() for r in v[:a.sayi]]

    # sizinti kontrolu (paketin kendisinde)
    P = {s: {r["patient"] for r in tv + te if r["split"] == s} for s in ("train", "val", "test")}
    assert not (P["train"] & P["val"]) and not (P["train"] & P["test"]) and not (P["val"] & P["test"]), "SIZINTI"

    print(f"Egitim+dogrulama: {len(tv)}  test: {len(te)}")
    pack(tv, os.path.join(out, "trainval_x.npy"), a.paralel)
    with open(os.path.join(out, "trainval.csv"), "w", newline="", encoding="utf-8") as f:
        cols = ["key", "patient", "split", *F, *[x + "_raw" for x in F]]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(tv)
    pack(te, os.path.join(out, "test_x.npy"), a.paralel)
    with open(os.path.join(out, "test.csv"), "w", newline="", encoding="utf-8") as f:
        cols = ["key", "patient", "source", "orig_path", *[x + "_raw" for x in F]]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(te)

    # desen bankasi -> tek dosya
    bdir = os.path.join(ROOT, "bank", "physical")
    files = sorted(f for f in os.listdir(bdir) if f.endswith(".npy"))
    B = np.stack([np.load(os.path.join(bdir, f)) for f in files]).astype(np.float16)
    np.save(os.path.join(out, "bank_physical.npy"), B)
    shutil.copy(os.path.join(ROOT, "results", "q3_banka_parametreleri.csv"), os.path.join(out, "bank_physical_params.csv"))

    kod = os.path.join(out, "kod"); os.makedirs(kod, exist_ok=True)
    for f in ("train.py", "moire_aug.py", "moire_simulator.py"):
        shutil.copy(os.path.join(ROOT, "src", f), os.path.join(kod, f))
    for f in ("15_q3_sonuclari.py", "17_gradcam_nitel.py", "18_cikti_kontrol.py"):
        shutil.copy(os.path.join(ROOT, "scripts", f), os.path.join(kod, f))

    man = dict(olusturma=time.strftime("%Y-%m-%d %H:%M:%S"), boyut=S, onisleme="gri, INTER_AREA 320x320",
               splits_md5=md5(os.path.join(ROOT, "data", "splits.csv")), deneme=bool(a.sayi),
               sayilar=dict(train=sum(r["split"] == "train" for r in tv), val=sum(r["split"] == "val" for r in tv),
                            **{"test_" + s: sum(r["source"] == s for r in te) for s in sorted({r["source"] for r in te})}),
               banka_desen=int(B.shape[0]),
               md5={f: md5(os.path.join(out, f)) for f in ("trainval_x.npy", "trainval.csv", "test_x.npy", "test.csv", "bank_physical.npy")})
    json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=2, ensure_ascii=False)
    gb = sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out) if os.path.isfile(os.path.join(out, f))) / 1e9
    print(json.dumps(man["sayilar"], ensure_ascii=False)); print(f"Paket: {out}  ({gb:.2f} GB)")

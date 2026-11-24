"""
07_splits.py - Egitim / dogrulama / test bolmesini tek dosyada (data/splits.csv) tanimlar.

Calistirma (proje klasorunde):
    python scripts\\07_splits.py

Kurallar (PROJE_BAGLAMI.md):
- Egitim: data/chexpert/egitim (30.000 frontal). Hasta bazinda %10 dogrulama (tohum 42).
- Test: CheXphoto Nokia / iPhone / OnePlus FRONTAL fotograflari + eslesik CheXpert orijinalleri.
- CheXphoto fotograflari egitimde KULLANILMAZ.
- Etiket politikasi (EGITIM icin): -1 -> Atelectasis ve Edema icin 1 (U-Ones), digerleri 0 (U-Zeros); bos -> 0.
- <bulgu>_raw sutunlari ham etiketi tutar (1/0/-1/bos). TEST degerlendirmesinde -1 ve bos olanlar o bulgu icin maskelenir.
- Dislananlar: bozuk dosya, orijinali olmayan fotograflar (excluded=1, sebep yazili).
Dosya tasimaz; yalnizca data/splits.csv yazar.
"""
import csv, json, os, random, sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = lambda *p: os.path.join(ROOT, "data", *p)
SEED, VAL_FRAC = 42, 0.10
FINDINGS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
U_ONES = {"Atelectasis", "Edema"}
BROKEN = {"natural/iphone/patient01595/study8/view1_frontal.jpg"}

def policy(name, v):
    if v is None or v == "":
        return 0
    v = float(v)
    if v == -1:
        return 1 if name in U_ONES else 0
    return int(v)

def raw(v):
    """Ham etiket: 1, 0, -1 (belirsiz) veya bos. Testte -1 ve bos degerlendirmede maskelenir."""
    if v is None or v == "":
        return ""
    return int(float(v))

def read_csv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

# ---- 1) Egitim etiketleri (impression_fixed.json) ----
train_lab = {}
with open(D("chexpert", "meta", "impression_fixed.json"), encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        k = r["path_to_image"]
        if k.startswith("train/"):
            train_lab[k[len("train/"):].rsplit(".", 1)[0]] = r

rows = []
egitim = read_csv(D("chexpert", "manifest_egitim.csv"))
patients = sorted({r["key"].split("/")[0] for r in egitim})
random.Random(SEED).shuffle(patients)
val_p = set(patients[: round(len(patients) * VAL_FRAC)])
missing_lab = 0
for r in egitim:
    k = r["key"]; pid = k.split("/")[0]
    lab = train_lab.get(k)
    if lab is None:
        missing_lab += 1
    rows.append({
        "path": f"data/chexpert/egitim/{r['split']}/{k}.png",
        "orig_path": "", "key": k, "patient": pid,
        "split": "val" if pid in val_p else "train",
        "source": "chexpert_egitim",
        **{f: policy(f, lab.get(f) if lab else None) for f in FINDINGS},
        **{f + "_raw": raw(lab.get(f) if lab else None) for f in FINDINGS},
        "excluded": 0, "reason": "" if lab else "etiket_yok",
    })

# ---- 2) Test: CheXphoto fotograflari + orijinaller ----
eslesik = {(r["split"], r["key"]) for r in read_csv(D("chexpert", "manifest_eslesik.csv"))}
digital_added = set()
for tablo in ("train", "valid"):
    labels = {}
    for r in read_csv(D("chexphoto", "labels", f"{tablo}.csv")):
        p = r["Path"].split(f"CheXphoto-v1.0/{tablo}/", 1)[-1]
        if p.startswith("natural/"):
            labels[p] = r
    for m in read_csv(D("chexphoto", f"manifest_{tablo}.csv")):
        p = m["path"]
        if "frontal" not in p or os.path.basename(p).startswith("._"):
            continue
        phone = p.split("/")[1]
        k = p.split("/", 2)[2].rsplit(".", 1)[0]          # patientX/studyY/viewZ_frontal
        pid = k.split("/")[0]
        lab = labels.get(p)
        orig_ok = (tablo, k) in eslesik
        reason = "bozuk_dosya" if p in BROKEN else ("orijinal_yok" if not orig_ok else ("etiket_yok" if lab is None else ""))
        orig = f"data/chexpert/eslesik/{tablo}/{k}.png" if orig_ok else ""
        labs = {f: policy(f, lab.get(f.replace(" ", "_")) if lab else None) for f in FINDINGS}
        labs.update({f + "_raw": raw(lab.get(f.replace(" ", "_")) if lab else None) for f in FINDINGS})
        rows.append({
            "path": f"data/chexphoto/small/{tablo}/{p}", "orig_path": orig, "key": k,
            "patient": pid, "split": "test", "source": phone, **labs,
            "excluded": int(bool(reason)), "reason": reason,
        })
        # dijital orijinal satiri (her orijinal bir kez)
        if orig_ok and (tablo, k) not in digital_added:
            digital_added.add((tablo, k))
            rows.append({
                "path": orig, "orig_path": "", "key": k, "patient": pid, "split": "test",
                "source": "digital_valid" if tablo == "valid" else "digital_train",
                **labs, "excluded": int(lab is None), "reason": "" if lab else "etiket_yok",
            })

# ---- 3) Kontroller ----
tr = {r["patient"] for r in rows if r["split"] in ("train", "val")}
te = {r["patient"] for r in rows if r["split"] == "test"}
tv = {r["patient"] for r in rows if r["split"] == "train"} & {r["patient"] for r in rows if r["split"] == "val"}
assert not (tr & te), f"SIZINTI: {len(tr & te)} hasta hem egitimde hem testte!"
assert not tv, "SIZINTI: train ve val ortak hasta!"

out = D("splits.csv")
cols = ["path", "orig_path", "key", "patient", "split", "source", *FINDINGS,
        *[f + "_raw" for f in FINDINGS], "excluded", "reason"]
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)

print(f"Yazildi: {out}  ({len(rows)} satir)")
print("Kume/kaynak:", dict(Counter((r['split'], r['source']) for r in rows if not r['excluded'])))
print("Dislanan:", dict(Counter(r['reason'] for r in rows if r['excluded'])))
print(f"Hasta: train {len({r['patient'] for r in rows if r['split']=='train'})}, val {len({r['patient'] for r in rows if r['split']=='val'})}, test {len(te)}; egitim-test kesisimi 0, train-val kesisimi 0")
for s in ("train", "val", "test"):
    sub = [r for r in rows if r["split"] == s and not r["excluded"]]
    print(f"Pozitif orani [{s}]:", {f: round(sum(r[f] for r in sub) / len(sub), 3) for f in FINDINGS})

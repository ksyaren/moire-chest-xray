"""
08_veri_ozeti.py - splits.csv icin denetim ve bildiri "Table 1" ozeti.

Calistirma:  python scripts\\08_veri_ozeti.py
Cikti:       results/veri_ozeti.md  (tablolar + denetim sonuclari)
             results/veri_ozeti_tablo1.csv

Denetimler:
 1. Hasta duzeyinde sizinti (train/val/test kesisimi = 0)
 2. Ayni goruntunun birden fazla kumede olmamasi
 3. Egitim goruntulerinin hepsinin frontal olmasi
 4. Test etiketleri (CheXphoto) ile CheXpert Plus etiketlerinin uyumu
 5. Kumeler arasi demografi / AP-PA / etiket dagilimi
 6. Tekrarlanabilirlik: tohum, splits.csv MD5
"""
import csv, hashlib, json, os, statistics as st
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *p: os.path.join(ROOT, *p)
F = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]

rows = list(csv.DictReader(open(P("data", "splits.csv"), encoding="utf-8")))
rows = [r for r in rows if r["excluded"] == "0"]

# meta (yas, cinsiyet, AP/PA, frontal/lateral) -> anahtar patientX/studyY/viewZ_*
meta = {}
for m in csv.DictReader(open(P("data", "chexpert", "meta", "meta.csv"), encoding="utf-8")):
    k = m["path_to_image"].split("/", 1)[1].rsplit(".", 1)[0]
    meta[(m["path_to_image"].split("/")[0], k)] = m
def meta_of(r):
    sp = "valid" if r["source"] in ("oneplus", "digital_valid") else "train"
    return meta.get((sp, r["key"]))

# CheXpert Plus etiketleri (uyum denetimi icin)
plus = {}
for line in open(P("data", "chexpert", "meta", "impression_fixed.json"), encoding="utf-8"):
    j = json.loads(line); sp, k = j["path_to_image"].split("/", 1)
    plus[(sp, k.rsplit(".", 1)[0])] = j

groups = [
    ("Egitim (train)", lambda r: r["split"] == "train"),
    ("Dogrulama (val)", lambda r: r["split"] == "val"),
    ("Test - Nokia foto", lambda r: r["source"] == "nokia"),
    ("Test - iPhone foto", lambda r: r["source"] == "iphone"),
    ("Test - OnePlus foto", lambda r: r["source"] == "oneplus"),
    ("Test - dijital (valid)", lambda r: r["source"] == "digital_valid"),
    ("Test - dijital (foto orijinalleri)", lambda r: r["source"] == "digital_train"),
]
out, audit = [], []

# ---- Denetimler ----
pat = defaultdict(set)
for r in rows: pat[r["split"]].add(r["patient"])
leak = {f"{a}-{b}": len(pat[a] & pat[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}
audit.append(("Hasta duzeyinde kesisim", leak, all(v == 0 for v in leak.values())))

img_split = defaultdict(set)
for r in rows: img_split[r["key"]].add(r["split"])
multi = sum(1 for v in img_split.values() if len(v) > 1)
audit.append(("Birden fazla kumede gorunen goruntu", multi, multi == 0))

tr_meta = [meta_of(r) for r in rows if r["split"] in ("train", "val")]
nonfront = sum(1 for m in tr_meta if m is None or m["frontal_lateral"] != "Frontal")
audit.append(("Egitim/val'de frontal olmayan veya meta'sizi", nonfront, nonfront == 0))

# Test etiket uyumu (CheXphoto etiketi vs CheXpert Plus impression), tek tek bulgu
agree = {}
for f in F:
    a = n = 0
    for r in rows:
        if r["source"] not in ("digital_train", "digital_valid"): continue
        sp = "valid" if r["source"] == "digital_valid" else "train"
        j = plus.get((sp, r["key"]))
        x, y = r[f + "_raw"], (j or {}).get(f)
        if x in ("1", "0") and y in (0.0, 1.0):
            n += 1; a += int(int(x) == int(y))
    agree[f] = f"{a/n:.3f} (n={n})" if n else "-"
audit.append(("Test etiketi (CheXphoto) ile CheXpert Plus uyumu (kesin etiketler)", agree, None))

# Ayni rontgenin birden fazla telefonla cekilmesi
ph = Counter(r["key"] for r in rows if r["source"] in ("nokia", "iphone"))
audit.append(("Hem Nokia hem iPhone ile cekilmis rontgen", sum(1 for v in ph.values() if v > 1), None))

md5 = hashlib.md5(open(P("data", "splits.csv"), "rb").read()).hexdigest()

# ---- Tablo 1 ----
def fmt_rate(sub, f):
    vals = [r[f + "_raw"] for r in sub]
    pos = sum(v == "1" for v in vals); unc = sum(v == "-1" for v in vals)
    return f"{100*pos/len(sub):.1f} / {100*unc/len(sub):.1f}"

hdr = ["Kume", "Goruntu", "Hasta", "Yas ort±ss", "Kadin %", "AP %"] + [f"{f} +/? %" for f in F]
table = []
for name, cond in groups:
    sub = [r for r in rows if cond(r)]
    ms = [meta_of(r) for r in sub]; ms = [m for m in ms if m]
    ages = [float(m["age"]) for m in ms if m["age"] not in ("", None)]
    fem = sum(m["sex"] == "Female" for m in ms); ap = sum(m["ap_pa"] == "AP" for m in ms)
    table.append([name, len(sub), len({r["patient"] for r in sub}),
                  f"{st.mean(ages):.1f}±{st.stdev(ages):.1f}" if len(ages) > 1 else "-",
                  f"{100*fem/len(ms):.1f}" if ms else "-", f"{100*ap/len(ms):.1f}" if ms else "-"]
                 + [fmt_rate(sub, f) for f in F])

with open(P("results", "veri_ozeti_tablo1.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(hdr); w.writerows(table)

L = ["# Veri ozeti ve denetim", "", f"splits.csv MD5: `{md5}` · bolme tohumu 42 · dogrulama orani %10 (hasta bazinda)", "",
     "## Tablo 1", "", "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
L += ["| " + " | ".join(map(str, t)) + " |" for t in table]
L += ["", "`+/? %` = pozitif / belirsiz (-1) orani, ham etiketlerden. Yas, cinsiyet, AP/PA CheXpert Plus meta verisinden.", "",
      "## Denetimler", ""]
for name, val, ok in audit:
    mark = "" if ok is None else (" — GECTI" if ok else " — **KALDI**")
    L.append(f"- **{name}:** {val}{mark}")
open(P("results", "veri_ozeti.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))

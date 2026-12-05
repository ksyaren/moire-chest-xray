"""
24_banka_rapor.py - Kalibrasyon sonucu: gercek fotograflar vs banka v1 (tum desenler) vs banka v2 (PSF >= 0.45),
ayni olcum yontemiyle, 320 px model girdisi olceginde. Bildiri tablosu ve figurunu uretir.
On kosul: 22_hizalama_olcum.py (kalibrasyon), 21 etiketleri. Calistirma: python scripts\\24_banka_rapor.py
Cikti: results/q1_gercek_vs_banka.md, results/q3_banka_olcum_320.csv (desen basina olcum), figures/q1_gercek_vs_banka.png
"""
import csv, os, sys
import numpy as np, cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src"))
from moire_olcum import olc
from moire_aug import apply_moire
R = lambda p: os.path.join(ROOT, p); PSF_MIN = 0.45

P = list(csv.DictReader(open(R("results/q3_banka_parametreleri.csv"))))
K = list(csv.DictReader(open(R("results/kalibrasyon_kumesi.csv"), encoding="utf-8")))
cache = R("results/q3_banka_olcum_320.csv")
if not os.path.exists(cache):
    r0 = np.random.default_rng(1); M = np.ones((320, 320), bool)
    Os = [cv2.resize(cv2.imread(R(K[i]["orig_path"]), 0), (320, 320), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
          for i in r0.choice(len(K), 40, replace=False)]
    rows = []
    for r in P:
        j = int(r["i"]); rng = np.random.default_rng(1000 + j); b = np.load(R(f"bank/physical/desen_{j:04d}.npy")).astype(np.float32)
        O = Os[rng.integers(len(Os))]; D = np.clip(O, 0, 1) ** rng.uniform(0.6, 1.6); D = cv2.GaussianBlur(D, (0, 0), rng.uniform(0.3, 1.0))
        D = np.clip(D + rng.normal(0, 0.01, D.shape), 0, 1); Pm = apply_moire(D, b, None, rng)
        ok, bb = cv2.imencode(".jpg", (Pm * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 85]); Pm = cv2.imdecode(bb, 0).astype(np.float32) / 255
        q = olc(Pm, O, M); rows.append(dict(i=j, a=r["a"], psf_sigma=r["psf_sigma"], siddet=q["siddet"], f_tepe=q["f_tepe"]))
    with open(cache, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
B = list(csv.DictReader(open(cache)))
s1 = np.array([float(b["siddet"]) for b in B]); f1 = np.array([float(b["f_tepe"]) for b in B])
v2 = np.array([float(b["psf_sigma"]) >= PSF_MIN for b in B])
lab = {(r["source"], r["key"]): int(r["label"]) for r in csv.DictReader(open(R("results/moire_labels_kalibrasyon.csv"), encoding="utf-8"))}
ms = [r for r in csv.DictReader(open(R("results/olcum_kalibrasyon.csv"))) if r["hizalama_ok"] == "1" and lab[(r["source"], r["key"])] >= 0]
real = {lv: [r for r in ms if lab[(r["source"], r["key"])] == lv] for lv in (0, 1, 2)}
pos = real[1] + real[2]; sp = np.array([float(r["siddet"]) for r in pos]); fp = np.array([float(r["f_tepe"]) for r in pos])
floor = 0.0007; fpm = fp[sp > floor]
def ks(x, y):
    g = np.sort(np.r_[x, y]); return float(np.max(np.abs(np.searchsorted(np.sort(x), g, "right") / len(x) - np.searchsorted(np.sort(y), g, "right") / len(y))))
q = lambda v: f"{np.median(v):.4f} [{np.percentile(v, 10):.4f}, {np.percentile(v, 90):.4f}]"
qf = lambda v: f"{np.median(v):.3f} [{np.percentile(v, 10):.3f}, {np.percentile(v, 90):.3f}]"
L = ["# Kalibrasyon: gercek fotograflar ve desen bankasi (320 px model girdisi, ayni olcum)", "",
     f"Gercek: {len(ms)} foto (hizalama basarili, 'emin degilim' haric); etiket 0/1/2 = {len(real[0])}/{len(real[1])}/{len(real[2])}. "
     f"Moire yayginligi (etiket >= 1): %{100 * len(pos) / len(ms):.1f}.", "",
     "| | n | siddet medyan [%10, %90] | KS (gercek moire'li ile) | tepe frekansi* medyan [%10, %90] |", "|---|---|---|---|---|"]
for lv, nm in [(0, "Gercek, moire yok"), (1, "Gercek, hafif"), (2, "Gercek, belirgin")]:
    v = np.array([float(r["siddet"]) for r in real[lv]]); L.append(f"| {nm} | {len(v)} | {q(v)} | | |")
L.append(f"| **Gercek, moire'li (1+2)** | {len(sp)} | {q(sp)} | - | {qf(fpm)} |")
L.append(f"| Banka v1 (tum desenler, PSF 0.20-0.60) | {len(s1)} | {q(s1)} | {ks(s1, sp):.3f} | {qf(f1[s1 > floor])} |")
L.append(f"| **Banka v2 (PSF >= {PSF_MIN}, C4'te kullanilan)** | {v2.sum()} | {q(s1[v2])} | {ks(s1[v2], sp):.3f} | {qf(f1[v2 & (s1 > floor)])} |")
L += ["", f"*Tepe frekansi yalnizca olculebilir moire'li orneklerde (siddet > {floor}).",
      "Not: dagilimlarin alt ucu iki olcumun gurultu tabanindan etkilenir (gercek fotograflarda ~0.0001, sentetikte ~0.0007);",
      "karsilastirma bu yuzden medyan ve %90 yuzdelik uzerinden yapildi. v1 ust ucu (%90) gercegin ~2.2 kati; v2 ust ucu gercekle esit."]
open(R("results/q1_gercek_vs_banka.md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "font.family": "serif", "savefig.bbox": "tight", "figure.dpi": 200})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=0.3))
def ecdf(a_, v, **kw): v = np.sort(v); a_.step(v, np.arange(1, len(v) + 1) / len(v), where="post", **kw)
ecdf(ax[0], [float(r["siddet"]) for r in real[0]], c="0.6", label=f"real, no moiré (n={len(real[0])})")
ecdf(ax[0], sp, c="tab:red", lw=1.4, label=f"real, moiré labelled (n={len(sp)})")
ecdf(ax[0], s1, c="tab:blue", ls=":", label="bank v1 (PSF 0.20–0.60)")
ecdf(ax[0], s1[v2], c="tab:blue", ls="--", lw=1.2, label=f"bank v2 (PSF ≥ {PSF_MIN}), used in C4")
ax[0].set_xscale("log"); ax[0].set_xlabel("moiré strength at 320 px input"); ax[0].set_ylabel("cumulative fraction"); ax[0].legend(fontsize=5.5, frameon=False)
bins = np.linspace(0.04, 0.71, 22)
ax[1].hist(fpm, bins=bins, density=True, alpha=0.55, color="tab:red", label="real, moiré")
ax[1].hist(f1[v2 & (s1 > floor)], bins=bins, density=True, histtype="step", color="tab:blue", lw=1.2, label="bank v2")
ax[1].set_xlabel("dominant moiré frequency (cycles/px)"); ax[1].set_ylabel("density"); ax[1].legend(fontsize=6, frameon=False)
fig.savefig(R("figures/q1_gercek_vs_banka.png")); print("figur: figures/q1_gercek_vs_banka.png")

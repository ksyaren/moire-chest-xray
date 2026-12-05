"""13_banka_ozet.py - Desen bankasinin dagilim figuru ve ozeti. Cikti: figures/q3_banka_dagilim.png, results/q3_banka_ozet.md"""
import csv, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({"font.size": 8, "font.family": "serif", "savefig.bbox": "tight", "figure.dpi": 150})
P = list(csv.DictReader(open(os.path.join(ROOT, "results", "q3_banka_parametreleri.csv"))))
a, ps, s = (np.array([float(r[k]) for r in P]) for k in ("a", "psf_sigma", "std"))
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.45))
sc = axs[0].scatter(a, s, c=ps, s=6, cmap="viridis"); axs[0].set_xlabel("scale a"); axs[0].set_ylabel("moiré strength (std)")
fig.colorbar(sc, ax=axs[0], label="PSF σ")
axs[1].hist(s, bins=40, color="0.4"); axs[1].set_xlabel("moiré strength (std)"); axs[1].set_ylabel("number of patterns")
axs[1].axvline(0.005, ls="--", c="tab:red", lw=0.8)
fig.savefig(os.path.join(ROOT, "figures", "q3_banka_dagilim.png"))
L = ["# Desen bankasi ozeti", "", f"Desen: {len(P)} (400x400, float16). Tohum: desen i icin 1000+i.", "",
     f"Siddet (std): medyan {np.median(s):.4f}, ortalama {s.mean():.4f}, %10-%90 {np.percentile(s,10):.4f}-{np.percentile(s,90):.4f}, max {s.max():.4f}",
     f"Neredeyse moire'siz (std < 0.005): {(s<0.005).sum()} desen (%{100*np.mean(s<0.005):.0f}).",
     f"Korelasyon: siddet-PSF {np.corrcoef(s,ps)[0,1]:.2f}; siddet a'ya dogrusal degil, a~2.0-2.4'te en yuksek (Sekil q1_siddet ile tutarli)."]
open(os.path.join(ROOT, "results", "q3_banka_ozet.md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))

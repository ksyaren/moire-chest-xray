"""
16_artirma_figuru.py - Bildiri figuru: ayni egitim rontgenleri bes kosulda (C0-C4), EGITIMDE KULLANILAN
ayni fonksiyonla (moire_aug.augment_condition). Moire'nin her ornekte gorunmesi icin p_moire=1 (yalnizca figur).
GERCEK VERI -> figures/private/q3_artirma_kosullari.png
Calistirma: python scripts\\16_artirma_figuru.py
"""
import csv, os, sys, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src"))
from moire_aug import augment_condition
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "font.family": "serif", "savefig.bbox": "tight", "figure.dpi": 200})
d = os.path.join(ROOT, "data", "colab")
X = np.load(os.path.join(d, "trainval_x.npy"), mmap_mode="r"); R = list(csv.DictReader(open(os.path.join(d, "trainval.csv"))))
bank = np.load(os.path.join(d, "bank_physical.npy"), mmap_mode="r")
bstd = np.array([float(b.astype(np.float32).std()) for b in bank])
# ornek secimi sabit: tohum 42 ile 3 egitim goruntusu; C4 icin bankadan medyanin ustunde siddetli bir desen
tr = [i for i, r in enumerate(R) if r["split"] == "train"]
pick = np.random.default_rng(42).choice(tr, 3, replace=False)
names = {"C0": "C0: none", "C1": "C1: standard", "C2": "C2: + line overlay", "C3": "C3: + formula moiré", "C4": "C4: + physical moiré"}
fig, axs = plt.subplots(2 * len(pick), 5, figsize=(7.2, 2.9 * len(pick)), gridspec_kw=dict(hspace=0.12, wspace=0.04))
for r, i in enumerate(pick):
    img = X[i].astype(np.float32) / 255
    for c, k in enumerate(names):
        rng = np.random.default_rng([42, int(i)])          # ayni geometrik/parlaklik cekilisi tum kosullarda
        out = augment_condition(img, k, rng, bank, bstd, p_moire=1.0)
        axs[2 * r, c].imshow(out, cmap="gray", vmin=0, vmax=1)
        z = out[120:200, 110:190]
        axs[2 * r + 1, c].imshow(z, cmap="gray", interpolation="nearest")
        if r == 0: axs[0, c].set_title(names[k], fontsize=7)
        for ax in (axs[2 * r, c], axs[2 * r + 1, c]): ax.set_xticks([]); ax.set_yticks([])
    axs[2 * r, 0].set_ylabel("320 px input", fontsize=6); axs[2 * r + 1, 0].set_ylabel("zoom", fontsize=6)
out = os.path.join(ROOT, "figures", "private", "q3_artirma_kosullari.png"); fig.savefig(out); print(out)

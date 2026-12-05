"""
17_gradcam_nitel.py - Nitel ornekler ve Grad-CAM (C0 ve C4; dijital orijinal ve telefon fotografi).

Colab'da (GPU) calistirilir:
  python 17_gradcam_nitel.py --veri /content/veri --runs <runs> --cikti <cikti> \
         [--moire_skoru moire_skoru.csv] [--homografi homografi.npz] [--kosullar C0 C4] [--tohum 0]

Ornek secim kurali (docs/degerlendirme_protokolu.md, sonuclardan ONCE sabitlendi):
  Telefon fotograflari (nokia, iphone) arasindan, ilgili bulgunun POZITIF oldugu ve orijinali bulunan fotograflardan
  moire skoru en yuksek 3 + rastgele 3 (tohum 42). Moire skoru dosyasi yoksa yalnizca rastgele 6 secilir ve bu
  figur adinda/basliginda belirtilir.
Grad-CAM: DenseNet-121 'features' cikisi (son konvolusyon blogu + norm5), sinif logiti icin.
Nicel olcu (homografi dosyasi verilirse): fotografin Grad-CAM haritasi orijinal cercevesine donusturulur,
  dijitalin haritasiyla Pearson korelasyonu; tum uygun test fotograflari uzerinden ortalama ve %95 GA (hasta bootstrap).

Ciktilar (GERCEK VERI -> private klasore yaz):
  gradcam_<bulgu>.png      her satir bir ornek: dijital | C0 CAM | C4 CAM | foto | C0 CAM | C4 CAM, olasiliklar yazili
  gradcam_korelasyon.csv   (homografi varsa) kosul x telefon: ortalama r ve GA
  nitel_secim.csv          secilen orneklerin listesi ve secilme nedeni (moire_top / rastgele)
"""
import argparse, csv, json, os, sys
import numpy as np, cv2, torch, torch.nn.functional as Fn

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "..", "src"), os.path.join(HERE, "kod")): sys.path.insert(0, p)
from train import build_model, MEAN, STD, F


def to_tensor(img_u8, dev):
    x = img_u8.astype(np.float32) / 255.0
    x = (np.repeat(x[None], 3, 0) - MEAN[:, None, None]) / STD[:, None, None]
    return torch.from_numpy(x[None].astype(np.float32)).to(dev)


def gradcam(model, x, cls):
    feats = {}
    h = model.features.register_forward_hook(lambda m, i, o: feats.__setitem__("a", o))
    model.zero_grad(set_to_none=True)
    logit = model(x)[0, cls]; prob = float(torch.sigmoid(logit.detach()))
    A = feats["a"]; g = torch.autograd.grad(logit, A)[0]; h.remove()
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = Fn.relu((w * A).sum(1, keepdim=True))
    cam = Fn.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
    cam = cam / (cam.max() + 1e-8)
    return cam, prob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True); ap.add_argument("--runs", required=True); ap.add_argument("--cikti", required=True)
    ap.add_argument("--kosullar", nargs=2, default=["C0", "C4"]); ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--moire_skoru", default=None, help="CSV: key,source,score (Parca 2)")
    ap.add_argument("--homografi", default=None, help="NPZ: '<source>|<key>' -> 3x3, foto(320px) -> orijinal(320px)")
    ap.add_argument("--bulgular", nargs="*", default=F); ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--haric", default=None, help="Kalibrasyon kumesi CSV (sutun: patient): bu hastalar korelasyondan cikarilir")
    a = ap.parse_args(); os.makedirs(a.cikti, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X = np.load(os.path.join(a.veri, "test_x.npy"), mmap_mode="r")
    R = list(csv.DictReader(open(os.path.join(a.veri, "test.csv"), encoding="utf-8")))
    dig = {r["key"]: i for i, r in enumerate(R) if r["source"] == "digital_train"}
    models = {}
    for k in a.kosullar:
        path = os.path.join(a.runs, k, f"seed{a.tohum}", "en_iyi_model.pt")
        m = build_model(pretrained=False); m.load_state_dict(torch.load(path, map_location=dev)); models[k] = m.to(dev).eval()
    score = {}
    if a.moire_skoru:
        for r in csv.DictReader(open(a.moire_skoru)): score[(r["source"], r["key"])] = float(r["score"])
    H = dict(np.load(a.homografi)) if a.homografi else None
    haric = {r["patient"] for r in csv.DictReader(open(a.haric, encoding="utf-8"))} if a.haric else set()

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "savefig.bbox": "tight", "figure.dpi": 200})
    secim = []
    for f in a.bulgular:
        j = F.index(f)
        cand = [i for i, r in enumerate(R) if r["source"] in ("nokia", "iphone") and r["key"] in dig and r[f + "_raw"] == "1"]
        if score: cand = [i for i in cand if (R[i]["source"], R[i]["key"]) in score]   # yalnizca hizalanmis (olculmus) fotograflar
        rng = np.random.default_rng(42)
        if score:
            cand_s = sorted(cand, key=lambda i: -score.get((R[i]["source"], R[i]["key"]), -1))
            top = cand_s[:3]; rest = [i for i in cand if i not in top]
            chosen = [(i, "moire_top") for i in top] + [(int(i), "rastgele") for i in rng.choice(rest, min(3, len(rest)), replace=False)]
        else:
            chosen = [(int(i), "rastgele") for i in rng.choice(cand, min(6, len(cand)), replace=False)]
        if not chosen: continue
        k0, k1 = a.kosullar
        fig, axs = plt.subplots(len(chosen), 6, figsize=(7.2, 1.35 * len(chosen)), gridspec_kw=dict(wspace=0.03, hspace=0.25))
        axs = np.atleast_2d(axs)
        for r_, (i, why) in enumerate(chosen):
            di = dig[R[i]["key"]]; row = dict(bulgu=f, source=R[i]["source"], key=R[i]["key"], neden=why,
                                              moire_skoru=score.get((R[i]["source"], R[i]["key"]), ""))
            for c0, (idx, lab) in enumerate([(di, "digital"), (i, R[i]["source"] + " photo")]):
                img = np.asarray(X[idx]); x = to_tensor(img, dev)
                axs[r_, 3 * c0].imshow(img, cmap="gray"); axs[r_, 3 * c0].set_title(lab if r_ == 0 else "", fontsize=7)
                for c1, k in enumerate((k0, k1)):
                    cam, p = gradcam(models[k], x, j); row[f"p_{k}_{lab.split()[0]}"] = round(p, 3)
                    ax = axs[r_, 3 * c0 + 1 + c1]; ax.imshow(img, cmap="gray"); ax.imshow(cam, cmap="jet", alpha=0.4, vmin=0, vmax=1)
                    ax.text(4, 20, f"p={p:.2f}", color="w", fontsize=6, bbox=dict(fc="k", alpha=0.5, pad=1, lw=0))
                    if r_ == 0: ax.set_title(f"{k} Grad-CAM", fontsize=7)
            axs[r_, 0].set_ylabel(("top moiré" if why == "moire_top" else "random"), fontsize=6)
            secim.append(row)
        for ax in axs.ravel(): ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f"{f} (positive cases). Left: digital original; right: phone photo of the same X-ray. "
                     f"p = predicted probability." + ("" if score else " [no moiré score: random selection]"), fontsize=7, y=0.93)
        fig.savefig(os.path.join(a.cikti, f"gradcam_{f.replace(' ', '_')}.png")); plt.close(fig)
    with open(os.path.join(a.cikti, "nitel_secim.csv"), "w", newline="") as fh:
        keys = sorted({k for r in secim for k in r}, key=lambda k: (k.startswith("p_"), k))
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(secim)

    # nicel: Grad-CAM korelasyonu (homografi gerekli)
    if H is None:
        print("Homografi verilmedi: Grad-CAM korelasyonu atlandi (Parca 2 sonrasi tekrar calistir)."); return
    rows = []
    for ph in ("nokia", "iphone"):
        idx = [i for i, r in enumerate(R) if r["source"] == ph and r["key"] in dig and f"{ph}|{r['key']}" in H]
        if haric: idx = [i for i in idx if R[i]["patient"] not in haric]
        for k in a.kosullar:
            rs, pats = [], []
            for i in idx:
                di = dig[R[i]["key"]]; Hm = H[f"{ph}|{R[i]['key']}"]
                vals = []
                for f in a.bulgular:
                    j = F.index(f)
                    cd, _ = gradcam(models[k], to_tensor(np.asarray(X[di]), dev), j)
                    cp, _ = gradcam(models[k], to_tensor(np.asarray(X[i]), dev), j)
                    cp = cv2.warpPerspective(cp.astype(np.float32), Hm.astype(np.float64), (320, 320))
                    msk = cv2.warpPerspective(np.ones((320, 320), np.float32), Hm.astype(np.float64), (320, 320)) > 0.5
                    if msk.sum() > 1000: vals.append(np.corrcoef(cd[msk], cp[msk])[0, 1])
                if vals: rs.append(np.nanmean(vals)); pats.append(R[i]["patient"])
            rs, pats = np.array(rs), np.array(pats); up = np.unique(pats); rng = np.random.default_rng(42)
            grp = {p: np.flatnonzero(pats == p) for p in up}
            bs = [rs[np.concatenate([grp[p] for p in rng.choice(up, len(up))])].mean() for _ in range(a.n_boot)]
            rows.append(dict(kosul=k, telefon=ph, n=len(rs), ortalama_r=f"{rs.mean():.3f}",
                             GA95=f"[{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]"))
    with open(os.path.join(a.cikti, "gradcam_korelasyon.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(rows)


if __name__ == "__main__":
    main()

"""
train.py - Q3: DenseNet-121 egitimi (kosullar C0-C4), Colab'da veya yerelde.

Ornek:
    python train.py --veri /content/veri --cikti /content/drive/MyDrive/moire-chest-xray/runs --kosul C4 --tohum 0

Kosullar (docs/degerlendirme_protokolu.md):
    C0  artirma yok
    C1  standart artirma (donme +-10, olcek 0.9-1.1, kaydirma +-%5, parlaklik/kontrast +-%10)
    C2  C1 + CheXphoto tarzi cizgi moire (p=0.5)
    C3  C1 + formul tabanli moire (p=0.5)
    C4  C1 + fiziksel simulator desenleri (p=0.5)
    C2/C3 siddeti C4 bankasinin siddet dagilimindan orneklenir; C4 desenleri fiziksel siddetiyle uygulanir.
    Moire, geometrik artirmadan SONRA (sensor cercevesinde), parlaklik/kontrasttan ONCE uygulanir.

Egitim: ImageNet agirlikli DenseNet-121, 320x320, Adam lr 1e-4, batch 16 (CheXpert makalesiyle ayni), AMP; ust sinir 100 epoch,
erken durdurma val makro AUROC (sabir 3), ReduceLROnPlateau (0.5, sabir 1). Kullanilan model = en iyi val epoch'u.
Degerlendirme etiketi: 1 pozitif, 0/bos negatif, -1 maskelenir.

Klasor: runs/<kosul>/seed<t>/ (akil sagligi: runs/kontrol/). Kaldigi yerden devam: her epoch sonunda <run>/son.pt yazilir; ayni komut tekrar calistirilirsa devam eder.
Bitmis kosu (<run>/metrikler.json var) atlanir.
"""
import argparse, csv, json, os, platform, random, subprocess, sys, time
import numpy as np
import cv2
cv2.setNumThreads(0)          # fork + OpenCV is parcaciklari kilitlenmesini onler (DataLoader workers)
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from moire_aug import augment_condition

F = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
TEST_SOURCES = ["digital_valid", "oneplus", "digital_train", "nokia", "iphone"]


# ----------------------------------------------------------------------------- veri
def raw_to_eval(v):
    """Degerlendirme etiketi: 1 -> 1, 0/bos -> 0, -1 -> nan (maske)."""
    if v in ("", None): return 0.0
    v = int(float(v))
    return np.nan if v == -1 else float(v)


class XRay(Dataset):
    """X: tum paket dizisi (memmap); idx: bu kumenin X/rows icindeki satirlari (bellege kopyalanmaz)."""
    def __init__(self, X, all_rows, idx, kosul, train, bank=None, bank_std=None, karisik=None, seed=0):
        self.X, self.idx, self.kosul, self.train = X, np.asarray(idx), kosul, train
        rows = [all_rows[i] for i in idx]; self.rows = rows
        self.bank, self.bank_std, self.seed = bank, bank_std, seed
        self.y_train = np.array([[float(r[f]) for f in F] for r in rows], np.float32) if "Atelectasis" in rows[0] else None
        self.y_eval = np.array([[raw_to_eval(r[f + "_raw"]) for f in F] for r in rows], np.float32)
        if karisik is not None and self.y_train is not None:       # akil sagligi kontrolu: etiketleri karistir
            self.y_train = self.y_train[karisik]

    def __len__(self): return len(self.idx)

    def image(self, i): return self.X[self.idx[i]].astype(np.float32) / 255.0

    def augment(self, img, rng):
        return augment_condition(img, self.kosul, rng, self.bank, self.bank_std)

    def __getitem__(self, i):
        img = self.image(i)
        if self.train:
            info = torch.utils.data.get_worker_info()
            rng = np.random.default_rng([self.seed, i, int(torch.randint(0, 2**31 - 1, (1,)).item()),
                                         info.id if info else 0])
            img = self.augment(img, rng)
        x = (np.repeat(img[None], 3, 0) - MEAN[:, None, None]) / STD[:, None, None]
        y = self.y_train[i] if (self.train and self.y_train is not None) else self.y_eval[i]
        return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y), i


# ----------------------------------------------------------------------------- olcut
def auroc(y, p):
    from sklearn.metrics import roc_auc_score
    m = ~np.isnan(y)
    y, p = y[m], p[m]
    if len(np.unique(y)) < 2: return float("nan")
    return float(roc_auc_score(y, p))


def all_auroc(Y, P):
    a = [auroc(Y[:, j], P[:, j]) for j in range(len(F))]
    return a, float(np.nanmean(a))


@torch.no_grad()
def predict(model, loader, dev, amp):
    model.eval(); P, Y, I, L = [], [], [], 0.0
    crit = nn.BCEWithLogitsLoss(reduction="none")
    for x, y, i in loader:
        x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast(dev.type, enabled=amp):
            o = model(x).float()
        yy = y.to(dev); msk = ~torch.isnan(yy)
        L += float((crit(o, torch.nan_to_num(yy)) * msk).sum() / msk.sum().clamp(min=1)) * len(x)
        P.append(torch.sigmoid(o).cpu().numpy()); Y.append(y.numpy()); I.append(i.numpy())
    return np.concatenate(P), np.concatenate(Y), np.concatenate(I), L / len(loader.dataset)


# ----------------------------------------------------------------------------- yardimci
def env_info(dev):
    def ver(m):
        try: return __import__(m).__version__
        except Exception: return None
    git = None
    try:
        git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(os.path.abspath(__file__)),
                                      stderr=subprocess.DEVNULL).decode().strip()
    except Exception: pass
    return dict(python=platform.python_version(), torch=torch.__version__, torchvision=ver("torchvision"),
                numpy=np.__version__, opencv=cv2.__version__, sklearn=ver("sklearn"), git_commit=git,
                gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", platform=platform.platform())


def run_dir(root, kosul, tohum, karisik=False, alt=0):
    """Klasor duzeni: runs/<kosul>/seed<t>/ ; akil sagligi: runs/kontrol/<kosul>_seed<t>_karisik/ ;
    deneme (alt kume): runs/deneme/<kosul>_seed<t>_alt<n>/"""
    if alt: return os.path.join(root, "deneme", f"{kosul}_seed{tohum}_alt{alt}")
    if karisik: return os.path.join(root, "kontrol", f"{kosul}_seed{tohum}_karisik")
    return os.path.join(root, kosul, f"seed{tohum}")


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def build_model(pretrained=True):
    import torchvision
    w = torchvision.models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    m = torchvision.models.densenet121(weights=w)
    m.classifier = nn.Linear(m.classifier.in_features, len(F))
    return m


SRC_STYLE = {"digital_valid": ("Digital valid", "--", "0.2"), "oneplus": ("OnePlus photo", "-", "tab:green"),
             "digital_train": ("Digital originals", "--", "0.6"), "nokia": ("Nokia photo", "-", "tab:blue"),
             "iphone": ("iPhone photo", "-", "tab:orange")}


def plots(run, hist, test_P, test_Y, test_src, name):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from sklearn.metrics import roc_curve
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "savefig.bbox": "tight", "figure.dpi": 200})
    ep = [h["epoch"] for h in hist]; b = max(hist, key=lambda h: h["val_macro_auroc"])
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.35))
    axs[0].plot(ep, [h["train_loss"] for h in hist], "o-", ms=3, label="train")
    axs[0].plot(ep, [h["val_loss"] for h in hist], "o-", ms=3, label="validation")
    axs[0].set_xlabel("Epoch"); axs[0].set_ylabel("BCE loss"); axs[0].legend(frameon=False)
    axs[1].plot(ep, [h["val_macro_auroc"] for h in hist], "o-", ms=3, c="tab:green")
    axs[1].axvline(b["epoch"], ls="--", c="0.5", lw=0.8)
    axs[1].annotate(f"best: epoch {b['epoch']}\nAUROC {b['val_macro_auroc']:.3f}", (b["epoch"], b["val_macro_auroc"]),
                    xytext=(5, -18), textcoords="offset points", fontsize=7)
    axs[1].set_xlabel("Epoch"); axs[1].set_ylabel("Validation macro AUROC")
    for ax in axs: ax.xaxis.set_major_locator(MaxNLocator(integer=True)); ax.grid(alpha=0.3)
    fig.suptitle(f"{name}: learning curves (early stopping on validation macro AUROC)", fontsize=8, y=1.02)
    fig.savefig(os.path.join(run, "ogrenme_egrisi.png")); plt.close(fig)

    fig, axs = plt.subplots(1, len(F), figsize=(12.5, 3.0), gridspec_kw=dict(wspace=0.3))
    for j, f in enumerate(F):
        for s in TEST_SOURCES:
            m = (test_src == s) & ~np.isnan(test_Y[:, j])
            if m.sum() == 0 or len(np.unique(test_Y[m, j])) < 2: continue
            fpr, tpr, _ = roc_curve(test_Y[m, j], test_P[m, j]); lab, ls, c = SRC_STYLE[s]
            axs[j].plot(fpr, tpr, ls, c=c, lw=1, label=f"{lab}: {auroc(test_Y[m, j], test_P[m, j]):.3f}")
        axs[j].plot([0, 1], [0, 1], "k:", lw=0.6); axs[j].set_title(f, fontsize=8)
        axs[j].set_xlabel("False positive rate"); axs[j].set_aspect("equal")
        axs[j].legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False, title="AUROC", title_fontsize=6)
    axs[0].set_ylabel("True positive rate")
    fig.suptitle(f"{name}: test ROC curves. Dashed = digital images; solid = phone photos. "
                 "'Digital originals' are the same X-rays that were photographed (Nokia/iPhone).", fontsize=8, y=0.93)
    fig.savefig(os.path.join(run, "roc_egrileri.png")); plt.close(fig)


def aug_examples(run, ds, n=6):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, n, figsize=(1.6 * n, 3.4))
    rng = np.random.default_rng(0)
    for k in range(n):
        img = ds.image(k)
        axs[0, k].imshow(img, cmap="gray", vmin=0, vmax=1); axs[0, k].axis("off")
        aug, inf = augment_condition(img, ds.kosul, rng, ds.bank, ds.bank_std, return_info=True)
        axs[1, k].imshow(aug, cmap="gray", vmin=0, vmax=1); axs[1, k].axis("off")
        axs[1, k].set_title("+ moiré" if inf["moire"] else "", fontsize=6)
    axs[0, 0].set_title("original", fontsize=7, loc="left"); axs[1, 0].set_title(f"{ds.kosul} augmented", fontsize=7, loc="left")
    fig.savefig(os.path.join(run, "artirma_ornekleri.png"), dpi=130, bbox_inches="tight"); plt.close(fig)


# ----------------------------------------------------------------------------- ana
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True); ap.add_argument("--cikti", required=True)
    ap.add_argument("--kosul", required=True, choices=["C0", "C1", "C2", "C3", "C4"])
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--max_epoch", type=int, default=100); ap.add_argument("--sabir", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--karisik_etiket", action="store_true", help="akil sagligi kontrolu: egitim etiketlerini karistir")
    ap.add_argument("--alt_kume", type=int, default=0, help="hizli deneme: train/val/test'ten en fazla bu kadar")
    ap.add_argument("--no_pretrained", action="store_true")
    a = ap.parse_args()

    name = f"{a.kosul}_seed{a.tohum}" + ("_karisik" if a.karisik_etiket else "") + (f"_alt{a.alt_kume}" if a.alt_kume else "")
    run = run_dir(a.cikti, a.kosul, a.tohum, a.karisik_etiket, a.alt_kume); os.makedirs(run, exist_ok=True)
    if os.path.exists(os.path.join(run, "metrikler.json")):
        print(f"[{name}] zaten bitmis, atlaniyor."); return
    set_seed(a.tohum)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); amp = dev.type == "cuda"

    # --- veri
    man = json.load(open(os.path.join(a.veri, "manifest.json")))
    Xtv = np.load(os.path.join(a.veri, "trainval_x.npy"), mmap_mode="r")
    Xte = np.load(os.path.join(a.veri, "test_x.npy"), mmap_mode="r")
    rtv = list(csv.DictReader(open(os.path.join(a.veri, "trainval.csv"), encoding="utf-8")))
    rte = list(csv.DictReader(open(os.path.join(a.veri, "test.csv"), encoding="utf-8")))
    tr_i = [i for i, r in enumerate(rtv) if r["split"] == "train"]; va_i = [i for i, r in enumerate(rtv) if r["split"] == "val"]
    te_i = list(range(len(rte)))
    if a.alt_kume:
        rs = np.random.default_rng(0)
        tr_i = sorted(rs.choice(tr_i, min(a.alt_kume, len(tr_i)), replace=False).tolist())
        va_i = sorted(rs.choice(va_i, min(a.alt_kume, len(va_i)), replace=False).tolist())
        te_i = [i for s in TEST_SOURCES for i in [j for j, r in enumerate(rte) if r["source"] == s][:a.alt_kume]]
    pt = lambda idx, R: {R[i]["patient"] for i in idx}
    leak = dict(train_val=len(pt(tr_i, rtv) & pt(va_i, rtv)), train_test=len(pt(tr_i, rtv) & pt(te_i, rte)),
                val_test=len(pt(va_i, rtv) & pt(te_i, rte)))
    assert all(v == 0 for v in leak.values()), f"SIZINTI: {leak}"

    bank = bank_std = banka_md5 = None
    if a.kosul in ("C2", "C3", "C4"):
        bank = np.load(os.path.join(a.veri, "bank_physical.npy"), mmap_mode="r")
        bank_std = np.array([float(b.astype(np.float32).std()) for b in bank])
        import hashlib; _h = hashlib.md5()
        with open(os.path.join(a.veri, "bank_physical.npy"), "rb") as _f:
            for _b in iter(lambda: _f.read(1 << 22), b""): _h.update(_b)
        banka_md5 = _h.hexdigest()
    karisik = np.random.default_rng(a.tohum).permutation(len(tr_i)) if a.karisik_etiket else None
    ds_tr = XRay(Xtv, rtv, tr_i, a.kosul, True, bank, bank_std, karisik, a.tohum)
    ds_va = XRay(Xtv, rtv, va_i, "C0", False); ds_te = XRay(Xte, rte, te_i, "C0", False)
    Rt = ds_te.rows
    g = torch.Generator(); g.manual_seed(a.tohum)
    kw = dict(num_workers=a.workers, pin_memory=amp, persistent_workers=a.workers > 0)
    dl_tr = DataLoader(ds_tr, a.batch, shuffle=True, drop_last=True, generator=g, **kw)
    dl_va = DataLoader(ds_va, 64, shuffle=False, **kw); dl_te = DataLoader(ds_te, 64, shuffle=False, **kw)

    cfg = dict(run=name, kosul=a.kosul, tohum=a.tohum, max_epoch=a.max_epoch, sabir=a.sabir, batch=a.batch, lr=a.lr,
               optimizer="Adam", scheduler="ReduceLROnPlateau(max, 0.5, patience=1)", amp=amp, girdi=320,
               moire_p=0.5 if a.kosul in ("C2", "C3", "C4") else 0.0, banka_md5=banka_md5, karisik_etiket=a.karisik_etiket, alt_kume=a.alt_kume,
               n_train=len(tr_i), n_val=len(va_i), n_test=len(te_i), sizinti_kontrolu=leak,
               paket_manifest=dict(olusturma=man.get("olusturma"), splits_md5=man.get("splits_md5"), md5=man.get("md5")),
               ortam=env_info(dev), baslangic=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(cfg, open(os.path.join(run, "config.json"), "w"), indent=2, ensure_ascii=False)
    if not os.path.exists(os.path.join(run, "artirma_ornekleri.png")): aug_examples(run, ds_tr)

    # --- model
    model = build_model(not a.no_pretrained).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    crit = nn.BCEWithLogitsLoss()
    start, best, bad, hist = 1, -1.0, 0, []
    ck = os.path.join(run, "son.pt")
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sch.load_state_dict(s["sch"]); scaler.load_state_dict(s["scaler"])
        start, best, bad, hist = s["epoch"] + 1, s["best"], s["bad"], s["hist"]
        torch.set_rng_state(s["rng_torch"]); np.random.set_state(s["rng_np"]); random.setstate(s["rng_py"]); g.set_state(s["rng_gen"])
        if amp and s.get("rng_cuda") is not None: torch.cuda.set_rng_state_all(s["rng_cuda"])
        print(f"[{name}] epoch {s['epoch']}'ten devam (en iyi val {best:.4f}, sabir sayaci {bad})")
    print(f"[{name}] cihaz {cfg['ortam']['gpu']}, train {len(tr_i)}, val {len(va_i)}, test {len(te_i)}, sizinti {leak}")

    for ep in range(start, a.max_epoch + 1):
        if bad >= a.sabir: break
        model.train(); t0 = time.time(); tl, n = 0.0, 0
        for b, (x, y, _) in enumerate(dl_tr):
            x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last); y = y.to(dev, non_blocking=True)
            with torch.autocast(dev.type, enabled=amp):
                loss = crit(model(x).float(), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += float(loss.detach()) * len(x); n += len(x)
            if b % 200 == 0:
                print(f"  ep{ep} {b}/{len(dl_tr)} loss {tl/max(n,1):.4f} ({n/(time.time()-t0):.0f} goruntu/s)", flush=True)
        ttrain = time.time() - t0
        P, Y, _, vl = predict(model, dl_va, dev, amp); per, mac = all_auroc(Y, P)
        sch.step(mac)
        h = dict(epoch=ep, train_loss=tl / n, val_loss=vl, val_macro_auroc=mac, **{f"val_{f}": v for f, v in zip(F, per)},
                 lr=opt.param_groups[0]["lr"], sure_egitim_s=round(ttrain, 1), sure_toplam_s=round(time.time() - t0, 1))
        hist.append(h)
        if mac > best:
            best, bad = mac, 0
            torch.save(model.state_dict(), os.path.join(run, "en_iyi_model.pt"))
        else:
            bad += 1
        with open(os.path.join(run, "egitim_log.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(hist[0])); w.writeheader(); w.writerows(hist)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), scaler=scaler.state_dict(),
                        epoch=ep, best=best, bad=bad, hist=hist, rng_torch=torch.get_rng_state(), rng_np=np.random.get_state(),
                        rng_py=random.getstate(), rng_gen=g.get_state(),
                        rng_cuda=torch.cuda.get_rng_state_all() if amp else None), ck + ".tmp")
        os.replace(ck + ".tmp", ck)
        print(f"[{name}] epoch {ep}: train {h['train_loss']:.4f} val {vl:.4f} val makro AUROC {mac:.4f} "
              f"(en iyi {best:.4f}, sabir {bad}/{a.sabir}) lr {h['lr']:.1e} {h['sure_toplam_s']/60:.1f} dk", flush=True)

    # --- test (bir kez, en iyi model)
    model.load_state_dict(torch.load(os.path.join(run, "en_iyi_model.pt"), map_location=dev))
    P, Y, I, _ = predict(model, dl_te, dev, amp)
    src = np.array([Rt[i]["source"] for i in I])
    with open(os.path.join(run, "tahminler_test.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["key", "patient", "source", *[f"p_{x}" for x in F], *[f"y_{x}" for x in F]])
        for k, i in enumerate(I):
            r = Rt[i]; w.writerow([r["key"], r["patient"], r["source"], *np.round(P[k], 6), *Y[k]])
    met = dict(run=name, en_iyi_epoch=max(hist, key=lambda h: h["val_macro_auroc"])["epoch"], en_iyi_val_makro=best,
               epoch_sayisi=len(hist), test={})
    for s in TEST_SOURCES:
        m = src == s
        if m.sum() == 0: continue
        per, mac = all_auroc(Y[m], P[m])
        met["test"][s] = dict(n=int(m.sum()), makro_auroc=mac, **{f: v for f, v in zip(F, per)},
                              n_pozitif={f: int(np.nansum(Y[m, j])) for j, f in enumerate(F)})
    plots(run, hist, P, Y, src, name)
    cfg["bitis"] = time.strftime("%Y-%m-%d %H:%M:%S"); json.dump(cfg, open(os.path.join(run, "config.json"), "w"), indent=2, ensure_ascii=False)
    json.dump(met, open(os.path.join(run, "metrikler.json"), "w"), indent=2, ensure_ascii=False)
    if os.path.exists(ck): os.remove(ck)                 # yer kazan: en_iyi_model.pt kalir
    print(f"[{name}] BITTI. " + ", ".join(f"{s}: {v['makro_auroc']:.3f}" for s, v in met["test"].items()))


if __name__ == "__main__":
    main()

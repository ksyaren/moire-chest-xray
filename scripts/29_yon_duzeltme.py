"""
29_yon_duzeltme.py - Ek deney: test aninda yon duzeltme (docs/degerlendirme_protokolu.md, "Ek deney" bolumu).

Telefon fotograflari 90 derecenin katlariyla dik konuma cevrilip modellere yeniden verilir. Iki yontem:
  oracle_dik  : k = round(-aci/90) mod 4; aci hizalama homografisinden (dijitali kullanir -> ust sinir).
  otomatik_dik: oz-denetimli yon siniflandirici (ResNet-18, ImageNet agirliklari). YALNIZCA CheXpert egitim bolumunun
                dijital goruntuleriyle egitilir: goruntu fotograf benzeri artirmayla bozulur ve 0/90/180/270 derece dondurulur,
                model donusu tahmin eder. Hicbir hastalik etiketi ve hicbir test goruntusu egitimde kullanilmaz.
Modeller: runs/C*/seed*/en_iyi_model.pt (25 Q3 modeli) ve TorchXRayVision nih/pc/mimic_nb.
Tutarlilik: yeniden hesaplanan ham tahminler kayitli tahminler_test.csv ile karsilastirilir (uyusmazsa durur).

Yerel (Windows, GPU):
  python scripts\\29_yon_duzeltme.py --veri data\\colab --runs runs --homografi data\\parca2_drive\\homografi_320.npz --cikti results\\yon --txrv
Colab (GPU):
  python 29_yon_duzeltme.py --veri /content/veri --runs <runs> --homografi <homografi_320.npz> --cikti <Drive>/yon --txrv
Kaldigi yerden devam eder (egitilmis yon modeli ve biten model tahminleri atlanir).
Ciktilar: yon_model.pt, yon_siniflandirici.json, yon_k.csv, parca/*.csv -> yon_tahminler.csv
"""
import argparse, csv, glob, json, os, sys, time
import numpy as np, cv2, torch, torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "..", "src"), os.path.join(HERE, "kod")): sys.path.insert(0, p)
from train import build_model, MEAN, STD, F

PHONES = ("nokia", "iphone", "oneplus")
INET_M, INET_S = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


# ---------------------------------------------------------------- yon siniflandirici
def photo_like(img, rng):
    """Dijital rontgeni (float [0,1], 320x320) kabaca 'ekran/film fotografi'na benzet: kucult + arka plan, perspektif,
    kucuk donme, parlaklik/kontrast/gamma, bulaniklik, gurultu. (Moire EKLENMEZ.)"""
    S = img.shape[0]; s = rng.uniform(0.55, 1.0)
    bg = rng.uniform(0.0, 0.9); can = np.full((S, S), bg, np.float32)
    can += np.linspace(0, rng.uniform(-0.2, 0.2), S, dtype=np.float32)[None, :] * (rng.random() < 0.5)
    w = int(S * s); x0, y0 = rng.integers(0, S - w + 1, 2)
    src = np.float32([[0, 0], [S, 0], [S, S], [0, S]])
    j = lambda: rng.uniform(-0.08, 0.08) * w
    dst = np.float32([[x0 + j(), y0 + j()], [x0 + w + j(), y0 + j()], [x0 + w + j(), y0 + w + j()], [x0 + j(), y0 + w + j()]])
    M = cv2.getPerspectiveTransform(src, dst)
    R = cv2.getRotationMatrix2D((S / 2, S / 2), rng.uniform(-8, 8), 1.0); M = np.vstack([R, [0, 0, 1]]) @ M
    warped = cv2.warpPerspective(img, M, (S, S), flags=cv2.INTER_LINEAR, borderValue=-1)
    out = np.where(warped < 0, can, warped)
    out = np.clip((out - 0.5) * rng.uniform(0.7, 1.3) + 0.5 + rng.uniform(-0.15, 0.15), 0, 1) ** rng.uniform(0.7, 1.4)
    if rng.random() < 0.7: out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, 1.5))
    out = out + rng.normal(0, rng.uniform(0, 0.03), out.shape)
    return np.clip(out, 0, 1).astype(np.float32)


def to_inet(img01, size=224):
    x = cv2.resize(img01, (size, size), interpolation=cv2.INTER_AREA)
    return ((np.repeat(x[None], 3, 0) - INET_M[:, None, None]) / INET_S[:, None, None]).astype(np.float32)


class YonDS(torch.utils.data.Dataset):
    def __init__(self, X, idx, seed, foto=True):
        self.X, self.idx, self.seed, self.foto = X, np.asarray(idx), seed, foto
    def __len__(self): return len(self.idx)
    def __getitem__(self, i):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, i, int(torch.randint(0, 2**31 - 1, (1,)).item()), info.id if info else 0])
        img = self.X[self.idx[i]].astype(np.float32) / 255
        if self.foto: img = photo_like(img, rng)
        k = int(rng.integers(4)); img = np.ascontiguousarray(np.rot90(img, k))
        return torch.from_numpy(to_inet(img)), k


class YonDSsabit(YonDS):
    """Degerlendirme: her ornek icin sabit tohumlu artirma ve donus (tekrarlanabilir dogruluk)."""
    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, i])
        img = self.X[self.idx[i]].astype(np.float32) / 255
        if self.foto: img = photo_like(img, rng)
        k = int(rng.integers(4)); img = np.ascontiguousarray(np.rot90(img, k))
        return torch.from_numpy(to_inet(img)), k


def yon_model(pretrained=True):
    import torchvision
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    m.fc = nn.Linear(m.fc.in_features, 4); return m


def acc(m, dl, dev):
    m.eval(); c = n = 0
    with torch.no_grad():
        for x, k in dl:
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                p = m(x.to(dev)).argmax(1).cpu()
            c += int((p == k).sum()); n += len(k)
    return c / max(n, 1)


def train_yon(a, dev, out_json):
    Xtv = np.load(os.path.join(a.veri, "trainval_x.npy"), mmap_mode="r")
    rows = list(csv.DictReader(open(os.path.join(a.veri, "trainval.csv"), encoding="utf-8")))
    rng = np.random.default_rng(0)
    tr = [i for i, r in enumerate(rows) if r["split"] == "train"]; va = [i for i, r in enumerate(rows) if r["split"] == "val"]
    tr = sorted(rng.choice(tr, min(a.n_train, len(tr)), replace=False).tolist()); va = sorted(rng.choice(va, min(a.n_val, len(va)), replace=False).tolist())
    kw = dict(batch_size=a.batch, num_workers=a.workers, pin_memory=dev.type == "cuda")
    dl_tr = torch.utils.data.DataLoader(YonDS(Xtv, tr, 1), shuffle=True, drop_last=True, **kw)
    dl_vf = torch.utils.data.DataLoader(YonDSsabit(Xtv, va, 2, foto=True), **kw)
    dl_vd = torch.utils.data.DataLoader(YonDSsabit(Xtv, va, 3, foto=False), **kw)
    m = yon_model(not a.no_pretrained).to(dev); opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=a.yon_epoch * len(dl_tr))
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda"); log = []; t0 = time.time()
    for ep in range(a.yon_epoch):
        m.train()
        for x, k in dl_tr:
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                loss = nn.functional.cross_entropy(m(x.to(dev)), k.to(dev))
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
        log.append(dict(epoch=ep + 1, val_dogruluk_foto_benzeri=acc(m, dl_vf, dev), val_dogruluk_dijital=acc(m, dl_vd, dev),
                        sure_s=round(time.time() - t0)))
        print("  yon siniflandirici:", log[-1], flush=True)
    torch.save(m.state_dict(), os.path.join(a.cikti, "yon_model.pt"))
    json.dump(dict(model="resnet18 (ImageNet)", n_train=len(tr), n_val=len(va), epoch=a.yon_epoch, batch=a.batch,
                   egitim_verisi="CheXpert egitim bolumu, yalnizca dijital goruntuler; etiket kullanilmadi", log=log),
              open(out_json, "w"), indent=1, ensure_ascii=False)
    return m


# ---------------------------------------------------------------- test fotograflari
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True); ap.add_argument("--runs", required=True)
    ap.add_argument("--homografi", required=True); ap.add_argument("--cikti", required=True)
    ap.add_argument("--n_train", type=int, default=20000); ap.add_argument("--n_val", type=int, default=3000)
    ap.add_argument("--yon_epoch", type=int, default=3); ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=0 if os.name == "nt" else 2)  # Windows: 0 (memmap kopyalanmasin)
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--txrv", action="store_true", help="TorchXRayVision modellerini de calistir")
    a = ap.parse_args(); os.makedirs(os.path.join(a.cikti, "parca"), exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); amp = dev.type == "cuda"
    torch.manual_seed(0)

    # 1) yon siniflandirici
    js = os.path.join(a.cikti, "yon_siniflandirici.json"); mp = os.path.join(a.cikti, "yon_model.pt")
    if os.path.exists(mp) and os.path.exists(js):
        ym = yon_model(False); ym.load_state_dict(torch.load(mp, map_location="cpu")); ym = ym.to(dev); print("yon modeli yuklendi")
    else:
        ym = train_yon(a, dev, js)
    ym.eval()

    # 2) test fotograflari ve k degerleri
    R = list(csv.DictReader(open(os.path.join(a.veri, "test.csv"), encoding="utf-8")))
    X = np.load(os.path.join(a.veri, "test_x.npy"), mmap_mode="r"); H = dict(np.load(a.homografi))
    items = [(i, r) for i, r in enumerate(R) if r["source"] in PHONES and f"{r['source']}|{r['key']}" in H]
    kfile = os.path.join(a.cikti, "yon_k.csv")
    if os.path.exists(kfile):
        K = {(r["source"], r["key"]): (int(r["k_oracle"]), int(r["k_otomatik"])) for r in csv.DictReader(open(kfile))}
    else:
        K, rows = {}, []
        for s in range(0, len(items), 128):
            B = items[s:s + 128]
            x = torch.from_numpy(np.stack([to_inet(np.asarray(X[i]).astype(np.float32) / 255) for i, _ in B])).to(dev)
            with torch.no_grad(), torch.autocast(dev.type, enabled=amp):
                pr = torch.softmax(ym(x).float(), 1).cpu().numpy()
            for (i, r), p in zip(B, pr):
                h = H[f"{r['source']}|{r['key']}"]; ang = np.degrees(np.arctan2(h[1, 0], h[0, 0]))
                ko = int(np.round(-ang / 90)) % 4; ka = (4 - int(p.argmax())) % 4
                K[(r["source"], r["key"])] = (ko, ka)
                rows.append(dict(source=r["source"], key=r["key"], patient=r["patient"], aci=round(float(ang), 2), k_oracle=ko, k_otomatik=ka,
                                 **{f"p_don{j * 90}": round(float(p[j]), 4) for j in range(4)}))
        with open(kfile, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    J = json.load(open(js))
    if "test_dogruluk" not in J:
        J["test_dogruluk"] = {}
        for ph in PHONES:
            v = [(ko, ka) for (s, _), (ko, ka) in K.items() if s == ph]
            J["test_dogruluk"][ph] = dict(n=len(v), oracle_donuk=sum(ko != 0 for ko, _ in v),
                                          otomatik_oracle_ile_ayni=round(float(np.mean([ko == ka for ko, ka in v])), 4))
        json.dump(J, open(js, "w"), indent=1, ensure_ascii=False)
    print("yon dogrulugu (test fotograflari, oracle'a gore):", J["test_dogruluk"], flush=True)

    def img(i, r, how):
        im = np.asarray(X[i])
        k = {"ham": 0, "oracle_dik": K[(r["source"], r["key"])][0], "otomatik_dik": K[(r["source"], r["key"])][1]}[how]
        return np.ascontiguousarray(np.rot90(im, k))

    # 3) Q3 modelleri
    runs = sorted(glob.glob(os.path.join(a.runs, "C*", "seed*", "en_iyi_model.pt")))
    assert runs, "model bulunamadi: " + a.runs
    for mpath in runs:
        name = f"{mpath.split(os.sep)[-3]}_{mpath.split(os.sep)[-2]}"; outp = os.path.join(a.cikti, "parca", name + ".csv")
        if os.path.exists(outp): continue
        m = build_model(pretrained=False); m.load_state_dict(torch.load(mpath, map_location="cpu")); m = m.to(dev).eval()
        res = []
        for how in ("ham", "oracle_dik", "otomatik_dik"):
            for s in range(0, len(items), a.batch):
                B = items[s:s + a.batch]
                x = np.stack([(np.repeat((img(i, r, how).astype(np.float32) / 255)[None], 3, 0) - MEAN[:, None, None]) / STD[:, None, None] for i, r in B])
                with torch.no_grad(), torch.autocast(dev.type, enabled=amp):
                    p = torch.sigmoid(m(torch.from_numpy(x.astype(np.float32)).to(dev)).float()).cpu().numpy()
                res += [dict(model=name, source=r["source"], key=r["key"], patient=r["patient"], goruntu=how,
                             **{f"p_{f}": f"{v:.6f}" for f, v in zip(F, pp)}) for (i, r), pp in zip(B, p)]
        # tutarlilik: ham tahminler kayitli tahminlerle ayni olmali
        saved = {(r["source"], r["key"]): [float(r["p_" + f]) for f in F]
                 for r in csv.DictReader(open(os.path.join(os.path.dirname(mpath), "tahminler_test.csv"), encoding="utf-8"))}
        d = np.array([np.abs(np.array([float(q["p_" + f]) for f in F]) - saved[(q["source"], q["key"])]).max() for q in res if q["goruntu"] == "ham"])
        print(f"  {name}: ham tutarlilik max |fark| = {d.max():.4f}, ortalama {d.mean():.5f}", flush=True)
        assert d.max() < 0.02, f"{name}: ham tahminler kayitli tahminlerle uyusmuyor"
        with open(outp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)

    # 4) TorchXRayVision
    if a.txrv:
        import torchxrayvision as xrv
        XRV = {"Pleural Effusion": "Effusion"}
        for wname in ("densenet121-res224-nih", "densenet121-res224-pc", "densenet121-res224-mimic_nb"):
            name = "txrv_" + wname.split("-")[-1]; outp = os.path.join(a.cikti, "parca", name + ".csv")
            if os.path.exists(outp): continue
            m = xrv.models.DenseNet(weights=wname).to(dev).eval(); cols = [m.pathologies.index(XRV.get(f, f)) for f in F]
            res = []
            for how in ("ham", "oracle_dik", "otomatik_dik"):
                for s in range(0, len(items), a.batch):
                    B = items[s:s + a.batch]
                    x = np.stack([cv2.resize(xrv.datasets.normalize(img(i, r, how).astype(np.float32), 255), (224, 224), interpolation=cv2.INTER_AREA) for i, r in B])[:, None]
                    with torch.no_grad(): p = m(torch.from_numpy(x).to(dev)).cpu().numpy()[:, cols]
                    res += [dict(model=name, source=r["source"], key=r["key"], patient=r["patient"], goruntu=how,
                                 **{f"p_{f}": f"{v:.6f}" for f, v in zip(F, pp)}) for (i, r), pp in zip(B, p)]
            with open(outp, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
            print("  " + name + ": bitti", flush=True)

    # 5) birlestir
    parts = sorted(glob.glob(os.path.join(a.cikti, "parca", "*.csv")))
    with open(os.path.join(a.cikti, "yon_tahminler.csv"), "w", newline="", encoding="utf-8") as fo:
        w = None
        for p in parts:
            for r in csv.DictReader(open(p, encoding="utf-8")):
                if w is None: w = csv.DictWriter(fo, fieldnames=list(r)); w.writeheader()
                w.writerow(r)
    print(f"Bitti: {len(parts)} model -> {os.path.join(a.cikti, 'yon_tahminler.csv')}")


if __name__ == "__main__":
    main()

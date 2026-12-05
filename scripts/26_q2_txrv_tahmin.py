"""
26_q2_txrv_tahmin.py - Q2: CheXpert'i HIC gormemis TorchXRayVision modelleriyle (nih, pc, mimic_nb) ayni rontgenin
dijital hali, ham telefon fotografi ve dijitale hizalanmis telefon fotografi uzerinde tahmin uretir.

Calistirma (Colab, GPU onerilir; CPU'da da calisir):
  python 26_q2_txrv_tahmin.py --veri /content/veri --homografi olcum_test_homografi_320.npz --cikti q2_txrv_tahminler.csv
Girdi: paketteki test_x.npy + test.csv (320x320, gri, INTER_AREA), 22_hizalama_olcum.py homografileri (foto 320 -> dijital 320).
On isleme (TorchXRayVision standardi): [0,255] -> [-1024,1024] (xrv.datasets.normalize), 320 -> 224 INTER_AREA.
Hizali foto: foto, homografi ile dijital cerceveye donusturulur; foto disinda kalan alan 0 (siyah). Hizalama kabul
kurali (inlier >= 40, NCC >= 0.75) analiz asamasinda (27) uygulanir; burada homografisi olan her foto islenir.
Cikti: her satir = (kaynak, anahtar, goruntu, model) ve 5 bulgunun olasiligi. Etiketler 27'de test.csv'den okunur.
Kurallar (protokol): yalnizca densenet121-res224-nih, -pc, -mimic_nb; -chex ve -all KULLANILMAZ (CheXpert'i gorduler).
"""
import argparse, csv, os, time
import numpy as np, cv2, torch
import torchxrayvision as xrv

F = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
XRV = {"Pleural Effusion": "Effusion"}
MODELS = ["densenet121-res224-nih", "densenet121-res224-pc", "densenet121-res224-mimic_nb"]
PHONES = {"nokia": "digital_train", "iphone": "digital_train", "oneplus": "digital_valid"}


def prep(img):
    x = xrv.datasets.normalize(img.astype(np.float32), 255)
    return cv2.resize(x, (224, 224), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True); ap.add_argument("--homografi", required=True)
    ap.add_argument("--cikti", required=True); ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    assert not any(m.endswith(("chex", "all")) for m in MODELS)
    R = list(csv.DictReader(open(os.path.join(a.veri, "test.csv"), encoding="utf-8")))
    X = np.load(os.path.join(a.veri, "test_x.npy"), mmap_mode="r")
    H = dict(np.load(a.homografi))
    idx = {(r["source"], r["key"]): i for i, r in enumerate(R)}
    items = []   # (source, key, patient, goruntu, image)
    for i, r in enumerate(R):
        if r["source"] not in PHONES: continue
        dk = (PHONES[r["source"]], r["key"])
        if dk not in idx: continue
        items.append((r["source"], r["key"], r["patient"], "dijital", idx[dk]))
        items.append((r["source"], r["key"], r["patient"], "foto_ham", i))
        hk = f"{r['source']}|{r['key']}"
        if hk in H: items.append((r["source"], r["key"], r["patient"], "foto_hizali", (i, H[hk])))
    print(f"{len(items)} goruntu (dijital + ham + hizali), {sum(1 for t in items if t[3] == 'foto_hizali')} hizali")

    def image(t):
        if t[3] == "foto_hizali":
            i, h = t[4]; return cv2.warpPerspective(np.asarray(X[i]), h, (320, 320), flags=cv2.INTER_LINEAR, borderValue=0)
        return np.asarray(X[t[4]])

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = []; t0 = time.time()
    for w in MODELS:
        m = xrv.models.DenseNet(weights=w).to(dev).eval()
        cols = [m.pathologies.index(XRV.get(f, f)) for f in F]
        for s in range(0, len(items), a.batch):
            B = items[s:s + a.batch]
            x = torch.from_numpy(np.stack([prep(image(t)) for t in B])[:, None]).to(dev)
            with torch.no_grad(): p = m(x).cpu().numpy()[:, cols]
            for t, pp in zip(B, p):
                out.append(dict(source=t[0], key=t[1], patient=t[2], goruntu=t[3], model=w.split("-")[-1],
                                **{f"p_{f}": f"{v:.6f}" for f, v in zip(F, pp)}))
        print(f"  {w}: bitti ({time.time() - t0:.0f} s)", flush=True)
        del m
    with open(a.cikti, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0])); wr.writeheader(); wr.writerows(out)
    print("Yazildi:", a.cikti, len(out), "satir")


if __name__ == "__main__":
    main()

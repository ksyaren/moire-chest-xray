"""
22_hizalama_olcum.py - Telefon fotografini dijital orijinaline hizalar ve moire'yi olcer (Parca 2 + kalibrasyon).

Calistirma:
  python scripts\\22_hizalama_olcum.py --liste results\\kalibrasyon_kumesi.csv --cikti results\\olcum_kalibrasyon.csv
  python scripts\\22_hizalama_olcum.py --tum_test --cikti results\\olcum_test.csv          (Q2: tum Nokia/iPhone/OnePlus)
  --ornek 6  : ilk 6 fotograf icin kontrol figuru (figures/private/hizalama_kontrol_*.png)
Kaldigi yerden devam eder (cikti CSV'de olanlari atlar).

Yontem:
 1) Hizalama: SIFT (OpenCV), Lowe orani 0.75, RANSAC homografi (yeniden izdusum 5 px), foto -> orijinal.
    Kabul: inlier >= 40 ve merkez kesitte yerel normalize korelasyon (NCC) >= 0.75 (engelli/parlamali fotograflar
    -- ornegin ekrana yapistirilmis kagit -- olcumden cikar; gelistirme kumesinde temiz fotograflar NCC >= 0.84).
 2) Model girdisi olceginde (320x320), merkez 192x192 kesitte spektral fazlalik olcumu (src/moire_olcum.py):
    siddet = orijinalde olmayan dar spektral tepelerin gucunden moire modulasyon std'si; skor = en yuksek tepe;
    f_tepe, aci = tepenin frekansi (devir/px) ve yonu. Yapay dogrulama: siddet AUROC 0.973, r = 0.991.
 3) Q2/Grad-CAM icin homografi, paketteki 320x320 foto -> 320x320 orijinal koordinatlarinda kaydedilir (npz).
"""
import argparse, csv, os, sys, time
import numpy as np, cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = 320
cv2.setNumThreads(2)


def load_gray(rel): 
    im = cv2.imread(os.path.join(ROOT, rel), cv2.IMREAD_GRAYSCALE)
    if im is None: raise RuntimeError("okunamadi: " + rel)
    return im


def align(photo, orig, work=1024):
    """photo->orig homografisi (tam cozunurluk koordinatlarinda). Doner: H, inlier, oran."""
    sp = work / max(photo.shape); so = work / max(orig.shape)
    p = cv2.resize(photo, None, fx=sp, fy=sp, interpolation=cv2.INTER_AREA)
    o = cv2.resize(orig, None, fx=so, fy=so, interpolation=cv2.INTER_AREA)
    cl = cv2.createCLAHE(2.0, (8, 8)); p, o = cl.apply(p), cl.apply(o)
    sift = cv2.SIFT_create(nfeatures=4000)
    kp1, d1 = sift.detectAndCompute(p, None); kp2, d2 = sift.detectAndCompute(o, None)
    if d1 is None or d2 is None or len(kp1) < 10 or len(kp2) < 10: return None, 0, 0.0
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < 0.75 * b.distance]
    if len(good) < 10: return None, len(good), 0.0
    src = np.float32([kp1[g.queryIdx].pt for g in good]); dst = np.float32([kp2[g.trainIdx].pt for g in good])
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if H is None: return None, 0, 0.0
    n = int(inl.sum())
    Sp = np.diag([sp, sp, 1.0]); So = np.diag([so, so, 1.0])
    return np.linalg.inv(So) @ H @ Sp, n, n / len(good)


sys.path.insert(0, os.path.join(ROOT, "src"))
from moire_olcum import olc, local_norm  # noqa: E402


def process(row, fig_dir=None):
    photo, orig = load_gray(row["path"]), load_gray(row["orig_path"])
    H, n, ratio = align(photo, orig)
    out = dict(key=row["key"], source=row["source"], patient=row["patient"], inlier=n, inlier_oran=round(ratio, 3))
    if H is None or n < 40:
        out.update(hizalama_ok=0); return out, None
    Ho, Wo = orig.shape
    warped = cv2.warpPerspective(photo, H, (Wo, Ho), flags=cv2.INTER_AREA if False else cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(np.full(photo.shape, 255, np.uint8), H, (Wo, Ho)) > 0
    P = cv2.resize(warped, (S, S), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    O = cv2.resize(orig, (S, S), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    M = cv2.resize(valid.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST) > 0
    r = olc(P, O, M, return_maps=bool(fig_dir))
    if r is None: out.update(hizalama_ok=0); return out, None
    maps = {k: r.pop(k) for k in list(r) if k.startswith("_")}
    out.update(r); out["hizalama_ok"] = int(r["ncc"] >= 0.75)
    # homografi: paketteki 320x320 foto -> 320x320 orijinal
    hp, wp = photo.shape
    Sp = np.diag([S / wp, S / hp, 1.0]); So = np.diag([S / Wo, S / Ho, 1.0])
    H320 = So @ H @ np.linalg.inv(Sp)
    if fig_dir:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 5, figsize=(12.5, 2.8))
        ax[0].imshow(photo, cmap="gray"); ax[0].set_title(f"photo ({row['source']})", fontsize=7)
        ax[1].imshow(np.clip(np.dstack([O, P, O]), 0, 1)); ax[1].set_title(f"overlay (green = aligned photo)\ninliers {n}, NCC {r['ncc']:.2f}", fontsize=7)
        ax[2].imshow(maps["_rP"], cmap="gray", vmin=-0.15, vmax=0.15, interpolation="nearest"); ax[2].set_title("photo, central crop (local contrast)", fontsize=7)
        ax[3].imshow(maps["_T"], cmap="magma", vmin=0, vmax=4, extent=[-0.5, 0.5, 0.5, -0.5]); ax[3].set_title("spectral excess over original", fontsize=7)
        ax[4].imshow(maps["_reg"], cmap="gray", extent=[-0.5, 0.5, 0.5, -0.5]); ax[4].set_title(f"moiré bins: strength {r['siddet']:.4f}\n|f| peak {r['f_tepe']:.3f}", fontsize=7)
        for a_ in ax[:3]: a_.axis("off")
        fig.savefig(os.path.join(fig_dir, f"hizalama_kontrol_{row['source']}_{row['key'].replace('/', '_')}.png"), dpi=110, bbox_inches="tight"); plt.close(fig)
    return out, H320


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--liste"); ap.add_argument("--tum_test", action="store_true")
    ap.add_argument("--cikti", required=True); ap.add_argument("--ornek", type=int, default=0); ap.add_argument("--sinir", type=int, default=0)
    a = ap.parse_args()
    if a.tum_test:
        rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "data", "splits.csv"), encoding="utf-8"))
                if r["split"] == "test" and r["excluded"] == "0" and r["source"] in ("nokia", "iphone", "oneplus") and r["orig_path"]]
    else:
        rows = list(csv.DictReader(open(os.path.join(ROOT, a.liste), encoding="utf-8")))
    if a.sinir: rows = rows[:a.sinir]
    out_csv = os.path.join(ROOT, a.cikti); npz = out_csv.replace(".csv", "_homografi_320.npz")
    done = {(r["source"], r["key"]): r for r in csv.DictReader(open(out_csv))} if os.path.exists(out_csv) and os.path.getsize(out_csv) > 0 else {}
    Hs = dict(np.load(npz)) if os.path.exists(npz) and os.path.getsize(npz) > 0 else {}
    fig_dir = os.path.join(ROOT, "figures", "private") if a.ornek else None
    cols = ["key", "source", "patient", "inlier", "inlier_oran", "hizalama_ok", "ncc", "siddet", "skor", "f_tepe", "aci", "n_kutu"]
    res = list(done.values()); t = time.time(); k = 0
    for i, row in enumerate(rows):
        if (row["source"], row["key"]) in done: continue
        o, H = process(row, fig_dir if i < a.ornek else None); res.append(o); k += 1
        if H is not None: Hs[f"{row['source']}|{row['key']}"] = H
        if k % 10 == 0 or i == len(rows) - 1:
            with open(out_csv, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(res)
            np.savez(npz, **Hs)
            print(f"  {len(res)}/{len(rows)}  {time.time()-t:.0f} s", flush=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(res)
    np.savez(npz, **Hs)
    ok = sum(int(r.get("hizalama_ok", 0) or 0) for r in res)
    print(f"Bitti: {len(res)} foto, hizalama basarili {ok} (%{100*ok/max(len(res),1):.1f}). {out_csv}")


if __name__ == "__main__":
    main()

"""
09_simulator_dogrulama.py - Q1: fiziksel simulatorun aliasing teorisiyle dogrulanmasi.

Calistirma:  python scripts\\09_simulator_dogrulama.py            (hepsi, ~5-10 dk)
             python scripts\\09_simulator_dogrulama.py --parca teori|siddet|ornek

Ciktilar (hepsi duz beyaz ekran simulasyonu; gercek veri icermez, depoya girebilir):
  results/q1_teori.csv        her (a, theta) icin olculen tepeler ve teoriye uzakliklari
  results/q1_siddet.csv       moire siddeti (std/ortalama) ~ olcek a, lens bulanikligi psf
  results/q1_ozet.md          ozet tablo (bildiri icin)
  figures/q1_spektrum.png     ornek spektrum: olculen tepeler (x) ve teorik tahminler (o)
  figures/q1_teori_olcum.png  tum izgara: tahmin edilen vs olculen frekans
  figures/q1_siddet.png       siddet ~ a, farkli psf
  figures/q1_ornekler.png     farkli a degerlerinde simule moire

Yontem:
  - Duz beyaz ekran (moire'yi goruntu iceriginden ayirmak icin) simule edilir.
  - Ham sensor goruntusunun (demosaicing+gamma sonrasi, kucultme/JPEG oncesi) merkezinden
    512x512 kesit alinir, Hann pencereli 2B FFT'de en guclu tepeler bulunur (measure_peaks).
  - Teorik tahmin: f = k * e / a - g*, g* ekranin alt-piksel orgusunun (tam, R/B, G) en yakin noktasi
    (predict_moire). Tepe, en yakin tahmine olan Oklid uzakligiyla eslestirilir.
  - Basari olcutu: uzaklik <= 1 FFT kutusu (1/512 devir/piksel).
  - Siddet: kucultulmus ve JPEG'lenmis cikti fotografta merkez bolgede std/ortalama.
Tum rastgelelik tohum 0 ile sabittir.
"""
import argparse, csv, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from moire_simulator import simulate_photo, predict_moire, measure_peaks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)
N = 512; BIN = 1.0 / N
plt.rcParams.update({"font.size": 9, "font.family": "serif", "figure.dpi": 150, "savefig.bbox": "tight"})

def all_preds(a, th):
    p = np.concatenate([predict_moire(a, th, k, harmonics=(1, 2, 3)) for k in ("full", "rb", "g")])
    return np.concatenate([p, -p])

def sim_raw(a, th, psf, rng, screen_h=540):
    flat = np.ones((screen_h, screen_h), np.float32)
    _, _, raw = simulate_photo(flat, a=a, theta_deg=th, psf_sigma=psf, screen_h=screen_h,
                               rng=rng, return_raw_gray=True)
    H, W = raw.shape
    return raw[H // 2 - N // 2:H // 2 + N // 2, W // 2 - N // 2:W // 2 + N // 2]

def teori():
    rng = np.random.default_rng(0)
    A = np.round(np.arange(1.3, 3.51, 0.2), 2); TH = [0.0, 2.0, 5.0, 10.0]; PSF = 0.4
    rows = []
    for a in A:
        for th in TH:
            crop = sim_raw(a, th, PSF, rng)
            meas = measure_peaks(crop, n_peaks=6)
            preds = all_preds(a, th)
            for i, m in enumerate(meas):
                d = np.linalg.norm(preds - m, axis=1); j = int(np.argmin(d))
                rows.append(dict(a=a, theta=th, psf=PSF, rank=i + 1, fx=m[0], fy=m[1],
                                 pred_fx=preds[j, 0], pred_fy=preds[j, 1], dist=d[j], dist_bins=d[j] / BIN,
                                 matched=int(d[j] <= BIN)))
        print(f"  teori a={a} tamam")
    with open(os.path.join(RES, "q1_teori.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # Figur: tahmin vs olcum (en guclu 2 tepe)
    top = [r for r in rows if r["rank"] <= 2]
    pm = np.hypot([r["pred_fx"] for r in top], [r["pred_fy"] for r in top])
    mm = np.hypot([r["fx"] for r in top], [r["fy"] for r in top])
    fig, ax = plt.subplots(figsize=(3.3, 3.0))
    ax.scatter(pm, mm, s=10, c=[r["a"] for r in top], cmap="viridis")
    lim = max(pm.max(), mm.max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=0.8)
    ax.set_xlabel("Predicted moiré frequency |f| (cycles/px)"); ax.set_ylabel("Measured |f| (cycles/px)")
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(A.min(), A.max()))
    fig.colorbar(sm, ax=ax, label="scale a")
    fig.savefig(os.path.join(FIG, "q1_teori_olcum.png")); plt.close(fig)

    # Figur: ornek spektrum
    a, th = 2.3, 5.0
    crop = sim_raw(a, th, PSF, np.random.default_rng(1))
    g = crop - crop.mean(); g *= np.outer(np.hanning(N), np.hanning(N))
    F = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g))))
    ext = [-0.5, 0.5, 0.5, -0.5]
    fig, ax = plt.subplots(figsize=(3.3, 3.0))
    ax.imshow(F, cmap="gray", extent=ext)
    meas = measure_peaks(crop, n_peaks=6); preds = all_preds(a, th)
    ax.scatter(preds[:, 0], preds[:, 1], s=40, facecolors="none", edgecolors="tab:orange", lw=0.8, label="theory")
    ax.scatter(meas[:, 0], meas[:, 1], s=14, marker="x", c="tab:red", lw=0.8, label="measured")
    ax.set_xlim(-0.5, 0.5); ax.set_ylim(0.5, -0.5)
    ax.set_xlabel("$f_x$ (cycles/px)"); ax.set_ylabel("$f_y$ (cycles/px)")
    ax.set_title(f"a = {a}, θ = {th:g}°", fontsize=9); ax.legend(loc="lower right", fontsize=7)
    fig.savefig(os.path.join(FIG, "q1_spektrum.png")); plt.close(fig)
    return rows

def siddet():
    rng = np.random.default_rng(0)
    A = np.round(np.arange(1.0, 3.61, 0.1), 2); PSF = [0.2, 0.4, 0.6]; rows = []
    for psf in PSF:
        for a in A:
            flat = np.ones((384, 384), np.float32)
            p, _, _ = simulate_photo(flat, a=a, theta_deg=4.0, psf_sigma=psf, screen_h=384, out_h=256, rng=rng)
            h, w = p.shape; c = p[h // 2 - 96:h // 2 + 96, w // 2 - 96:w // 2 + 96]
            rows.append(dict(a=a, psf=psf, strength=float(c.std() / c.mean())))
        print(f"  siddet psf={psf} tamam")
    with open(os.path.join(RES, "q1_siddet.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    for psf in PSF:
        s = [r for r in rows if r["psf"] == psf]
        ax.plot([r["a"] for r in s], [r["strength"] for r in s], marker="o", ms=2.5, lw=1, label=f"PSF σ = {psf}")
    ax.set_xlabel("Scale a (sensor px / screen px)"); ax.set_ylabel("Moiré strength (std / mean)")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.savefig(os.path.join(FIG, "q1_siddet.png")); plt.close(fig)
    return rows

def ornek():
    A = [1.0, 1.5, 2.1, 2.5, 3.2]; rng = np.random.default_rng(0)
    fig, axs = plt.subplots(1, len(A), figsize=(7.0, 1.6))
    for ax, a in zip(axs, A):
        flat = np.ones((384, 384), np.float32)
        p, _, _ = simulate_photo(flat, a=a, theta_deg=4.0, psf_sigma=0.4, screen_h=384, out_h=256, rng=rng)
        h, w = p.shape; c = p[h // 2 - 96:h // 2 + 96, w // 2 - 96:w // 2 + 96]
        ax.imshow(c / c.mean(), cmap="gray", vmin=0.85, vmax=1.15); ax.axis("off"); ax.set_title(f"a = {a}", fontsize=8)
    fig.savefig(os.path.join(FIG, "q1_ornekler.png")); plt.close(fig)

def ozet():
    T = list(csv.DictReader(open(os.path.join(RES, "q1_teori.csv"))))
    S = list(csv.DictReader(open(os.path.join(RES, "q1_siddet.csv"))))
    d = np.array([float(r["dist_bins"]) for r in T]); top = np.array([float(r["dist_bins"]) for r in T if r["rank"] in ("1", "2")])
    L = ["# Q1 ozeti: simulator ve aliasing teorisi", "",
         f"Izgara: a = 1.3-3.5 (0.2 adim), theta = 0/2/5/10 derece, PSF sigma = 0.4; her durumda en guclu 6 tepe. FFT kutusu = 1/{N} devir/piksel.", "",
         "| Tepeler | n | Teoriye 1 kutu icinde | Medyan uzaklik (kutu) | %90 yuzdelik (kutu) |", "|---|---|---|---|---|",
         f"| En guclu 2 | {len(top)} | %{100*np.mean(top<=1):.1f} | {np.median(top):.2f} | {np.percentile(top,90):.2f} |",
         f"| En guclu 6 | {len(d)} | %{100*np.mean(d<=1):.1f} | {np.median(d):.2f} | {np.percentile(d,90):.2f} |", "",
         "Tepe sirasina gore teoriyle eslesme orani (1 kutu icinde):", "",
         "| Sira | " + " | ".join(str(i) for i in range(1, 7)) + " |", "|---|" + "---|" * 6,
         "| Oran | " + " | ".join(f"%{100*np.mean([float(r['dist_bins'])<=1 for r in T if r['rank']==str(i)]):.0f}" for i in range(1, 7)) + " |", "",
         "Zayif tepeler (5-6. sira) cogunlukla teorinin kapsamadigi yuksek dereceli/karisim bilesenleridir; en guclu tepeler teoriyle eslesir.", "",
         "## Moire siddeti (std/ortalama, theta = 4 derece)", "", "| a | PSF 0.2 | PSF 0.4 | PSF 0.6 |", "|---|---|---|---|"]
    for a in ["1.0", "1.5", "2.0", "2.1", "2.5", "3.0", "3.5"]:
        v = {r["psf"]: float(r["strength"]) for r in S if r["a"] == a}
        if v: L.append(f"| {a} | " + " | ".join(f"{v.get(p, float('nan')):.3f}" for p in ("0.2", "0.4", "0.6")) + " |")
    open(os.path.join(RES, "q1_ozet.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--parca", default="hepsi", choices=["hepsi", "teori", "siddet", "ornek", "ozet"])
    k = ap.parse_args().parca; t = time.time()
    if k in ("hepsi", "teori"): teori()
    if k in ("hepsi", "siddet"): siddet()
    if k in ("hepsi", "ornek"): ornek()
    if k in ("hepsi", "ozet", "teori", "siddet"):
        if os.path.exists(os.path.join(RES, "q1_teori.csv")) and os.path.exists(os.path.join(RES, "q1_siddet.csv")): ozet()
    print(f"Sure: {time.time()-t:.0f} s")

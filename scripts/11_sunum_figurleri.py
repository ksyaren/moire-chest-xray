"""
11_sunum_figurleri.py - Simulatorun calisma mantigini adim adim gosteren anlatim figurleri.
Gercek veri icermez (duz beyaz ekran). Cikti: figures/anlatim_*.png
Calistirma: python scripts\\11_sunum_figurleri.py
"""
import os, sys, numpy as np, cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from moire_simulator import simulate_photo, measure_peaks, predict_moire
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
FIG = os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "font.family": "serif", "savefig.bbox": "tight", "figure.dpi": 150})

# 1) 1B aliasing
x = np.linspace(0, 30, 3000); n = np.arange(0, 31)
f = 0.9
fig, ax = plt.subplots(figsize=(7, 2.2))
ax.plot(x, np.cos(2*np.pi*f*x), color="0.7", lw=0.8, label="screen pattern (0.9 cycles/px)")
ax.plot(n, np.cos(2*np.pi*f*n), "o", color="tab:red", ms=4, label="camera samples (1 per px)")
ax.plot(x, np.cos(2*np.pi*(f-1)*x), "--", color="tab:red", lw=1, label="what the photo shows (0.1 cycles/px = moiré)")
ax.set_xlabel("position (sensor pixels)"); ax.set_yticks([]); ax.legend(fontsize=7, loc="lower right", ncol=1)
ax.set_title("Aliasing: a fine pattern sampled too coarsely appears as a slow wave", fontsize=9)
fig.savefig(os.path.join(FIG, "anlatim_1_aliasing_1B.png")); plt.close(fig)

# 2) Ekran alt pikselleri + sensor ornekleme noktalari
fill, a, th = 0.8, 2.3, 5.0
S = 4; res = 300
yy, xx = np.mgrid[0:S*res, 0:S*res] / res
img = np.zeros(xx.shape + (3,))
fu, fv = xx % 1, yy % 1
lo, hi = (1-fill)/2, (1+fill)/2
for c in range(3):
    sub = fu*3 - c
    img[..., c] = ((sub >= lo) & (sub < hi) & (fv >= lo) & (fv < hi))
fig, axs = plt.subplots(1, 2, figsize=(7, 3.4))
axs[0].imshow(img, extent=[0, S, S, 0]); axs[0].set_title("(1) Screen: each pixel = R, G, B stripes", fontsize=9)
axs[0].set_xlabel("screen pixels")
axs[1].imshow(img, extent=[0, S, S, 0], alpha=0.55)
t = np.deg2rad(th); R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
cols = {0: "red", 1: "green", 2: "blue"}
for i in range(-2, int(S*a)+3):
    for j in range(-2, int(S*a)+3):
        p = R @ np.array([j+0.5, i+0.5]) / a
        if 0 <= p[0] <= S and 0 <= p[1] <= S:
            ch = 0 if (i % 2 == 0 and j % 2 == 0) else (2 if (i % 2 == 1 and j % 2 == 1) else 1)
            axs[1].plot(p[0], p[1], "o", ms=3.2, mfc=cols[ch], mec="k", mew=0.3)
axs[1].set_xlim(0, S); axs[1].set_ylim(S, 0)
axs[1].set_title(f"(2) Sensor samples (Bayer), a = {a}, θ = {th:g}°", fontsize=9); axs[1].set_xlabel("screen pixels")
fig.savefig(os.path.join(FIG, "anlatim_2_ekran_sensor.png")); plt.close(fig)

# 3) Boru hatti: bulaniklik etkisi + ham + son foto + FFT
flat = np.ones((540, 540), np.float32)
out = {}
for psf in (0.2, 0.6):
    p, _, raw = simulate_photo(flat, a=a, theta_deg=th, psf_sigma=psf, screen_h=540, out_h=360,
                               rng=np.random.default_rng(0), return_raw_gray=True)
    out[psf] = (p, raw)
p, raw = out[0.2]
H, W = raw.shape; rc = raw[H//2-256:H//2+256, W//2-256:W//2+256]
h, w = p.shape; pc = p[h//2-120:h//2+120, w//2-120:w//2+120]
g = rc - rc.mean(); g *= np.outer(np.hanning(512), np.hanning(512))
F = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g))))
fig, axs = plt.subplots(1, 4, figsize=(9.5, 2.7))
vm = (rc[:160,:160].min(), rc[:160,:160].max())
axs[0].imshow(rc[:160, :160], cmap="gray", vmin=vm[0], vmax=vm[1]); axs[0].set_title("(3) Sensor image (after\nblur, Bayer, demosaic)", fontsize=8)
pb = out[0.6][1]; Hb, Wb = pb.shape
axs[1].imshow(pb[Hb//2-256:Hb//2-96, Wb//2-256:Wb//2-96], cmap="gray", vmin=vm[0], vmax=vm[1]); axs[1].set_title("same, stronger lens blur\n(σ 0.6): moiré weaker\n(same gray scale)", fontsize=8)
axs[2].imshow(pc, cmap="gray"); axs[2].set_title("(4) Final photo (resized + JPEG):\nmoiré bands", fontsize=8)
axs[3].imshow(F, cmap="magma", extent=[-0.5, 0.5, 0.5, -0.5])
preds = np.concatenate([predict_moire(a, th, k) for k in ("full", "rb", "g")]); preds = np.concatenate([preds, -preds])
axs[3].scatter(preds[:, 0], preds[:, 1], s=30, facecolors="none", edgecolors="cyan", lw=0.7)
axs[3].set_title("(5) 2D Fourier spectrum: peaks\n= moiré, ○ = theory", fontsize=8)
for ax in axs[:3]: ax.axis("off")
axs[3].set_xlabel("$f_x$ (cycles/px)"); axs[3].yaxis.tick_right()
fig.subplots_adjust(wspace=0.15)
fig.savefig(os.path.join(FIG, "anlatim_3_boru_hatti.png")); plt.close(fig)

# 4) Fourier: bir desen ve spektrumu (sezgi)
N = 256; yy, xx = np.mgrid[0:N, 0:N]
pats = {"horizontal waves": np.cos(2*np.pi*0.05*yy),
        "tilted waves": np.cos(2*np.pi*(0.06*xx + 0.03*yy)),
        "two waves together": np.cos(2*np.pi*0.05*yy) + np.cos(2*np.pi*(0.12*xx - 0.04*yy))}
fig, axs = plt.subplots(2, 3, figsize=(7, 4.4))
for k, (name, pat) in enumerate(pats.items()):
    axs[0, k].imshow(pat, cmap="gray"); axs[0, k].set_title(name, fontsize=8); axs[0, k].axis("off")
    Fp = np.abs(np.fft.fftshift(np.fft.fft2(pat * np.outer(np.hanning(N), np.hanning(N)))))
    axs[1, k].imshow(np.log1p(Fp), cmap="magma", extent=[-0.5, 0.5, 0.5, -0.5]); axs[1, k].set_xlim(-0.2, 0.2); axs[1, k].set_ylim(0.2, -0.2)
    axs[1, k].set_xlabel("$f_x$", fontsize=7); axs[1, k].tick_params(labelsize=6)
axs[1, 0].set_ylabel("Fourier spectrum")
fig.suptitle("Fourier transform: each repeating pattern becomes a pair of bright points", fontsize=9)
fig.savefig(os.path.join(FIG, "anlatim_4_fourier_sezgi.png")); plt.close(fig)
print("ok")

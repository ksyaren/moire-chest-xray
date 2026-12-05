"""
12_simulator_ornek_rontgen.py - Simulatorun gercek bir rontgen uzerindeki ciktisi, ayni rontgenin
gercek telefon fotografiyla yan yana (bildiri Sekil: "simulated vs real").
GERCEK VERI ICERIR -> figures/private/ altina yazar (depoya girmez).
Calistirma: python scripts\\12_simulator_ornek_rontgen.py [--anahtar patient00205/study1/view1_frontal] [--a 2.2]
"""
import argparse, os, sys, numpy as np, cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from moire_simulator import simulate_photo
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "font.family": "serif", "savefig.bbox": "tight", "figure.dpi": 200})
ap = argparse.ArgumentParser()
ap.add_argument("--anahtar", default="patient00205/study1/view1_frontal")
ap.add_argument("--telefon", default="iphone"); ap.add_argument("--a", type=float, default=2.2)
ap.add_argument("--theta", type=float, default=3.0); ap.add_argument("--psf", type=float, default=0.3)
A = ap.parse_args()
orig = cv2.imread(os.path.join(ROOT, "data/chexpert/eslesik/train", A.anahtar + ".png"), 0).astype(np.float32) / 255
real = cv2.imread(os.path.join(ROOT, "data/chexphoto/small/train/natural", A.telefon, A.anahtar + ".jpg"), 0).astype(np.float32) / 255
sim, _, _ = simulate_photo(orig, a=A.a, theta_deg=A.theta, psf_sigma=A.psf, screen_h=800, out_h=900,
                           tilt=0.01, rng=np.random.default_rng(0))
def zoom(im, fy=0.45, fx=0.30, s=0.16):
    h, w = im.shape; z = int(min(h, w) * s); y, x = int(h * fy), int(w * fx)
    return im[y:y + z, x:x + z]
fig, axs = plt.subplots(2, 3, figsize=(7.0, 5.2), gridspec_kw=dict(height_ratios=[1.4, 1]))
for k, (im, t) in enumerate([(orig, "Digital original (CheXpert)"),
                             (sim, f"Simulated photo (a={A.a}, θ={A.theta:g}°, σ={A.psf})"),
                             (real, f"Real phone photo (CheXphoto, {A.telefon})")]):
    axs[0, k].imshow(im, cmap="gray"); axs[0, k].set_title(t, fontsize=7.5); axs[0, k].axis("off")
    axs[1, k].imshow(zoom(im), cmap="gray", interpolation="nearest"); axs[1, k].set_title("zoomed crop", fontsize=7); axs[1, k].axis("off")
os.makedirs(os.path.join(ROOT, "figures", "private"), exist_ok=True)
out = os.path.join(ROOT, "figures", "private", "q1_simule_vs_gercek.png")
fig.savefig(out); print(out)

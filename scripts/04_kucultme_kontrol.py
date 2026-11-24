"""Küçültmenin modeli etkileyip etkilemediğini sayıyla kontrol eder.

Her fotoğraf için iki yoldan 320 piksellik model girdisi üretir:
  A) orijinal (4000 px) -> 320 px
  B) orijinal -> 1536 px -> JPEG q92 -> 320 px   (bizim sakladığımız kopyadan)
ve ikisi arasındaki farkı ölçer. İsteğe bağlı: torchxrayvision kuruluysa model
olasılıklarındaki farkı da hesaplar.

Kullanım:
    python scripts/04_kucultme_kontrol.py --n 30
"""
import argparse
import random

import cv2
import numpy as np
import redivis

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=30)
p.add_argument("--model_boyut", type=int, default=320)
args = p.parse_args()

table = redivis.organization("AIMI").dataset("chexphoto").table("train")
files = [f for f in table.list_files() if f.path.as_posix().startswith("natural/nokia")]
random.seed(1)
files = random.sample(files, args.n)


def model_girdisi(gri, s):
    h, w = gri.shape
    k = s / min(h, w)
    return cv2.resize(gri, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)[:s, :s]


try:
    import torch
    import torchxrayvision as xrv
    model = xrv.models.DenseNet(weights="densenet121-res224-nih").eval()
except Exception:  # noqa: BLE001
    model = None


def olasilik(g):
    x = cv2.resize(g, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32)
    x = xrv.datasets.normalize(x, 255)[None, None]
    with torch.no_grad():
        return model(torch.from_numpy(x)).numpy()[0]


farklar, psnrs, pfark = [], [], []
for i, f in enumerate(files):
    img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
    A = model_girdisi(img, args.model_boyut).astype(np.float32)
    s = 1536 / max(img.shape)
    k = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    k = cv2.imdecode(cv2.imencode(".jpg", k, [cv2.IMWRITE_JPEG_QUALITY, 92])[1], cv2.IMREAD_GRAYSCALE)
    B = model_girdisi(k, args.model_boyut).astype(np.float32)
    d = np.abs(A - B)
    psnr = 10 * np.log10(255**2 / max(np.mean((A - B) ** 2), 1e-9))
    farklar.append(d.mean()); psnrs.append(psnr)
    satir = f"[{i + 1}/{args.n}] ort. fark {d.mean():.3f} / 255, maks {d.max():.0f}, PSNR {psnr:.1f} dB"
    if model is not None:
        pa, pb = olasilik(A), olasilik(B)
        pfark.append(np.nanmax(np.abs(pa - pb)))
        satir += f", model olasılık farkı maks {pfark[-1]:.4f}"
    print(satir)

print(f"\nÖZET: ortalama piksel farkı {np.mean(farklar):.3f}/255, ortalama PSNR {np.mean(psnrs):.1f} dB")
if pfark:
    print(f"model olasılıklarındaki en büyük fark: {np.max(pfark):.4f} (0-1 ölçeğinde)")
print("Referans: 40 dB üstü gözle ayırt edilemez kabul edilir.")

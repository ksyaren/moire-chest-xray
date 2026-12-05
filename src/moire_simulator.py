"""
moire_simulator.py  -  Telefonla monitörden çekilmiş röntgen fotoğrafı için fiziksel moiré simülatörü.

İçerik:
  subpixel_coefs   : monitör alt piksel deseninin Fourier katsayıları
  simulate_photo   : dijital röntgen -> simüle telefon fotoğrafı (ekran, geometri, lens, Bayer, ISP, JPEG)
  lattice_points, predict_moire : aliasing teorisiyle moiré frekansı tahmini
  measure_peaks    : FFT'de moiré tepelerini bulma
  screen_radiance, reference_raw : kaba kuvvet (Monte Carlo) referans; simülatörü doğrulamak için

Kullanım örneği en altta (python moire_simulator.py).
"""
import numpy as np, cv2

def subpixel_coefs(c, fill, n=4):
    """Fourier coefficients of the periodic subpixel mask of channel c (period = 1 screen px).
    Horizontal: stripe of width fill/3 centred at (c+0.5)/3. Vertical: band of width fill centred at 0.5."""
    k = np.arange(-n, n + 1)
    ck = (fill / 3) * np.sinc(k * fill / 3) * np.exp(-2j * np.pi * k * (c + 0.5) / 3)
    dl = fill * np.sinc(k * fill) * np.exp(-2j * np.pi * k * 0.5)
    return k, ck, dl

def simulate_photo(img, a=2.0, theta_deg=2.0, tilt=0.0, fill=0.8, screen_h=1080,
                   psf_sigma=0.7, n_harm=4, read_noise=0.005, full_well=2000,
                   jpeg_q=85, out_h=512, rng=None, return_raw_gray=False, chunk=1_000_000):
    rng = np.random.default_rng() if rng is None else rng
    s = screen_h / img.shape[0]
    img_s = cv2.resize(img.astype(np.float32), None, fx=s, fy=s,
                       interpolation=cv2.INTER_CUBIC).clip(0, 1)
    Hs, Ws = img_s.shape
    Hc, Wc = int(Hs * a * 1.1), int(Ws * a * 1.1)
    th = np.deg2rad(theta_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    scr = np.float32([[0, 0], [Ws, 0], [Ws, Hs], [0, Hs]])
    sen = (scr - [Ws / 2, Hs / 2]) * a @ R.T + [Wc / 2, Hc / 2]
    sen += rng.uniform(-tilt, tilt, sen.shape) * a * Ws
    Hm = cv2.getPerspectiveTransform(sen.astype(np.float32), scr)
    # sensor pixel centres -> screen coords
    ys, xs = np.mgrid[0:Hc, 0:Wc].astype(np.float32)
    X, Y = xs + 0.5, ys + 0.5
    w = Hm[2, 0] * X + Hm[2, 1] * Y + Hm[2, 2]
    u = (Hm[0, 0] * X + Hm[0, 1] * Y + Hm[0, 2]) / w
    v = (Hm[1, 0] * X + Hm[1, 1] * Y + Hm[1, 2]) / w
    # local Jacobian d(u,v)/d(x,y) at the sensor centre (global approximation)
    def h(x, y):
        q = Hm @ np.array([x, y, 1.0]); return q[:2] / q[2]
    cx, cy = Wc / 2, Hc / 2
    J = np.stack([h(cx + 1, cy) - h(cx - 1, cy), h(cx, cy + 1) - h(cx, cy - 1)], 1) / 2
    # image brightness (light) at (u,v), 0 outside the screen (pixel i covers [i, i+1))
    base = cv2.remap(img_s ** 2.2, (u - 0.5).astype(np.float32), (v - 0.5).astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    chan = np.ones((Hc, Wc), np.int8); chan[0::2, 0::2] = 0; chan[1::2, 1::2] = 2
    raw = np.zeros((Hc, Wc), np.float32)
    uf, vf, bf, rf = u.ravel(), v.ravel(), base.ravel(), raw.ravel()
    for c in range(3):
        idx_all = np.flatnonzero((chan == c).ravel())
        k, ck, dl = subpixel_coefs(c, fill, n_harm)
        terms = []                                           # (kk, ll, coef) with non-negligible weight
        for i, kk in enumerate(k):
            for j, ll in enumerate(k):
                f = J.T @ np.array([kk, ll], float)          # screen harmonic -> sensor frequency
                H = np.sinc(f[0]) * np.sinc(f[1]) * np.exp(-2 * np.pi**2 * psf_sigma**2 * (f @ f))
                coef = ck[i] * dl[j] * H
                if abs(coef) >= 1e-4:
                    terms.append((kk, ll, coef))
        for s0 in range(0, idx_all.size, chunk):             # chunked: identical math, bounded memory
            idx = idx_all[s0:s0 + chunk]
            uc, vc = uf[idx].astype(np.float64), vf[idx].astype(np.float64)
            ex_u = {kk: np.exp(2j * np.pi * kk * uc) for kk in k}
            ex_v = {ll: np.exp(2j * np.pi * ll * vc) for ll in k}
            P = np.zeros(uc.shape, np.complex128)
            for kk, ll, coef in terms:
                P += coef * ex_u[kk] * ex_v[ll]
            rf[idx] = bf[idx] * P.real
    raw = raw * 3 / fill**2 * rng.uniform(0.8, 1.0)
    raw = rng.poisson(raw.clip(0, 1) * full_well) / full_well
    raw = (raw + rng.normal(0, read_noise, raw.shape)).clip(0, 1)
    raw16 = (raw * 65535).astype(np.uint16)
    rgb = cv2.cvtColor(raw16, cv2.COLOR_BayerBG2RGB).astype(np.float32) / 65535
    rgb = rgb ** (1 / 2.2)
    raw_gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    r = out_h / (Hs * a)
    rgb = cv2.resize(rgb, None, fx=r, fy=r, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.jpg', (rgb[..., ::-1] * 255).astype(np.uint8),
                           [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
    photo = cv2.cvtColor(cv2.imdecode(buf, 1), cv2.COLOR_BGR2GRAY) / 255.0
    if return_raw_gray:
        return photo.astype(np.float32), Hm, raw_gray
    return photo.astype(np.float32), Hm, dict(a=a, theta_deg=theta_deg, tilt=tilt, fill=fill, psf_sigma=psf_sigma)


def lattice_points(kind, n=8):
    h, k = np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1))
    h, k = h.ravel(), k.ravel()
    P = np.stack([h, k], 1) * 0.5
    keep = {'full': (h % 2 == 0) & (k % 2 == 0),
            'rb': np.ones_like(h, bool),
            'g': (h + k) % 2 == 0}[kind]
    return P[keep]

def predict_moire(a, theta_deg, kind='full', harmonics=(1, 2, 3)):
    th = np.deg2rad(theta_deg)
    axes = [np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])]
    L, preds = lattice_points(kind), []
    for ax in axes:
        for k in harmonics:
            fd = k * ax / a
            g = L[np.argmin(np.linalg.norm(L - fd, axis=1))]
            preds.append(fd - g)
    return np.array(preds)

def measure_peaks(gray, n_peaks=8, fmin=0.004):
    g = gray - gray.mean()
    win = np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1]))
    F = np.fft.fftshift(np.abs(np.fft.fft2(g * win))).astype(np.float32)
    fy = np.fft.fftshift(np.fft.fftfreq(g.shape[0]))
    fx = np.fft.fftshift(np.fft.fftfreq(g.shape[1]))
    FX, FY = np.meshgrid(fx, fy)
    F[np.hypot(FX, FY) < fmin] = 0
    peak = F == cv2.dilate(F, np.ones((7, 7), np.uint8))
    order = np.argsort(F[peak])[::-1][:n_peaks]
    return np.stack([FX[peak][order], FY[peak][order]], 1)


# ---------- brute-force reference (dense per-pixel Monte Carlo) for validation ----------
def screen_radiance(img_s, u, v, c, fill=0.8, gamma=2.2):
    Hs, Ws = img_s.shape
    iu, iv = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    fu, fv = u - iu, v - iv
    inside = (iu >= 0) & (iu < Ws) & (iv >= 0) & (iv < Hs)
    lo, hi = (1 - fill) / 2, (1 + fill) / 2
    sub = fu * 3 - c
    on = inside & (sub >= lo) & (sub < hi) & (fv >= lo) & (fv < hi)
    val = np.zeros(u.shape, np.float64)
    val[on] = img_s[iv[on], iu[on]] ** gamma
    return val

def reference_raw(img_s, Hm, Hc, Wc, fill, psf_sigma, K=3000, rng=None):
    rng = np.random.default_rng(0) if rng is None else rng
    ys, xs = np.mgrid[0:Hc, 0:Wc].astype(np.float64)
    chan = np.ones((Hc, Wc), np.int8); chan[0::2, 0::2] = 0; chan[1::2, 1::2] = 2
    acc = np.zeros((Hc, Wc))
    for _ in range(K):   # independent random offset per pixel (true integration)
        X = xs + 0.5 + rng.uniform(-0.5, 0.5, xs.shape) + rng.normal(0, psf_sigma, xs.shape)
        Y = ys + 0.5 + rng.uniform(-0.5, 0.5, ys.shape) + rng.normal(0, psf_sigma, ys.shape)
        w = Hm[2, 0] * X + Hm[2, 1] * Y + Hm[2, 2]
        u = (Hm[0, 0] * X + Hm[0, 1] * Y + Hm[0, 2]) / w
        v = (Hm[1, 0] * X + Hm[1, 1] * Y + Hm[1, 2]) / w
        for c in range(3):
            m = chan == c
            acc[m] += screen_radiance(img_s, u[m], v[m], c, fill)
    return acc / K

if __name__ == '__main__':
    rng = np.random.default_rng(0)
    flat = np.ones((1080, 1316), np.float32)          # düz beyaz ekran
    for a in [1.5, 1.9, 2.1, 2.6]:
        photo, Hm, raw_gray = simulate_photo(flat, a=a, theta_deg=4, psf_sigma=0.4,
                                             rng=rng, return_raw_gray=True)
        h, w = photo.shape
        c = photo[h//2-128:h//2+128, w//2-128:w//2+128]
        print(f"a={a}: göreli moiré şiddeti = {c.std()/c.mean():.3f}")
        # teori kontrolü (ham gri görüntüde, ekranın ortasından kare)
        H, W = raw_gray.shape
        crop = raw_gray[H//2-256:H//2+256, W//2-256:W//2+256]
        meas = measure_peaks(crop, n_peaks=6)
        preds = np.concatenate([predict_moire(a, 4, k) for k in ('full', 'rb', 'g')])
        preds = np.concatenate([preds, -preds])
        d = [np.min(np.linalg.norm(preds - m, axis=1)) for m in meas]
        print("   ölçülen tepelerin tahmine uzaklığı (devir/piksel):", np.round(d, 4).tolist())

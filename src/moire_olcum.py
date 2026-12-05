"""
moire_olcum.py - Hizalanmis foto (P) ile orijinal (O) arasindaki MOIRE'yi spektral fazlalik olarak olcer.

Fikir: moire, fotografin spektrumunda orijinalde olmayan DAR ve KESKIN tepeler uretir. Anatomi, ton egrisi farki,
parlama, bulaniklik ve gurultu ise genis/yumusak farklar uretir. Bu yuzden:
  1) Ton eslestirme: O, maske icinde P'nin histogramina eslenir (dogrusal olmayan ton farkini giderir).
  2) Yerel normalizasyon: r = x / G_s(x) - 1 (aydinlatma/parlama), s = 8 px.
  3) Guc spektrumu: merkez kesit, Hann penceresi. E = log|F(rP)|^2 - log|F(rO)|^2  (fazlalik)
  3b) Guc spektrumlari 3x3 yumusatilir (tek kutu oranlari cok gurultulu).
  4) Taban: E'nin kayan medyani (pencere 15 kutu) -> genis farklar. Tepe = E - taban.
  5) Moire bolgesi: |f| >= 0.04 ve tepe > 2.0 (log birimi, ~7x guc) olan kutular.
  Ciktilar:
     siddet  = moire bolgesindeki FAZLA gucten kestirilen modulasyon std'si (rP birimiyle; apply_moire'nin
               std'si ile ayni birim -> banka ile dogrudan karsilastirilabilir)
     skor    = en yuksek tepe (log birimi): periyodik fazlalik var mi
     f_tepe, aci = en guclu fazlalik tepesinin frekansi (devir/px) ve yonu
"""
import numpy as np, cv2


def median_filter(x, size=9):
    """Kayan medyan (yansitmali kenar), yalnizca NumPy."""
    r = size // 2; xp = np.pad(x, r, mode="reflect")
    win = np.lib.stride_tricks.sliding_window_view(xp, (size, size))
    return np.median(win.reshape(x.shape[0], x.shape[1], -1), axis=-1)


def hist_match(src, ref, mask):
    s = src[mask].ravel(); r = ref[mask].ravel()
    qs = np.linspace(0, 1, 257)
    sv, rv = np.quantile(s, qs), np.quantile(r, qs)
    out = np.interp(src.ravel(), sv, rv).reshape(src.shape)
    return out.astype(np.float32)


def local_norm(x, s=8):
    g = cv2.GaussianBlur(x, (0, 0), s); return x / np.maximum(g, 1e-3) - 1.0


def olc(P, O, mask, crop=192, f_min=0.04, esik=2.0, smooth=3, base_size=15, return_maps=False):
    """Parametreler yapay dogrulamayla (kalibrasyon kumesi DISI, etiketlerden once) sabitlendi:
    smooth 3, esik 2.0 -> siddet AUROC 0.973 (moire var/yok), gercek-olculen siddet r = 0.991, egim 0.43."""
    H, W = P.shape
    y0, x0 = (H - crop) // 2, (W - crop) // 2
    if mask[y0:y0 + crop, x0:x0 + crop].mean() < 0.98: return None
    Om = hist_match(O, P, mask)
    rP = local_norm(P)[y0:y0 + crop, x0:x0 + crop]; rO = local_norm(Om)[y0:y0 + crop, x0:x0 + crop]
    w = np.outer(np.hanning(crop), np.hanning(crop))
    FP = np.abs(np.fft.fftshift(np.fft.fft2((rP - rP.mean()) * w))) ** 2
    FO = np.abs(np.fft.fftshift(np.fft.fft2((rO - rO.mean()) * w))) ** 2
    E = np.log(cv2.blur(FP.astype(np.float32), (smooth, smooth)) + 1e-8) - np.log(cv2.blur(FO.astype(np.float32), (smooth, smooth)) + 1e-8)
    base = median_filter(E, base_size); T = E - base
    f = np.fft.fftshift(np.fft.fftfreq(crop)); fy, fx = np.meshgrid(f, f, indexing="ij"); R = np.hypot(fx, fy)
    band = R >= f_min; reg = band & (T > esik)
    excess = np.clip(FP - FO * np.exp(base), 0, None)
    siddet = float(np.sqrt(excess[reg].sum() / (crop * crop * (w ** 2).sum()))) if reg.any() else 0.0
    k = np.argmax(np.where(band, T, -np.inf))
    out = dict(siddet=siddet, skor=float(T.flat[k]), f_tepe=float(R.flat[k]),
               aci=float(np.degrees(np.arctan2(fy.flat[k], fx.flat[k])) % 180), n_kutu=int(reg.sum()),
               ncc=float(np.corrcoef(rP.ravel(), rO.ravel())[0, 1]))
    if return_maps: out["_T"] = T; out["_reg"] = reg; out["_rP"] = rP; out["_rO"] = rO
    return out

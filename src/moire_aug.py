"""
moire_aug.py - Veri artirma icin moire desenleri (Q3 kosullari C2, C3, C4) ve uygulama fonksiyonu.

Ortak arayuz: her yontem bir "carpimsal modulasyon" m (ortalama 0) uretir; goruntuye dogrusal isik
alaninda uygulanir:  I_lin' = I_lin * (1 + m),  I = I_lin ** (1/2.2).  Boylece C2/C3/C4 ayni sekilde
uygulanir ve yalnizca desenin KAYNAGI farklidir. Siddet DAGILIMI kosullar arasinda esitlenir:
C4 desenleri fiziksel siddetleriyle (1:1 olcek) uygulanir; C2 ve C3 icin her ornekte siddet, C4 bankasindaki
siddetlerden rastgele secilir.

C4 fiziksel desen: duz beyaz ekranin simule fotografindan  m = foto / dusuk_gecirgen(foto) - 1.
C2 CheXphoto tarzi: yari saydam paralel cizgiler + bukme (makaledeki tanima gore yeniden yazildi).
C3 formul tabanli: iki kosinus izgarasinin carpimi (girisim), MoireMix fikrine benzer basit bir kapali form.
"""
import numpy as np, cv2

# ---------------- C4: fiziksel ----------------
def physical_pattern(rng, size=400, screen_h=1300, px_per_screen_px=0.42, params=None):
    """Duz beyaz ekranin simule fotografindan carpimsal moire modulasyonu.
    Olcek: cikti 0.42 piksel / ekran pikseli -> 400 px kesit ~950 ekran pikseline karsilik gelir; bu, 1080p
    monitorde gosterilen bir rontgenin model girdisine (320-390 px) kucultulmesiyle ayni orandir.
    Kesit ekranin merkezindeki ~%73'lik bolgedir; +-10 derece donme ve egimde ekran kenari kesite GIRMEZ."""
    from moire_simulator import simulate_photo
    p = params or dict(a=rng.uniform(1.3, 3.5), theta_deg=rng.uniform(-10, 10), psf_sigma=rng.uniform(0.2, 0.6),
                       fill=rng.uniform(0.6, 0.9), tilt=rng.uniform(0.0, 0.03), jpeg_q=int(rng.integers(70, 96)))
    out_h = int(round(screen_h * px_per_screen_px))
    flat = np.ones((screen_h, screen_h), np.float32)
    photo, _, _ = simulate_photo(flat, screen_h=screen_h, out_h=out_h, rng=rng, **p)
    h, w = photo.shape
    c = photo[h // 2 - size // 2:h // 2 + size // 2, w // 2 - size // 2:w // 2 + size // 2].astype(np.float32)
    assert c.shape == (size, size) and c.min() > 0.05, "kesit ekran disina tasiyor"
    low = cv2.GaussianBlur(c, (0, 0), size / 8)
    m = c / np.maximum(low, 1e-3) - 1.0
    return m.astype(np.float32), p

# ---------------- C2: CheXphoto tarzi cizgiler ----------------
def line_pattern(rng, size=400):
    n = int(rng.integers(20, 60)); period = size / n; th = rng.uniform(0, np.pi)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    # bukme: dusuk frekansli rastgele yer degistirme alani
    disp = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), size / 6)
    disp = disp / (np.abs(disp).max() + 1e-6) * period * rng.uniform(1, 4)
    t = xx * np.cos(th) + yy * np.sin(th) + disp
    width = rng.uniform(0.2, 0.5)
    m = ((t % period) / period < width).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), 0.7)
    return (m - m.mean()).astype(np.float32), dict(n=n, theta=th, width=width)

# ---------------- C3: formul tabanli girisim ----------------
def formula_pattern(rng, size=400):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    f1 = rng.uniform(40, 120); f2 = f1 * rng.uniform(0.9, 1.1)
    t1, t2 = rng.uniform(0, np.pi), rng.uniform(0, np.pi)
    g1 = np.cos(2 * np.pi * f1 * (xx * np.cos(t1) + yy * np.sin(t1)))
    g2 = np.cos(2 * np.pi * f2 * (xx * np.cos(t2) + yy * np.sin(t2)) + rng.uniform(0, 2 * np.pi))
    m = g1 * g2
    m = m - cv2.GaussianBlur(m, (0, 0), 0.8) * 0  # tam bant; girisimin dusuk frekansli fark terimi baskindir
    return (m - m.mean()).astype(np.float32), dict(f1=f1, f2=f2, t1=t1, t2=t2)

# ---------------- uygulama ----------------
def bank_strengths(bank_dir):
    """Bankadaki desenlerin fiziksel siddetleri (std). C2/C3 icin siddet bu dagilimdan orneklenir."""
    import glob, os
    return np.array([float(np.load(f).astype(np.float32).std()) for f in sorted(glob.glob(os.path.join(bank_dir, "*.npy")))])

def apply_moire(img, m, strength=None, rng=None, gamma=2.2):
    """img: [0,1] float, HxW. m: carpimsal modulasyon (ortalama 0).
    strength=None  -> desen FIZIKSEL siddetiyle uygulanir (C4). Desen 1:1 olcekte (piksel = piksel) kesilir.
    strength=float -> desenin std'si bu degere esitlenir (C2, C3; siddet C4 bankasinin dagilimindan orneklenir).
    Boylece uc kosulda siddet DAGILIMI aynidir; yalnizca desenin kaynagi farklidir."""
    rng = rng or np.random.default_rng()
    H, W = img.shape
    S0, S1 = m.shape
    if S0 < H or S1 < W:                       # desen goruntuden kucukse yansitarak genislet (kenar etkisi az)
        m = np.pad(m, ((0, max(0, H - S0)), (0, max(0, W - S1))), mode="reflect"); S0, S1 = m.shape
    y0, x0 = rng.integers(0, S0 - H + 1), rng.integers(0, S1 - W + 1)
    mm = m[y0:y0 + H, x0:x0 + W].astype(np.float32)
    if rng.random() < 0.5: mm = mm[:, ::-1]
    if rng.random() < 0.5: mm = mm[::-1, :]
    mm = mm - mm.mean()
    if strength is not None:
        sd = mm.std()
        if sd > 1e-6: mm = mm / sd * strength
    lin = np.clip(img, 0, 1) ** gamma
    return np.clip(lin * (1 + mm), 0, 1) ** (1 / gamma)


# ---------------- Q3 kosullari (egitimde ve figurlerde AYNI fonksiyon) ----------------
def augment_condition(img, kosul, rng, bank=None, bank_std=None, p_moire=0.5, return_info=False):
    """img [0,1] HxW. kosul: C0..C4 (docs/degerlendirme_protokolu.md).
    C1: donme +-10, olcek 0.9-1.1, kaydirma +-%5, parlaklik/kontrast +-%10.
    C2/C3/C4: C1 + moire (p_moire). Moire geometrik artirmadan sonra, parlaklik/kontrasttan once."""
    info = dict(moire=False)
    if kosul == "C0":
        return (img, info) if return_info else img
    H, W = img.shape
    ang, sc = rng.uniform(-10, 10), rng.uniform(0.9, 1.1)
    tx, ty = rng.uniform(-0.05, 0.05) * W, rng.uniform(-0.05, 0.05) * H
    M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, sc); M[:, 2] += (tx, ty)
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if kosul in ("C2", "C3", "C4") and rng.random() < p_moire:
        info["moire"] = True
        if kosul == "C4":
            j = int(rng.integers(len(bank))); info["desen"] = j
            img = apply_moire(img, np.asarray(bank[j], np.float32), None, rng)
        else:
            m = line_pattern(rng)[0] if kosul == "C2" else formula_pattern(rng)[0]
            s = float(rng.choice(bank_std)); info["siddet"] = s
            img = apply_moire(img, m, s, rng)
    c, b = rng.uniform(0.9, 1.1), rng.uniform(-0.1, 0.1)
    img = np.clip((img - 0.5) * c + 0.5 + b, 0, 1)
    return (img, info) if return_info else img

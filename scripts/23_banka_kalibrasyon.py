"""
23_banka_kalibrasyon.py - Desen bankasini gercek fotograflarla AYNI olcum yontemiyle karsilastirir; moire skorunu
elle etiketlerle dogrular. (Q1 gercekcilik + Q2 skor dogrulamasi + C4 banka karari)

On kosul: results/moire_labels_kalibrasyon.csv (21_moire_etiketle.py) ve results/olcum_kalibrasyon.csv (22_..., --liste results/kalibrasyon_kumesi.csv).
Calistirma: python scripts\\23_banka_kalibrasyon.py

Ayni olcum (src/moire_olcum.olc) iki tarafa uygulanir:
  GERCEK : kalibrasyon fotograflari (hizalama_ok=1), etikete gore (0 yok / 1 hafif / 2 belirgin; -1 disarida).
  BANKA  : ayni 200 rontgenin dijital orijinali + bankadan rastgele 3'er desen, FIZIKSEL siddetiyle (C4'teki gibi),
           ustune gercekci bozulma (ton, bulaniklik, gurultu, JPEG; tohum 0) -> 600 ornek.
Karar kurali (docs/degerlendirme_protokolu.md, veriler gorulmeden yazildi):
  Banka UYUMLU sayilir, eger etiketi >= 1 olan gercek fotograflarin (a) medyan siddeti ve (b) medyan f_tepe'si,
  bankanin "moire'li" orneklerinin (siddet > 0.002) %10-%90 araligindaysa. Degilse a/psf araliklari kaydirilir ve
  banka yeniden uretilir (tek seferlik; ikinci karsilastirma raporlanir).
Ciktilar: results/q1_gercek_vs_banka.md, results/q2_skor_dogrulama.md, figures/q1_gercek_vs_banka.png,
          results/moire_skoru_esik.json (moire'li/moire'siz alt grup esigi; Youden, yalnizca bu kumeyle)
"""
import csv, json, os, sys
import numpy as np, cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src"))
from moire_olcum import olc
from moire_aug import apply_moire
R = lambda p: os.path.join(ROOT, p)


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    return float(((pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None])).mean())


def spearman(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y)); return float(np.corrcoef(rx, ry)[0, 1])


def main(lab_path=R("results/moire_labels_kalibrasyon.csv"), olc_path=R("results/olcum_kalibrasyon.csv"), liste=R("results/kalibrasyon_kumesi.csv"), n_per=3):
    lab = {(r["source"], r["key"]): int(r["label"]) for r in csv.DictReader(open(lab_path, encoding="utf-8"))}
    ms = {(r["source"], r["key"]): r for r in csv.DictReader(open(olc_path))}
    cal = list(csv.DictReader(open(liste, encoding="utf-8")))
    real = []
    for c in cal:
        k = (c["source"], c["key"]); m = ms.get(k)
        if k not in lab or m is None: continue
        real.append(dict(label=lab[k], ok=int(m.get("hizalama_ok") or 0), siddet=float(m["siddet"] or 0) if m.get("siddet") else np.nan,
                         f=float(m["f_tepe"]) if m.get("f_tepe") else np.nan, source=c["source"]))
    used = [r for r in real if r["ok"] == 1 and r["label"] >= 0]
    print(f"Etiketli {len(real)}, olcume uygun {len(used)} (hizalama/engel nedeniyle cikan {sum(r['ok'] == 0 for r in real)}, emin degil {sum(r['label'] < 0 for r in real if r['ok'])})")

    # ---- BANKA tarafi
    bank = [np.load(R(f"bank/physical/desen_{i:04d}.npy")).astype(np.float32) for i in range(500)]
    rng = np.random.default_rng(0); M = np.ones((320, 320), bool); syn = []
    for c in cal:
        O = cv2.resize(cv2.imread(R(c["orig_path"]), 0), (320, 320), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        for _ in range(n_per):
            D = np.clip(O, 0, 1) ** rng.uniform(0.6, 1.6); D = cv2.GaussianBlur(D, (0, 0), rng.uniform(0.3, 1.0))
            D = np.clip(D + rng.normal(0, 0.01, D.shape), 0, 1)
            j = int(rng.integers(500)); P = apply_moire(D, bank[j], None, rng)
            ok, b = cv2.imencode(".jpg", (P * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 85]); P = cv2.imdecode(b, 0).astype(np.float32) / 255
            r = olc(P, O, M)
            if r: syn.append(dict(siddet=r["siddet"], f=r["f_tepe"], desen=j, std=float(bank[j].std())))
    S = np.array([s["siddet"] for s in syn]); Fs = np.array([s["f"] for s in syn])
    mo = S > 0.002
    lo_s, hi_s = np.percentile(S[mo], [10, 90]); lo_f, hi_f = np.percentile(Fs[mo], [10, 90])

    pos = [r for r in used if r["label"] >= 1]; neg = [r for r in used if r["label"] == 0]
    med_s = float(np.median([r["siddet"] for r in pos])) if pos else float("nan")
    med_f = float(np.median([r["f"] for r in pos])) if pos else float("nan")
    uyum_s = lo_s <= med_s <= hi_s; uyum_f = lo_f <= med_f <= hi_f
    L = ["# Gercek fotograflar ve desen bankasi (ayni olcum yontemi)", "",
         f"Gercek: {len(used)} foto (etiket 0: {len(neg)}, 1: {sum(r['label'] == 1 for r in used)}, 2: {sum(r['label'] == 2 for r in used)}). "
         f"Moire yayginligi (etiket >= 1): %{100 * len(pos) / max(len(used), 1):.1f}", f"Banka: {len(syn)} sentetik ornek; moire'li (siddet > 0.002): %{100 * mo.mean():.1f}", "",
         "| | n | siddet medyan [%10, %90] | f_tepe medyan [%10, %90] |", "|---|---|---|---|"]
    def row(name, s, f):
        s, f = np.asarray(s), np.asarray(f)
        return f"| {name} | {len(s)} | {np.median(s):.4f} [{np.percentile(s, 10):.4f}, {np.percentile(s, 90):.4f}] | {np.median(f):.3f} [{np.percentile(f, 10):.3f}, {np.percentile(f, 90):.3f}] |" if len(s) else f"| {name} | 0 | - | - |"
    for lv, nm in [(0, "gercek, etiket 0 (yok)"), (1, "gercek, etiket 1 (hafif)"), (2, "gercek, etiket 2 (belirgin)")]:
        rr = [r for r in used if r["label"] == lv]; L.append(row(nm, [r["siddet"] for r in rr], [r["f"] for r in rr]))
    L.append(row("banka (moire'li ornekler)", S[mo], Fs[mo]))
    L += ["", f"**Karar:** siddet {'UYUMLU' if uyum_s else 'UYUMSUZ'} (gercek medyan {med_s:.4f}, banka %10-%90 [{lo_s:.4f}, {hi_s:.4f}]); "
          f"frekans {'UYUMLU' if uyum_f else 'UYUMSUZ'} (gercek medyan {med_f:.3f}, banka [{lo_f:.3f}, {hi_f:.3f}]). "
          + ("Banka OLDUGU GIBI sabitlenir." if (uyum_s and uyum_f) else "Banka parametre araliklari kaydirilmali.")]
    open(R("results/q1_gercek_vs_banka.md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))

    # ---- Q2: skor dogrulamasi ve alt grup esigi
    s_pos = [r["siddet"] for r in pos]; s_neg = [r["siddet"] for r in neg]
    a = auc(s_pos, s_neg); rho = spearman([r["siddet"] for r in used], [r["label"] for r in used]) if len(used) > 2 else float("nan")
    th = np.unique([r["siddet"] for r in used]); best = (0.0, None)
    for t in th:
        tpr = np.mean(np.array(s_pos) >= t) if s_pos else 0; fpr = np.mean(np.array(s_neg) >= t) if s_neg else 0
        if tpr - fpr > best[0]: best = (float(tpr - fpr), float(t))
    rng2 = np.random.default_rng(42); bs = []
    for _ in range(2000):
        p_ = rng2.choice(s_pos, len(s_pos)) if s_pos else []; n_ = rng2.choice(s_neg, len(s_neg)) if s_neg else []
        bs.append(auc(p_, n_))
    Q = ["# Moire skoru dogrulamasi (elle etiketlere karsi)", "", f"n = {len(used)} (moire'li {len(pos)}, moire'siz {len(neg)})",
         f"AUROC (siddet; etiket >= 1 vs 0): {a:.3f} [%95 GA {np.nanpercentile(bs, 2.5):.3f}, {np.nanpercentile(bs, 97.5):.3f}]",
         f"Spearman (siddet ~ etiket 0/1/2): {rho:.3f}", f"Alt grup esigi (Youden J = {best[0]:.3f}): siddet >= {best[1]}"]
    open(R("results/q2_skor_dogrulama.md"), "w", encoding="utf-8").write("\n".join(Q) + "\n"); print("\n".join(Q))
    json.dump(dict(esik=best[1], youden=best[0], auroc=a, n=len(used), kaynak="kalibrasyon kumesi (200 elle etiket)"),
              open(R("results/moire_skoru_esik.json"), "w"), indent=2)

    # ---- Figur
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "savefig.bbox": "tight", "figure.dpi": 200})
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.3))
    def ecdf(ax_, v, **kw):
        v = np.sort(v); ax_.step(v, np.arange(1, len(v) + 1) / len(v), where="post", **kw)
    for lv, c, nm in [(0, "0.6", "real, no moiré"), (1, "tab:orange", "real, mild"), (2, "tab:red", "real, clear")]:
        v = [r["siddet"] for r in used if r["label"] == lv]
        if v: ecdf(ax[0], v, c=c, label=f"{nm} (n={len(v)})")
    ecdf(ax[0], S, c="tab:blue", ls="--", label=f"physical bank (n={len(S)})")
    ax[0].set_xscale("symlog", linthresh=1e-3); ax[0].set_xlabel("measured moiré strength"); ax[0].set_ylabel("cumulative fraction"); ax[0].legend(fontsize=6, frameon=False)
    bins = np.linspace(0.04, 0.71, 25)
    if pos: ax[1].hist([r["f"] for r in pos], bins=bins, density=True, alpha=0.6, color="tab:red", label="real photos with moiré")
    ax[1].hist(Fs[mo], bins=bins, density=True, histtype="step", color="tab:blue", lw=1.2, label="physical bank")
    ax[1].set_xlabel("dominant moiré frequency (cycles/px, 320 px input)"); ax[1].set_ylabel("density"); ax[1].legend(fontsize=6, frameon=False)
    fig.savefig(R("figures/q1_gercek_vs_banka.png"))


if __name__ == "__main__":
    main(*sys.argv[1:])

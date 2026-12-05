"""
27_q2_analiz.py - Q2 analizi: telefon fotografi ve moire, CheXpert'i gormemis TorchXRayVision modellerini ne kadar bozuyor?
(+ Q3 modellerinin moire alt gruplarindaki davranisi)

Calistirma:
  python scripts/27_q2_analiz.py --tahmin results/q2_txrv_tahminler.csv --test data/colab/test.csv \
      --olcum results/olcum_test.csv --esik results/moire_skoru_esik.json --haric results/kalibrasyon_kumesi.csv \
      --runs runs --cikti results/q2
Yontem (docs/degerlendirme_protokolu.md):
  - Etiket: 1 pozitif, 0/bos negatif, -1 maskeli. Makro AUROC = 5 bulgunun ortalamasi.
  - Yalnizca hizalamasi kabul edilen fotograflar (inlier >= 40, NCC >= 0.75); dijital, ham ve hizali foto AYNI kumede.
  - Eslesmis, hasta duzeyinde bootstrap (2000), %95 yuzdelik GA. Telefonlar ayri raporlanir.
  - Moire alt gruplari: siddet > esik (esik kalibrasyon kumesinde Youden J ile ONCEDEN sabitlendi).
    Ana analiz kalibrasyon hastalari HARIC; protokol geregi dahil hali de raporlanir.
  - Ek olcu: tahmin kaymasi = |p(foto) - p(dijital)| (goruntu ve bulgu basina ortalama), moire siddetiyle Spearman.
  - Q3 modelleri (C0-C4, 5 tohum ortalamasi; runs/*/seed*/tahminler_test.csv): ayni alt gruplarda foto - dijital acigi.
Ciktilar: q2_tablo_txrv.md/.csv, q2_tablo_moire.md/.csv, q2_tablo_q3_moire.md/.csv, q2_kayma.md, q2_ana_figur.png
"""
import argparse, csv, json, os
import numpy as np
from scipy import stats

F = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
MODELS = ["nih", "pc", "mimic_nb"]; PHONES = ["nokia", "iphone", "oneplus"]
DIG = {"nokia": "digital_train", "iphone": "digital_train", "oneplus": "digital_valid"}
COND = ["C0", "C1", "C2", "C3", "C4"]


def wauc(y, p, W):
    """Agirlikli Mann-Whitney AUROC; W: (tekrar x n) agirlik. y'de nan maskelenir."""
    m = ~np.isnan(y); y, p, W = y[m], p[m], W[:, m]
    o = np.argsort(p, kind="mergesort"); y, p, W = y[o], p[o], W[:, o]
    pos = W * (y == 1); neg = W * (y == 0)
    _, st = np.unique(p, return_index=True)
    gp = np.add.reduceat(pos, st, axis=1); gn = np.add.reduceat(neg, st, axis=1)
    cn = np.cumsum(gn, axis=1) - gn
    with np.errstate(invalid="ignore", divide="ignore"):
        return (gp * (cn + 0.5 * gn)).sum(1) / (pos.sum(1) * neg.sum(1))


def macro(Y, P, W):
    return np.nanmean(np.stack([wauc(Y[:, j], P[:, j], W) for j in range(len(F))]), 0)


def weights(pats, B, rng):
    up, inv = np.unique(pats, return_inverse=True)
    cnt = rng.multinomial(len(up), np.ones(len(up)) / len(up), size=B)
    return np.vstack([np.ones(len(up)), cnt])[:, inv].astype(float)   # satir 0 = tum veri


def ci(v): return f"[{np.nanpercentile(v[1:], 2.5):+.3f}, {np.nanpercentile(v[1:], 97.5):+.3f}]"
def ci0(v): return f"[{np.nanpercentile(v[1:], 2.5):.3f}, {np.nanpercentile(v[1:], 97.5):.3f}]"
def sig(v): lo, hi = np.nanpercentile(v[1:], [2.5, 97.5]); return "evet" if lo > 0 or hi < 0 else "hayir"


def write(out, name, rows, title, notes=()):
    with open(os.path.join(out, name + ".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    L = [f"# {title}", ""] + list(notes) + ([""] if notes else []) + ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    L += ["| " + " | ".join(str(v) for v in r.values()) + " |" for r in rows]
    open(os.path.join(out, name + ".md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L) + "\n")


def lab(v): return np.nan if v == "-1" else (1.0 if v == "1" else 0.0)


def main():
    ap = argparse.ArgumentParser()
    for k in ("tahmin", "test", "olcum", "esik", "haric", "runs"): ap.add_argument("--" + k, required=k != "runs")
    ap.add_argument("--cikti", default="results/q2"); ap.add_argument("--n_boot", type=int, default=2000)
    a = ap.parse_args(); os.makedirs(a.cikti, exist_ok=True); B = a.n_boot
    esik = json.load(open(a.esik))["esik"]
    hp = {r["patient"] for r in csv.DictReader(open(a.haric, encoding="utf-8"))}
    T = {(r["source"], r["key"]): r for r in csv.DictReader(open(a.test, encoding="utf-8"))}
    O = {(r["source"], r["key"]): r for r in csv.DictReader(open(a.olcum)) if r["hizalama_ok"] == "1"}
    pred = {}
    for r in csv.DictReader(open(a.tahmin, encoding="utf-8")):
        pred[(r["model"], r["goruntu"], r["source"], r["key"])] = [float(r["p_" + f]) for f in F]

    def subset(ph, haric_mi):
        ks = sorted(k for (s, k) in O if s == ph and (not haric_mi or T[(s, k)]["patient"] not in hp))
        Y = np.array([[lab(T[(ph, k)][f + "_raw"]) for f in F] for k in ks])
        pats = np.array([T[(ph, k)]["patient"] for k in ks]); sd = np.array([float(O[(ph, k)]["siddet"]) for k in ks])
        return ks, Y, pats, sd

    rng = np.random.default_rng(42)
    # ---------------- A: TorchXRayVision, dijital / ham / hizali
    tA, figA = [], {}
    for ph in PHONES:
        ks, Y, pats, sd = subset(ph, True); W = weights(pats, B, rng)
        acc = {}
        for m in MODELS + ["ortalama"]:
            if m == "ortalama":
                A = {g: np.mean([acc[(mm, g)] for mm in MODELS], 0) for g in ("dijital", "foto_ham", "foto_hizali")}
            else:
                A = {g: macro(Y, np.array([pred[(m, g, ph, k)] for k in ks]), W) for g in ("dijital", "foto_ham", "foto_hizali")}
                for g in A: acc[(m, g)] = A[g]
            d1, d2, d3 = A["foto_ham"] - A["dijital"], A["foto_hizali"] - A["dijital"], A["foto_hizali"] - A["foto_ham"]
            figA[(ph, m)] = (d1, d2)
            tA.append(dict(model=m, telefon=ph, n_foto=len(ks), n_hasta=len(np.unique(pats)),
                           dijital=f"{A['dijital'][0]:.3f}", ham_foto=f"{A['foto_ham'][0]:.3f}", hizali_foto=f"{A['foto_hizali'][0]:.3f}",
                           ham_eksi_dijital=f"{d1[0]:+.3f} {ci(d1)}", hizali_eksi_dijital=f"{d2[0]:+.3f} {ci(d2)}",
                           hizalamanin_kazanci=f"{d3[0]:+.3f} {ci(d3)}"))
    write(a.cikti, "q2_tablo_txrv", tA, "Q2: CheXpert'i gormemis modellerde telefon fotografinin etkisi (makro AUROC)",
          [f"Kalibrasyon hastalari ({len(hp)}) haric; yalnizca hizalamasi kabul edilen fotograflar. Fark sutunlari: nokta tahmini [%95 GA],",
           "eslesmis hasta duzeyinde bootstrap. 'ortalama' = uc modelin makro AUROC ortalamasi. Hizali foto = perspektif/kirpma duzeltilmis foto."])

    # ---------------- B: moire alt gruplari (TXRV), kalibrasyon haric (ana) ve dahil
    tB, figB = [], {}
    for haric_mi in (True, False):
        for ph in PHONES:
            ks, Y, pats, sd = subset(ph, haric_mi); W = weights(pats, B, rng); mo = sd > esik
            for g in ("foto_ham", "foto_hizali"):
                D = {}
                for m in MODELS:
                    Pd = np.array([pred[(m, "dijital", ph, k)] for k in ks]); Pf = np.array([pred[(m, g, ph, k)] for k in ks])
                    for nm, sel in (("var", mo), ("yok", ~mo)):
                        D[(m, nm)] = macro(Y[sel], Pf[sel], W[:, sel]) - macro(Y[sel], Pd[sel], W[:, sel])
                dv = np.mean([D[(m, "var")] for m in MODELS], 0); dy = np.mean([D[(m, "yok")] for m in MODELS], 0)
                if haric_mi: figB[(ph, g)] = (dv, dy)
                tB.append(dict(kalibrasyon="haric" if haric_mi else "dahil", telefon=ph, foto=g.replace("foto_", ""),
                               n_moireli=int(mo.sum()), n_moiresiz=int((~mo).sum()),
                               acik_moireli=f"{dv[0]:+.3f} {ci(dv)}", acik_moiresiz=f"{dy[0]:+.3f} {ci(dy)}",
                               fark_moireli_eksi_moiresiz=f"{dv[0] - dy[0]:+.3f} {ci(dv - dy)}", GA_sifiri_icermiyor=sig(dv - dy)))
    write(a.cikti, "q2_tablo_moire", tB, "Q2: moire'li ve moire'siz fotograflarda acik (foto - ayni rontgenin dijitali), TorchXRayVision 3 model ortalamasi",
          [f"Moire'li: olculen siddet > {esik:.6f} (kalibrasyon kumesinde Youden J, onceden sabit). Negatif fark = moire'li fotograflarda kayip daha buyuk.",
           "Ana analiz: kalibrasyon hastalari haric. Protokol geregi dahil hali de verildi. Alt gruplar yalnizca moire bakimindan degil,",
           "baska fotograf ozellikleri bakimindan da farkli olabilir (gozlemsel karsilastirma)."])

    # ---------------- Tahmin kaymasi ve moire siddeti (surekli)
    L = ["# Q2: tahmin kaymasi ve moire siddeti", "",
         "Kayma = |p(ham foto) - p(dijital)|, 5 bulgu ve 3 model ortalamasi, foto basina. Spearman rho: kayma ile olculen moire siddeti.",
         "Kalibrasyon hastalari haric.", "", "| telefon | n | kayma moire'li (medyan) | kayma moire'siz (medyan) | Mann-Whitney p | Spearman rho | p |", "|---|---|---|---|---|---|---|"]
    for ph in PHONES:
        ks, Y, pats, sd = subset(ph, True); mo = sd > esik
        kay = np.mean([np.abs(np.array([pred[(m, "foto_ham", ph, k)] for k in ks]) - np.array([pred[(m, "dijital", ph, k)] for k in ks])).mean(1) for m in MODELS], 0)
        rho, p = stats.spearmanr(sd, kay); mw = stats.mannwhitneyu(kay[mo], kay[~mo]).pvalue
        L.append(f"| {ph} | {len(ks)} | {np.median(kay[mo]):.4f} | {np.median(kay[~mo]):.4f} | {mw:.3g} | {rho:+.3f} | {p:.3g} |")
    open(os.path.join(a.cikti, "q2_kayma.md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L) + "\n")

    # ---------------- C: Q3 modelleri moire alt gruplarinda
    if a.runs and os.path.isdir(os.path.join(a.runs, "C0")):
        tC = []; sidx = np.random.default_rng(7).integers(0, 5, size=(5, B, 5))
        Q = {}
        for c in COND:
            for s in range(5):
                for r in csv.DictReader(open(os.path.join(a.runs, c, f"seed{s}", "tahminler_test.csv"), encoding="utf-8")):
                    Q[(c, s, r["source"], r["key"])] = [float(r["p_" + f]) for f in F]
        for ph in ("nokia", "iphone"):
            ks, Y, pats, sd = subset(ph, True); W = weights(pats, B, rng); mo = sd > esik
            G = {}
            for nm, sel in (("var", mo), ("yok", ~mo)):
                for ci_, c in enumerate(COND):
                    G[(c, nm)] = np.stack([macro(Y[sel], np.array([Q[(c, s, ph, k)] for k in np.array(ks)[sel]]), W[:, sel])
                                           - macro(Y[sel], np.array([Q[(c, s, DIG[ph], k)] for k in np.array(ks)[sel]]), W[:, sel]) for s in range(5)])
            hier = lambda c, nm: np.r_[G[(c, nm)][:, 0].mean(), np.take_along_axis(G[(c, nm)][:, 1:], sidx[COND.index(c)].T, axis=0).mean(0)]
            for c in COND:
                tC.append(dict(telefon=ph, kosul=c, acik_moireli=f"{G[(c, 'var')][:, 0].mean():+.3f}", acik_moiresiz=f"{G[(c, 'yok')][:, 0].mean():+.3f}"))
            for c1, c0 in (("C4", "C0"), ("C4", "C1"), ("C1", "C0")):
                for nm in ("var", "yok"):
                    v = hier(c1, nm) - hier(c0, nm)
                    tC.append(dict(telefon=ph, kosul=f"{c1} - {c0} ({'moireli' if nm == 'var' else 'moiresiz'})",
                                   acik_moireli=f"acik iyilesmesi {v[0]:+.3f}", acik_moiresiz=f"hiyerarsik GA {ci(v)}"))
                v = (hier(c1, "var") - hier(c0, "var")) - (hier(c1, "yok") - hier(c0, "yok"))
                tC.append(dict(telefon=ph, kosul=f"{c1} - {c0}: moireli kazanc - moiresiz kazanc",
                               acik_moireli=f"{v[0]:+.3f}", acik_moiresiz=f"hiyerarsik GA {ci(v)}"))
        write(a.cikti, "q2_tablo_q3_moire", tC, "Q3 modelleri moire alt gruplarinda: acik (foto - dijital), 5 tohum ortalamasi",
              ["Kalibrasyon hastalari haric; hizalamasi kabul edilen fotograflar. Hiyerarsik GA: hasta + tohum yeniden ornekleme.",
               "Moire'ye ozgu bir etki varsa C4'un kazanci moire'li fotograflarda daha buyuk olmali (son satirlar)."])

    # ---------------- Figur
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "savefig.bbox": "tight", "figure.dpi": 200})
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(wspace=0.32))
    col = {"nih": "tab:blue", "pc": "tab:orange", "mimic_nb": "tab:green", "ortalama": "k"}
    for i, ph in enumerate(PHONES):
        for j, m in enumerate(MODELS + ["ortalama"]):
            for k_, (d, mk) in enumerate(zip(figA[(ph, m)], ("o", "s"))):
                x = i + (j - 1.5) * 0.17 + (k_ - 0.5) * 0.06
                lo, hi = np.nanpercentile(d[1:], [2.5, 97.5])
                ax[0].errorbar(x, d[0], [[d[0] - lo], [hi - d[0]]], fmt=mk, ms=3.5 if m != "ortalama" else 4.5, color=col[m],
                               mfc=col[m] if k_ == 0 else "white", capsize=1.5, lw=0.8,
                               label=(f"{m if m != 'ortalama' else 'mean of 3'}" if (i == 0 and k_ == 0) else None))
    ax[0].axhline(0, c="0.5", ls="--", lw=0.7); ax[0].set_xticks(range(3)); ax[0].set_xticklabels([{"nokia": "Nokia", "iphone": "iPhone", "oneplus": "OnePlus"}[p] for p in PHONES])
    ax[0].set_ylabel("Δ macro AUROC (photo − digital)"); ax[0].set_title("(a) Models never trained on CheXpert\nfilled: raw photo, open: aligned photo", fontsize=8)
    ax[0].legend(fontsize=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4)
    for i, ph in enumerate(PHONES):
        for k_, (d, lb, c) in enumerate(zip(figB[(ph, "foto_ham")], ("moiré", "no moiré"), ("tab:red", "0.45"))):
            lo, hi = np.nanpercentile(d[1:], [2.5, 97.5]); x = i + (k_ - 0.5) * 0.25
            ax[1].errorbar(x, d[0], [[d[0] - lo], [hi - d[0]]], fmt="o", ms=4, color=c, capsize=2, lw=0.9, label=lb if i == 0 else None)
    ax[1].axhline(0, c="0.5", ls="--", lw=0.7); ax[1].set_xticks(range(3)); ax[1].set_xticklabels([{"nokia": "Nokia", "iphone": "iPhone", "oneplus": "OnePlus"}[p] for p in PHONES])
    ax[1].set_ylabel("Δ macro AUROC (raw photo − digital)"); ax[1].set_title("(b) Photos with vs without measured moiré\n(mean of 3 models)", fontsize=8)
    ax[1].legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    fig.text(0.5, -0.12, "Bars: 95% patient-level paired bootstrap CI. Calibration patients excluded; only successfully aligned photos.", ha="center", fontsize=6.5)
    fig.savefig(os.path.join(a.cikti, "q2_ana_figur.png")); print("figur:", os.path.join(a.cikti, "q2_ana_figur.png"))


if __name__ == "__main__":
    main()

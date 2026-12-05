"""
15_q3_sonuclari.py - Tum Q3 kosularini (runs/*/) toplayip bildiri tablolarini ve ana figuru uretir.

Calistirma:  python scripts\\15_q3_sonuclari.py --runs <runs klasoru> [--n_boot 2000]
             (Colab'da: python 15_q3_sonuclari.py --runs /content/drive/MyDrive/moire-chest-xray/runs)

Ciktilar (--cikti, varsayilan results/):
  q3_tablo2.csv / .md   kosul x test kumesi: makro AUROC, tohumlar arasi ortalama +- std
  q3_tablo3.csv / .md   kosul x telefon: Delta AUROC (foto - ayni rontgenin dijitali) ve %95 GA;
                        kosul farklari (Ck - C0, C4 - C2, C4 - C3) telefon fotograflarinda, %95 GA
  q3_tablo_bulgu.csv/.md      bulgu bazinda AUROC (kosul x test kumesi)
  q3_egitim_ozeti.csv/.md     her kosu: epoch sayisi, en iyi epoch, sure; akil sagligi kosusu sonucu
  q3_ana_figur.png            (a) test AUROC, dijital referansla; (b) Delta AUROC foto - dijital, %95 GA
  q3_tohum_degiskenligi.png   her tohumun sonucu ayri nokta
  q3_ogrenme_egrileri_ozet.png  tum kosularin val AUROC egrileri

Yontem (docs/degerlendirme_protokolu.md):
  - Etiket: 1 pozitif, 0/bos negatif, -1 maskeli (tahminler_test.csv'deki y_* zaten bu kuralla yazildi).
  - Eslesmis karsilastirma: foto ile AYNI rontgenin dijital orijinali (anahtar = patientX/studyY/viewZ).
  - Bootstrap: HASTA duzeyinde yeniden ornekleme, 2000 tekrar, yuzdelik GA. Her tekrarda olcut her tohum icin
    hesaplanip tohumlar uzerinden ortalanir (GA, tohum-ortalamali olcutun test ornekleme belirsizligini verir).
  - AUROC, Mann-Whitney U istatistigiyle (siralama) hesaplanir; sklearn roc_auc_score ile ayni sonucu verir.
"""
import argparse, csv, glob, json, os
import numpy as np

F = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
PHONES = {"nokia": "digital_train", "iphone": "digital_train", "oneplus": "digital_valid"}
SOURCES = ["digital_valid", "oneplus", "digital_train", "nokia", "iphone"]
COND = ["C0", "C1", "C2", "C3", "C4"]


def auc(y, p):
    """Mann-Whitney AUROC; y icinde nan maskelenir. Tek sinif varsa nan."""
    m = ~np.isnan(y); y, p = y[m], p[m]
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    order = np.argsort(p, kind="mergesort"); ps = p[order]
    ranks = np.empty(len(p)); r = np.arange(1, len(p) + 1, dtype=float)
    # esit skorlara ortalama sira
    _, inv, cnt = np.unique(ps, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt); avg = (csum - cnt + 1 + csum) / 2.0
    ranks[order] = avg[inv]
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def macro(Y, P):
    return np.nanmean([auc(Y[:, j], P[:, j]) for j in range(len(F))])


RUN_DIRS, SANITY = {}, {}


def load_runs(root):
    """runs/<kosul>/seed<t>/ ve runs/kontrol/<..>_karisik/ okunur; runs/deneme/ yok sayilir."""
    runs = {}
    for d in sorted(glob.glob(os.path.join(root, "C*", "seed*"))):
        if not os.path.exists(os.path.join(d, "metrikler.json")): continue
        k = os.path.basename(os.path.dirname(d)); s = int(os.path.basename(d)[4:])
        rows = list(csv.DictReader(open(os.path.join(d, "tahminler_test.csv"), encoding="utf-8")))
        runs.setdefault(k, {})[s] = rows; RUN_DIRS[(k, s)] = d
    for d in sorted(glob.glob(os.path.join(root, "kontrol", "*_karisik"))):
        if os.path.exists(os.path.join(d, "metrikler.json")):
            SANITY[os.path.basename(d)] = json.load(open(os.path.join(d, "metrikler.json")))
    return runs


def arrays(rows, source):
    R = [r for r in rows if r["source"] == source]
    keys = [r["key"] for r in R]; pats = [r["patient"] for r in R]
    P = np.array([[float(r[f"p_{f}"]) for f in F] for r in R]); Y = np.array([[float(r[f"y_{f}"]) for f in F] for r in R])
    return keys, pats, P, Y


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True)
    ap.add_argument("--cikti", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"))
    ap.add_argument("--n_boot", type=int, default=2000); ap.add_argument("--tohum", type=int, default=42)
    ap.add_argument("--haric", default=None, help="Kalibrasyon kumesi CSV (sutun: patient). Bu hastalar Q3 testinden cikarilir (protokol).")
    a = ap.parse_args(); os.makedirs(a.cikti, exist_ok=True)
    runs = load_runs(a.runs); conds = [c for c in COND if c in runs]
    if a.haric:
        hp = {r["patient"] for r in csv.DictReader(open(a.haric))}
        for c in runs:
            for s_ in runs[c]: runs[c][s_] = [r for r in runs[c][s_] if r["patient"] not in hp]
        print(f"Kalibrasyon hastalari testten cikarildi: {len(hp)} hasta")
    else:
        print("UYARI: --haric verilmedi; kalibrasyon kumesi testte (protokol geregi final tablolarda --haric kullan).")
    if not conds: raise SystemExit("Bitmis kosu bulunamadi: " + a.runs)
    print("Kosular:", {c: sorted(runs[c]) for c in conds})

    # ---------------- Tablo 2: makro AUROC, tohumlar arasi
    t2 = []
    for c in conds:
        row = dict(kosul=c, tohum_sayisi=len(runs[c]))
        for s in SOURCES:
            v = [macro(*arrays(rows, s)[2:][::-1]) for rows in runs[c].values() if any(r["source"] == s for r in rows)]
            row[s] = f"{np.mean(v):.3f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.3f}" if v else "-"
        t2.append(row)
    write(a.cikti, "q3_tablo2", t2)

    # ---------------- eslesmis veri (foto <-> dijital, ayni anahtar)
    rng = np.random.default_rng(a.tohum)
    paired = {}   # (c, phone) -> dict(pats, Pf[seed], Pd[seed], Y)
    for c in conds:
        for ph, dg in PHONES.items():
            Pf, Pd, base = [], [], None
            for s, rows in sorted(runs[c].items()):
                kf, pf, Pph, Yph = arrays(rows, ph); kd, _, Pdg, _ = arrays(rows, dg)
                idx = {k: i for i, k in enumerate(kd)}; keep = [i for i, k in enumerate(kf) if k in idx]
                if not keep: break
                Pf.append(Pph[keep]); Pd.append(Pdg[[idx[kf[i]] for i in keep]])
                base = (np.array(pf)[keep], Yph[keep])
            if Pf: paired[(c, ph)] = dict(pats=base[0], Y=base[1], Pf=Pf, Pd=Pd)

    def boot(pats, fn):
        up = np.unique(pats); groups = {p: np.flatnonzero(pats == p) for p in up}
        out = []
        for _ in range(a.n_boot):
            samp = rng.choice(up, len(up), replace=True)
            out.append(fn(np.concatenate([groups[p] for p in samp])))
        out = np.array(out); return np.nanpercentile(out, 2.5), np.nanpercentile(out, 97.5)

    # ---------------- Tablo 3a: Delta AUROC (foto - dijital) her kosul/telefon
    t3 = []; fig_data = {}; delta_data = {}
    for (c, ph), d in paired.items():
        Y = d["Y"]
        f_photo = lambda ix: np.mean([macro(Y[ix], P[ix]) for P in d["Pf"]])
        f_dig = lambda ix: np.mean([macro(Y[ix], P[ix]) for P in d["Pd"]])
        allix = np.arange(len(Y))
        ph_auc, dg_auc = f_photo(allix), f_dig(allix)
        lo, hi = boot(d["pats"], lambda ix: f_photo(ix) - f_dig(ix))
        delta_data[(c, ph)] = (ph_auc - dg_auc, lo, hi)
        plo, phi = boot(d["pats"], f_photo)
        fig_data[(c, ph)] = (ph_auc, plo, phi)
        t3.append(dict(kosul=c, telefon=ph, n_cift=len(Y), n_hasta=len(np.unique(d["pats"])), dijital=f"{dg_auc:.3f}",
                       foto=f"{ph_auc:.3f} [{plo:.3f}, {phi:.3f}]", delta=f"{ph_auc-dg_auc:+.3f}", delta_GA95=f"[{lo:+.3f}, {hi:+.3f}]"))
    write(a.cikti, "q3_tablo3_delta", t3)

    # ---------------- Tablo 3b: kosul farklari telefon fotograflarinda
    comps = [(c, "C0") for c in conds if c != "C0"] + [("C4", x) for x in ("C2", "C3") if "C4" in conds and x in conds]
    t3b = []
    for c1, c2 in comps:
        for ph in PHONES:
            if (c1, ph) not in paired or (c2, ph) not in paired: continue
            d1, d2 = paired[(c1, ph)], paired[(c2, ph)]
            assert np.array_equal(d1["pats"], d2["pats"])
            Y = d1["Y"]
            fn = lambda ix: np.mean([macro(Y[ix], P[ix]) for P in d1["Pf"]]) - np.mean([macro(Y[ix], P[ix]) for P in d2["Pf"]])
            diff = fn(np.arange(len(Y))); lo, hi = boot(d1["pats"], fn)
            t3b.append(dict(karsilastirma=f"{c1} - {c2}", telefon=ph, fark=f"{diff:+.3f}", GA95=f"[{lo:+.3f}, {hi:+.3f}]",
                            GA_sifiri_icermiyor="evet" if (lo > 0 or hi < 0) else "hayir"))
    write(a.cikti, "q3_tablo3_karsilastirma", t3b)

    # ---------------- Ek tablo: bulgu bazinda AUROC (tohum ortalamasi +- std)
    tb = []
    for c in conds:
        for src in SOURCES:
            vals = []
            for rows in runs[c].values():
                _, _, P, Y = arrays(rows, src)
                if len(Y): vals.append([auc(Y[:, j], P[:, j]) for j in range(len(F))])
            if not vals: continue
            V = np.array(vals); row = dict(kosul=c, test=src)
            for j, f in enumerate(F):
                row[f] = f"{np.nanmean(V[:, j]):.3f} ± {np.nanstd(V[:, j], ddof=1) if len(V) > 1 else 0:.3f}"
            tb.append(row)
    write(a.cikti, "q3_tablo_bulgu", tb)

    # ---------------- Egitim ozeti + akil sagligi
    te = []
    for (c, sd), d in sorted(RUN_DIRS.items()):
        m = json.load(open(os.path.join(d, "metrikler.json"))); log = list(csv.DictReader(open(os.path.join(d, "egitim_log.csv"))))
        te.append(dict(kosu=f"{c}_seed{sd}", epoch_sayisi=len(log), en_iyi_epoch=m["en_iyi_epoch"], en_iyi_val=f"{m['en_iyi_val_makro']:.3f}",
                       sure_dk=f"{sum(float(r['sure_toplam_s']) for r in log)/60:.0f}"))
    for n, m in SANITY.items():
        te.append(dict(kosu=n + " (akil sagligi: karisik etiket, ~0.5 beklenir)", epoch_sayisi=m["epoch_sayisi"], en_iyi_epoch=m["en_iyi_epoch"],
                       en_iyi_val=f"{m['en_iyi_val_makro']:.3f}", sure_dk="test: " + ", ".join(f"{k} {v['makro_auroc']:.2f}" for k, v in m["test"].items())))
    write(a.cikti, "q3_egitim_ozeti", te)

    # ---------------- Figurler
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "savefig.bbox": "tight", "figure.dpi": 200})
    COL = {"nokia": "tab:blue", "iphone": "tab:orange", "oneplus": "tab:green"}
    off = {"nokia": -0.2, "iphone": 0.0, "oneplus": 0.2}; X = np.arange(len(conds))

    # Ana figur: (a) foto AUROC ve dijital referans, (b) Delta AUROC
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=0.3))
    for ph in PHONES:
        for i, c in enumerate(conds):
            if (c, ph) not in fig_data: continue
            m_, lo, hi = fig_data[(c, ph)]
            axs[0].errorbar(i + off[ph], m_, yerr=[[m_ - lo], [hi - m_]], fmt="o", ms=3, capsize=2, lw=0.8, c=COL[ph],
                            label=f"{ph} photo" if i == 0 else None)
            dm, dlo, dhi = delta_data[(c, ph)]
            axs[1].errorbar(i + off[ph], dm, yerr=[[dm - dlo], [dhi - dm]], fmt="o", ms=3, capsize=2, lw=0.8, c=COL[ph],
                            label=f"{ph}" if i == 0 else None)
    dv = [np.mean([macro(*arrays(r, "digital_valid")[2:][::-1]) for r in runs[c].values()]) for c in conds]
    axs[0].plot(X, dv, "k_", ms=14, mew=1.2, label="digital (CheXpert valid)")
    axs[0].set_ylabel("Macro AUROC"); axs[0].set_title("(a) Test AUROC by training condition", fontsize=8)
    axs[1].axhline(0, c="0.4", lw=0.7, ls="--"); axs[1].set_ylabel("Δ AUROC (photo − same X-ray digital)")
    axs[1].set_title("(b) Performance change on phone photos", fontsize=8)
    for ax in axs:
        ax.set_xticks(X); ax.set_xticklabels(conds); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=6, frameon=False)
    fig.text(0.5, -0.04, "Points: mean over seeds; bars: 95% patient-level bootstrap CI.", ha="center", fontsize=7)
    fig.savefig(os.path.join(a.cikti, "q3_ana_figur.png")); plt.close(fig)

    # Tohum degiskenligi
    fig, axs = plt.subplots(1, len(SOURCES), figsize=(10, 2.3), sharey=True)
    for k, src in enumerate(SOURCES):
        for i, c in enumerate(conds):
            v = [macro(*arrays(r, src)[2:][::-1]) for r in runs[c].values() if any(x["source"] == src for x in r)]
            axs[k].scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=10, c="0.3")
            if v: axs[k].plot([i - 0.2, i + 0.2], [np.mean(v)] * 2, c="tab:red", lw=1)
        axs[k].set_xticks(range(len(conds))); axs[k].set_xticklabels(conds); axs[k].set_title(src, fontsize=8); axs[k].grid(axis="y", alpha=0.3)
    axs[0].set_ylabel("Macro AUROC (each dot = one seed)")
    fig.savefig(os.path.join(a.cikti, "q3_tohum_degiskenligi.png")); plt.close(fig)

    # Tum ogrenme egrileri
    fig, ax = plt.subplots(figsize=(4.2, 2.8)); cmap = dict(zip(COND, ["0.2", "tab:purple", "tab:blue", "tab:orange", "tab:red"]))
    for (c, sd), d in sorted(RUN_DIRS.items()):
        log = list(csv.DictReader(open(os.path.join(d, "egitim_log.csv"))))
        ax.plot([int(r["epoch"]) for r in log], [float(r["val_macro_auroc"]) for r in log], "-o", ms=2, lw=0.8, c=cmap[c],
                alpha=0.8, label=c if sd == min(s for (cc, s) in RUN_DIRS if cc == c) else None)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation macro AUROC"); ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(fontsize=6, frameon=False); ax.grid(alpha=0.3); ax.set_title("All runs (each line = one seed)", fontsize=8)
    fig.savefig(os.path.join(a.cikti, "q3_ogrenme_egrileri_ozet.png")); plt.close(fig)
    print("Bitti:", a.cikti)


def write(out, name, rows):
    if not rows: return
    with open(os.path.join(out, name + ".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    L = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])] + ["| " + " | ".join(str(r[k]) for k in rows[0]) + " |" for r in rows]
    open(os.path.join(out, name + ".md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print(f"\n{name}\n" + "\n".join(L))


if __name__ == "__main__":
    main()

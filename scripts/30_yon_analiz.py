"""
30_yon_analiz.py - Ek deney analizi: test aninda yon duzeltme (29_yon_duzeltme.py ciktilari).

Acik = makro AUROC(foto) - makro AUROC(ayni rontgenin dijitali). Foto: ham / oracle_dik / otomatik_dik
(TorchXRayVision icin ayrica tam hizali foto, 26/27'den). Hizalamasi kabul edilen fotograflar, kalibrasyon hastalari haric.
Q3 modelleri: 5 tohum ortalamasi, hiyerarsik bootstrap (hasta + tohum). TXRV: 3 model ortalamasi, hasta bootstrap.
Calistirma:
  python scripts/30_yon_analiz.py --yon results/yon --test data/colab/test.csv --olcum results/olcum_test.csv \
      --q2 results/q2_txrv_tahminler.csv --haric results/kalibrasyon_kumesi.csv --runs runs --cikti results/yon_ozet
Ciktilar: q2_yon_duzeltme.md/.csv, q2_yon_figur.png
"""
import argparse, csv, json, os, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("q2", os.path.join(HERE, "27_q2_analiz.py")); q2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(q2)
F, macro, weights, lab = q2.F, q2.macro, q2.weights, q2.lab
COND = ["C0", "C1", "C2", "C3", "C4"]; PHONES = ["nokia", "iphone", "oneplus"]; TX = ["nih", "pc", "mimic_nb"]
DIG = {"nokia": "digital_train", "iphone": "digital_train", "oneplus": "digital_valid"}
GOR = ["ham", "oracle_dik", "otomatik_dik"]


def pct(v): lo, hi = np.nanpercentile(v[1:], [2.5, 97.5]); return f"{v[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]", (lo > 0 or hi < 0)


def main():
    ap = argparse.ArgumentParser()
    for k in ("yon", "test", "olcum", "q2", "haric", "runs"): ap.add_argument("--" + k, required=True)
    ap.add_argument("--cikti", default="results/yon_ozet"); ap.add_argument("--n_boot", type=int, default=2000)
    a = ap.parse_args(); os.makedirs(a.cikti, exist_ok=True); B = a.n_boot
    hp = {r["patient"] for r in csv.DictReader(open(a.haric, encoding="utf-8"))}
    T = {(r["source"], r["key"]): r for r in csv.DictReader(open(a.test, encoding="utf-8"))}
    O = {(r["source"], r["key"]) for r in csv.DictReader(open(a.olcum)) if r["hizalama_ok"] == "1"}
    K = {(r["source"], r["key"]): int(r["k_oracle"]) for r in csv.DictReader(open(os.path.join(a.yon, "yon_k.csv")))}
    Kauto = {(r["source"], r["key"]): int(r["k_otomatik"]) for r in csv.DictReader(open(os.path.join(a.yon, "yon_k.csv")))}
    P = {}
    for r in csv.DictReader(open(os.path.join(a.yon, "yon_tahminler.csv"), encoding="utf-8")):
        P[(r["model"], r["goruntu"], r["source"], r["key"])] = [float(r["p_" + f]) for f in F]
    for r in csv.DictReader(open(a.q2, encoding="utf-8")):
        if r["goruntu"] in ("dijital", "foto_hizali", "foto_ham"):
            P[("txrv_" + r["model"], "q2_" + r["goruntu"], r["source"], r["key"])] = [float(r["p_" + f]) for f in F]
    for c in COND:
        for s in range(5):
            for r in csv.DictReader(open(os.path.join(a.runs, c, f"seed{s}", "tahminler_test.csv"), encoding="utf-8")):
                if r["source"].startswith("digital"): P[(f"{c}_seed{s}", "dijital", r["source"], r["key"])] = [float(r["p_" + f]) for f in F]
    # tutarlilik: TXRV ham (29) == ham (26)
    d = max(np.abs(np.array(P[("txrv_" + m, "ham", s, k)]) - np.array(P[("txrv_" + m, "q2_foto_ham", s, k)])).max()
            for m in TX for (s, k) in O if ("txrv_" + m, "ham", s, k) in P)
    print(f"TXRV ham tutarlilik (29 vs 26): max |fark| = {d:.5f}"); assert d < 0.02
    rng = np.random.default_rng(42); sidx = np.random.default_rng(7).integers(0, 5, size=(len(COND), B, 5))
    rows, fig = [], {}
    for ph in PHONES:
        ks_all = sorted(k for (s, k) in O if s == ph and T[(s, k)]["patient"] not in hp)
        rot_all = np.array([K[(ph, k)] != 0 for k in ks_all])
        groups = [("tum", np.ones(len(ks_all), bool))] + ([("donuk", rot_all), ("duz", ~rot_all)] if rot_all.sum() >= 30 else [])
        for gname, gsel in groups:
            ks = [k for k, g in zip(ks_all, gsel) if g]
            Y = np.array([[lab(T[(ph, k)][f + "_raw"]) for f in F] for k in ks]); pats = np.array([T[(ph, k)]["patient"] for k in ks])
            W = weights(pats, B, rng)
            gap = lambda m, g, dg="dijital": macro(Y, np.array([P[(m, g, ph, k)] for k in ks]), W) - macro(Y, np.array([P[(m, dg, DIG[ph] if dg == "dijital" else ph, k)] for k in ks]), W)
            # TXRV
            tx = {g: np.mean([gap("txrv_" + m, g, "q2_dijital") for m in TX], 0) for g in GOR}
            tx["hizali"] = np.mean([gap("txrv_" + m, "q2_foto_hizali", "q2_dijital") for m in TX], 0)
            fig[(ph, gname, "TXRV")] = tx
            r = dict(telefon=ph, alt_grup=gname, n_foto=len(ks), model="TorchXRayVision (3 model)")
            for g in GOR + ["hizali"]: r["acik_" + g] = pct(tx[g])[0]
            r["otomatik_eksi_ham"] = pct(tx["otomatik_dik"] - tx["ham"])[0]; rows.append(r)
            # Q3
            G = {c: {g: np.stack([gap(f"{c}_seed{s}", g) for s in range(5)]) for g in GOR} for c in COND}
            hier = lambda c, g: np.r_[G[c][g][:, 0].mean(), np.take_along_axis(G[c][g][:, 1:], sidx[COND.index(c)].T, axis=0).mean(0)]
            for c in COND:
                h = {g: hier(c, g) for g in GOR}; fig[(ph, gname, c)] = h
                r = dict(telefon=ph, alt_grup=gname, n_foto=len(ks), model=f"Q3 {c} (5 tohum)")
                for g in GOR: r["acik_" + g] = pct(h[g])[0]
                r["acik_hizali"] = "-"; r["otomatik_eksi_ham"] = pct(h["otomatik_dik"] - h["ham"])[0]; rows.append(r)
            for c1, c0 in (("C4", "C0"), ("C4", "C1")):
                r = dict(telefon=ph, alt_grup=gname, n_foto=len(ks), model=f"fark {c1} - {c0}")
                for g in GOR: r["acik_" + g] = pct(hier(c1, g) - hier(c0, g))[0]
                r["acik_hizali"] = "-"; r["otomatik_eksi_ham"] = "-"; rows.append(r)
    with open(os.path.join(a.cikti, "q2_yon_duzeltme.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    acc = {ph: float(np.mean([K[k] == Kauto[k] for k in K if k[0] == ph])) for ph in PHONES}
    L = ["# Ek deney: test aninda yon duzeltme", "",
         "Acik = makro AUROC(foto) - makro AUROC(ayni rontgenin dijitali); nokta tahmini [%95 GA]. Kalibrasyon hastalari haric,",
         "hizalamasi kabul edilen fotograflar. Q3: 5 tohum ortalamasi, hiyerarsik bootstrap (hasta + tohum). TXRV: 3 model ortalamasi.",
         "oracle_dik: donme acisi hizalamadan (ust sinir). otomatik_dik: oz-denetimli yon siniflandirici (yalnizca CheXpert egitim dijitalleri).",
         "hizali: tam perspektif hizalama (yalnizca TXRV, Q2'den). 'fark C4 - Cx' satirlari: iki kosulun aciklari arasindaki fark.",
         "Otomatik yonun oracle ile uyumu: " + ", ".join(f"{p} %{100 * v:.1f}" for p, v in acc.items()), "",
         "| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    L += ["| " + " | ".join(str(v) for v in r.values()) + " |" for r in rows]
    open(os.path.join(a.cikti, "q2_yon_duzeltme.md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "savefig.bbox": "tight", "figure.dpi": 200})
    fig_, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(wspace=0.3))
    series = [("TXRV", "TorchXRayVision (mean of 3)", "tab:purple"), ("C0", "Q3 C0 (no aug.)", "0.4"), ("C1", "Q3 C1 (standard aug.)", "tab:blue"), ("C4", "Q3 C4 (physical moiré)", "tab:red")]
    labels = {"ham": "raw", "otomatik_dik": "auto-upright", "oracle_dik": "oracle-upright", "hizali": "fully aligned"}
    for axi, (ph, gname, title) in zip(ax, [("nokia", "tum", "(a) Nokia, all photos"), ("iphone", "tum", "(b) iPhone, all photos")]):
        for j, (key, lb, c) in enumerate(series):
            d = fig[(ph, gname, key)]; xs = [g for g in ["ham", "otomatik_dik", "oracle_dik", "hizali"] if g in d]
            for i, g in enumerate(xs):
                v = d[g]; lo, hi = np.nanpercentile(v[1:], [2.5, 97.5]); x = i + (j - 1.5) * 0.15
                axi.errorbar(x, v[0], [[v[0] - lo], [hi - v[0]]], fmt="o", ms=3.5, color=c, capsize=1.5, lw=0.8, label=lb if i == 0 else None)
        axi.axhline(0, c="0.5", ls="--", lw=0.7); axi.set_xticks(range(4)); axi.set_xticklabels([labels[g] for g in ["ham", "otomatik_dik", "oracle_dik", "hizali"]], fontsize=7)
        axi.set_title(title, fontsize=8); axi.set_ylabel("Δ macro AUROC (photo − digital)")
    ax[0].legend(fontsize=6, frameon=False, loc="upper center", bbox_to_anchor=(1.1, -0.12), ncol=4)
    fig_.savefig(os.path.join(a.cikti, "q2_yon_figur.png")); print("figur kaydedildi")


if __name__ == "__main__":
    main()

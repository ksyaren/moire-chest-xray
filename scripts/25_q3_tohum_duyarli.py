"""
25_q3_tohum_duyarli.py - Q3 kosul karsilastirmalarinda EGITIM (tohum) belirsizligini de hesaba katan ek analiz.

15_q3_sonuclari.py'deki GA yalnizca test ornekleme belirsizligini verir (tohum ortalamasi sabit kabul edilir).
Burada ayrica:
  (1) hiyerarsik bootstrap: her tekrarda hastalar (eslesmis) VE her kosulun 5 tohumu yeniden orneklenir;
  (2) tohum duzeyinde Welch t-testi (her tohumun tam test AUROC'u bir gozlem, n=5 vs 5).
Tum 10 kosul cifti raporlanir (secici raporlama yok). Kalibrasyon hastalari cikarilir.
Calistirma: python scripts/25_q3_tohum_duyarli.py --runs runs --haric results/kalibrasyon_kumesi.csv --cikti results
Cikti: q3_tohum_duyarli.md / .csv
"""
import argparse, csv, itertools, os
import numpy as np
from scipy import stats
F = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
C = ["C0", "C1", "C2", "C3", "C4"]; S = range(5)

def wauc(y, p, W):
    """Agirlikli Mann-Whitney AUROC (esitlikler 1/2), W: (tekrar x n) hasta-bootstrap agirliklari."""
    m = ~np.isnan(y); y, p, W = y[m], p[m], W[:, m]
    o = np.argsort(p, kind="mergesort"); y, p, W = y[o], p[o], W[:, o]
    pos = W * (y == 1); neg = W * (y == 0)
    _, st = np.unique(p, return_index=True)
    gp = np.add.reduceat(pos, st, axis=1); gn = np.add.reduceat(neg, st, axis=1)
    cn = np.cumsum(gn, axis=1) - gn
    return (gp * (cn + 0.5 * gn)).sum(1) / (pos.sum(1) * neg.sum(1))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs"); ap.add_argument("--haric", required=True)
    ap.add_argument("--cikti", default="results"); ap.add_argument("--n_boot", type=int, default=2000)
    a = ap.parse_args()
    hp = {r["patient"] for r in csv.DictReader(open(a.haric, encoding="utf-8"))}
    load = lambda c, s: [r for r in csv.DictReader(open(os.path.join(a.runs, c, f"seed{s}", "tahminler_test.csv"), encoding="utf-8")) if r["patient"] not in hp]
    base = load("C0", 0); keys = [(r["source"], r["key"]) for r in base]
    P = {}
    for c in C:
        for s in S:
            R = load(c, s); assert [(r["source"], r["key"]) for r in R] == keys
            P[c, s] = np.array([[float(r["p_" + f]) for f in F] for r in R])
    Y = np.array([[float(r["y_" + f]) for f in F] for r in base])
    src = np.array([k[0] for k in keys]); key = np.array([k[1] for k in keys]); pat = np.array([r["patient"] for r in base])
    rng = np.random.default_rng(42); B = a.n_boot
    sidx = np.random.default_rng(7).integers(0, 5, size=(5, B, 5))
    dmap = {k: i for i, k in enumerate(key) if src[i] == "digital_train"}

    def table(ix, jx=None):
        up, inv = np.unique(pat[ix], return_inverse=True)
        cnt = rng.multinomial(len(up), np.ones(len(up)) / len(up), size=B)
        W = np.vstack([np.ones(len(up)), cnt])[:, inv].astype(float)
        M = np.zeros((5, 5, B + 1))
        for ci, c in enumerate(C):
            for s in S:
                v = [wauc(Y[ix, j], P[c, s][ix, j], W) for j in range(5)]
                if jx is not None: v = [v[j] - wauc(Y[jx, j], P[c, s][jx, j], W) for j in range(5)]
                M[ci, s] = np.mean(v, 0)
        return M

    rows = []
    for olcut, test in [("foto AUROC", "nokia"), ("foto AUROC", "iphone"), ("foto AUROC", "oneplus"), ("dijital AUROC", "digital_train"),
                        ("acik (foto - ayni dijital)", "nokia"), ("acik (foto - ayni dijital)", "iphone")]:
        ix = np.flatnonzero(src == test)
        jx = np.array([dmap[k] for k in key[ix]]) if olcut.startswith("acik") else None
        M = table(ix, jx); full, bs = M[:, :, 0], M[:, :, 1:]
        to = bs.mean(1); hi = np.stack([np.take_along_axis(bs[c], sidx[c].T, axis=0).mean(0) for c in range(5)])
        for b_, a_ in itertools.combinations(range(5), 2):
            q1 = np.percentile(to[a_] - to[b_], [2.5, 97.5]); q2 = np.percentile(hi[a_] - hi[b_], [2.5, 97.5])
            p = stats.ttest_ind(full[a_], full[b_], equal_var=False).pvalue
            rows.append(dict(olcut=olcut, test=test, karsilastirma=f"{C[a_]} - {C[b_]}", fark=f"{full[a_].mean() - full[b_].mean():+.4f}",
                             GA_test=f"[{q1[0]:+.3f}, {q1[1]:+.3f}]", GA_hiyerarsik=f"[{q2[0]:+.3f}, {q2[1]:+.3f}]",
                             hiyerarsik_sifiri_icermiyor="evet" if q2[0] > 0 or q2[1] < 0 else "hayir", welch_p=f"{p:.3f}"))
        print(test, olcut, "bitti")
    os.makedirs(a.cikti, exist_ok=True)
    with open(os.path.join(a.cikti, "q3_tohum_duyarli.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    L = ["# Q3 kosul farklari: test ve egitim (tohum) belirsizligi", "",
         f"Kalibrasyon hastalari ({len(hp)}) cikarildi. Makro AUROC (5 bulgu), 5 tohum ortalamasi. Bootstrap {B} tekrar, hasta duzeyinde, eslesmis.",
         "GA_test: yalnizca test ornekleme belirsizligi (15_q3_sonuclari.py ile ayni). GA_hiyerarsik: hastalar + tohumlar birlikte yeniden orneklenir.",
         "welch_p: tohum basina tam-test AUROC'lari (5 vs 5) uzerinde Welch t-testi. Tum 10 cift raporlanir; coklu karsilastirma duzeltmesi yapilmadi.", "",
         "| olcut | test | karsilastirma | fark | GA_test | GA_hiyerarsik | hiyerarsik_sifiri_icermiyor | welch_p |", "|---|---|---|---|---|---|---|---|"]
    L += ["| " + " | ".join(r.values()) + " |" for r in rows]
    open(os.path.join(a.cikti, "q3_tohum_duyarli.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")

if __name__ == "__main__":
    main()

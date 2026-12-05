"""
18_cikti_kontrol.py - Tum beklenen ciktilarin eksiksiz ve saglam uretildigini denetler.

Calistirma:  python 18_cikti_kontrol.py --runs <runs> [--veri <colab paketi>] [--kosullar C0 C1 C2 C3 C4] [--tohumlar 0 1 2]
             [--proje <proje klasoru>]   (Q1/Q3 tablo ve figurleri de denetlenir)
Cikti: ekrana ve <runs>/cikti_kontrol.md.  Her satir: GECTI / KALDI / EKSIK + neden.

Her kosu icin: dosyalar var mi; PNG'ler acilabiliyor ve bos degil mi; tahmin sayisi test kumesiyle ayni mi ve NaN yok mu;
bes test kaynagi da metriklerde var mi; sizinti kontrolu sifir mi; erken durdurma devreye girmis mi (max epoch'a
dayanmadan durmus mu); akil sagligi kosusunda test AUROC 0.4-0.6 arasinda mi.
"""
import argparse, csv, json, os
import numpy as np

RUN_FILES = ["config.json", "egitim_log.csv", "metrikler.json", "tahminler_test.csv", "en_iyi_model.pt",
             "ogrenme_egrisi.png", "roc_egrileri.png", "artirma_ornekleri.png"]
SOURCES = ["digital_valid", "oneplus", "digital_train", "nokia", "iphone"]
AGG = ["q3_tablo2.md", "q3_tablo3_delta.md", "q3_tablo3_karsilastirma.md", "q3_tablo_bulgu.md", "q3_egitim_ozeti.md",
       "q3_ana_figur.png", "q3_tohum_degiskenligi.png", "q3_ogrenme_egrileri_ozet.png"]
PROJ = ["results/veri_ozeti.md", "results/q1_ozet.md", "results/q3_banka_ozet.md", "figures/q1_teori_olcum.png",
        "figures/q1_spektrum.png", "figures/q1_siddet.png", "figures/q1_ornekler.png", "figures/q3_banka_dagilim.png",
        "figures/anlatim_3_boru_hatti.png", "figures/private/q1_simule_vs_gercek.png", "figures/private/q3_artirma_kosullari.png",
        "docs/degerlendirme_protokolu.md"]


def png_ok(p):
    try:
        import matplotlib.image as mpimg
        im = mpimg.imread(p)
        return (im.size > 0 and float(np.std(im)) > 1e-3), f"{im.shape[1]}x{im.shape[0]}"
    except Exception as e:
        return False, f"okunamadi: {e}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); ap.add_argument("--veri")
    ap.add_argument("--kosullar", nargs="*", default=["C0", "C1", "C2", "C3", "C4"]); ap.add_argument("--tohumlar", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--sonuclar", help="15_q3_sonuclari ciktilari (varsayilan: <runs>/../results)"); ap.add_argument("--proje")
    a = ap.parse_args(); L = []; n_fail = 0
    def rep(st, what, why=""):
        nonlocal n_fail
        n_fail += st != "GECTI"; L.append(f"| {st} | {what} | {why} |")
    n_test = len(list(csv.DictReader(open(os.path.join(a.veri, "test.csv"))))) if a.veri else None

    for k in a.kosullar:
        for s in a.tohumlar:
            d = os.path.join(a.runs, k, f"seed{s}"); name = f"{k}/seed{s}"
            if not os.path.exists(os.path.join(d, "metrikler.json")):
                rep("EKSIK", name, "kosu bitmemis veya hic baslamamis"); continue
            miss = [f for f in RUN_FILES if not os.path.exists(os.path.join(d, f))]
            if miss: rep("KALDI", name, "eksik dosya: " + ", ".join(miss))
            for f in RUN_FILES:
                if f.endswith(".png") and f not in miss:
                    ok, info = png_ok(os.path.join(d, f))
                    if not ok: rep("KALDI", f"{name}/{f}", info)
            m = json.load(open(os.path.join(d, "metrikler.json"))); cfg = json.load(open(os.path.join(d, "config.json")))
            problems = []
            ms = [x for x in SOURCES if x not in m["test"]]
            if ms: problems.append("metriklerde eksik kaynak: " + ",".join(ms))
            if any(v != 0 for v in cfg["sizinti_kontrolu"].values()): problems.append(f"sizinti {cfg['sizinti_kontrolu']}")
            if m["epoch_sayisi"] >= cfg["max_epoch"]: problems.append("max epoch'a dayandi (erken durdurma devreye girmedi)")
            rows = list(csv.DictReader(open(os.path.join(d, "tahminler_test.csv"))))
            if n_test and len(rows) != n_test: problems.append(f"tahmin sayisi {len(rows)} != test {n_test}")
            P = np.array([[float(r[c]) for c in r if c.startswith("p_")] for r in rows])
            if np.isnan(P).any() or P.min() < 0 or P.max() > 1: problems.append("tahminlerde NaN veya [0,1] disi")
            if cfg.get("alt_kume"): problems.append("alt_kume ile kosulmus (deneme kosusu)")
            rep("KALDI" if problems else "GECTI", name,
                "; ".join(problems) if problems else f"{m['epoch_sayisi']} epoch, en iyi {m['en_iyi_epoch']}, " +
                ", ".join(f"{x} {m['test'][x]['makro_auroc']:.3f}" for x in SOURCES))
    sd = os.path.join(a.runs, "kontrol", "C0_seed0_karisik", "metrikler.json")
    if os.path.exists(sd):
        m = json.load(open(sd)); v = [x["makro_auroc"] for x in m["test"].values()]
        ok = all(0.4 <= x <= 0.6 for x in v)
        rep("GECTI" if ok else "KALDI", "akil sagligi (karisik etiket)", "test AUROC " + ", ".join(f"{x:.2f}" for x in v) + (" (~0.5 beklenir)"))
    else:
        rep("EKSIK", "akil sagligi (karisik etiket)", "kontrol/C0_seed0_karisik yok")

    import re
    eski = [x for x in os.listdir(a.runs) if re.match(r"^C\d_seed\d+", x)]
    if eski: rep("KALDI", "klasor duzeni", "eski duz klasorler var (tasima hucresini calistir): " + ", ".join(sorted(eski)))
    res = a.sonuclar or os.path.join(os.path.dirname(os.path.abspath(a.runs)), "results")
    for f in AGG:
        p = os.path.join(res, f)
        if not os.path.exists(p): rep("EKSIK", f"toplu: {f}", f"{res} icinde yok (15_q3_sonuclari.py calistir)"); continue
        if f.endswith(".png"):
            ok, info = png_ok(p); rep("GECTI" if ok else "KALDI", f"toplu: {f}", info)
        else:
            rep("GECTI", f"toplu: {f}", f"{sum(1 for _ in open(p, encoding='utf-8')) - 2} satir")
    if a.proje:
        for f in PROJ:
            p = os.path.join(a.proje, f)
            if not os.path.exists(p): rep("EKSIK", f, ""); continue
            if f.endswith(".png"):
                ok, info = png_ok(p); rep("GECTI" if ok else "KALDI", f, info)
            else: rep("GECTI", f, "")

    out = ["# Cikti kontrolu", "", f"Sorun sayisi: **{n_fail}**", "", "| Durum | Oge | Ayrinti |", "|---|---|---|"] + L
    open(os.path.join(a.runs, "cikti_kontrol.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()

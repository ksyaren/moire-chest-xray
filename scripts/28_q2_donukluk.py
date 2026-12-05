"""
28_q2_donukluk.py - KESIF (sonuclar goruldukten sonra, Grad-CAM incelemesinde fark edildi): Nokia fotograflarinin yaklasik
yarisi rontgeni ~90 derece donuk gosteriyor. Bu alt grupta acik (foto - dijital) TorchXRayVision ve Q3 modelleri icin ayri raporlanir.
Donukluk, 22_hizalama_olcum.py homografisinin donme acisindan (|aci| > 45 derece) belirlenir; yalnizca hizalamasi kabul edilen
fotograflar, kalibrasyon hastalari haric. Moire alt gruplariyla capraz dagilim da verilir (karistiricilik kontrolu).
Calistirma: python scripts/28_q2_donukluk.py --tahmin results/q2_txrv_tahminler.csv --test data/colab/test.csv \
   --olcum results/olcum_test.csv --homografi results/olcum_test_homografi_320.npz --esik results/moire_skoru_esik.json \
   --haric results/kalibrasyon_kumesi.csv --runs runs --cikti results/q2
"""
import argparse, csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
spec = importlib.util.spec_from_file_location("q2", os.path.join(os.path.dirname(os.path.abspath(__file__)), "27_q2_analiz.py"))
q2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(q2)
F, macro, weights, ci, lab = q2.F, q2.macro, q2.weights, q2.ci, q2.lab

ap = argparse.ArgumentParser()
for k in ("tahmin", "test", "olcum", "homografi", "esik", "haric", "runs"): ap.add_argument("--" + k, required=True)
ap.add_argument("--cikti", default="results/q2"); ap.add_argument("--n_boot", type=int, default=2000)
a = ap.parse_args(); os.makedirs(a.cikti, exist_ok=True)
esik = json.load(open(a.esik))["esik"]; H = dict(np.load(a.homografi))
hp = {r["patient"] for r in csv.DictReader(open(a.haric, encoding="utf-8"))}
T = {(r["source"], r["key"]): r for r in csv.DictReader(open(a.test, encoding="utf-8"))}
O = {(r["source"], r["key"]): r for r in csv.DictReader(open(a.olcum)) if r["hizalama_ok"] == "1"}
pred = {(r["model"], r["goruntu"], r["source"], r["key"]): [float(r["p_" + f]) for f in F] for r in csv.DictReader(open(a.tahmin, encoding="utf-8"))}
Q = {}
for c in q2.COND:
    for s in range(5):
        for r in csv.DictReader(open(os.path.join(a.runs, c, f"seed{s}", "tahminler_test.csv"), encoding="utf-8")):
            Q[(c, s, r["source"], r["key"])] = [float(r["p_" + f]) for f in F]
L = ["# KESIF: ~90 derece donuk fotograflar (sonuclar goruldukten sonra eklendi)", "",
     "Donuk = homografinin donme acisi |aci| > 45 derece. Kalibrasyon hastalari haric; hizalamasi kabul edilen fotograflar.",
     "Acik = makro AUROC(foto) - makro AUROC(ayni rontgenin dijitali), %95 GA hasta duzeyinde eslesmis bootstrap (Q3: 5 tohum ortalamasi, test belirsizligi).", ""]
rng = np.random.default_rng(42)
for ph in ("nokia", "iphone", "oneplus"):
    ks = np.array(sorted(k for (s, k) in O if s == ph and T[(s, k)]["patient"] not in hp))
    ang = np.array([np.degrees(np.arctan2(H[f"{ph}|{k}"][1, 0], H[f"{ph}|{k}"][0, 0])) for k in ks]); rot = np.abs(ang) > 45
    mo = np.array([float(O[(ph, k)]["siddet"]) > esik for k in ks])
    L.append(f"## {ph}: {len(ks)} foto, donuk {rot.sum()} (%{100 * rot.mean():.1f}); donuk oran moire'li %{100 * rot[mo].mean():.1f}, moire'siz %{100 * rot[~mo].mean():.1f}")
    if rot.sum() < 30: L.append(""); continue
    Y = np.array([[lab(T[(ph, k)][f + "_raw"]) for f in F] for k in ks]); pats = np.array([T[(ph, k)]["patient"] for k in ks])
    W = weights(pats, a.n_boot, rng); dig = q2.DIG[ph]
    L += ["", "| model | ham foto, donuk | ham foto, duz | hizali foto, donuk | hizali foto, duz |", "|---|---|---|---|---|"]
    def gap(get_f, get_d, sel): return macro(Y[sel], np.array([get_f(k) for k in ks[sel]]), W[:, sel]) - macro(Y[sel], np.array([get_d(k) for k in ks[sel]]), W[:, sel])
    cells = []
    for g in ("foto_ham", "foto_hizali"):
        for sel in (rot, ~rot):
            v = np.mean([gap(lambda k: pred[(m, g, ph, k)], lambda k: pred[(m, "dijital", ph, k)], sel) for m in q2.MODELS], 0)
            cells.append(f"{v[0]:+.3f} {ci(v)}")
    L.append("| TorchXRayVision (3 model ort.) | " + " | ".join(cells) + " |")
    for c in q2.COND:
        cells = []
        for sel in (rot, ~rot):
            v = np.mean([gap(lambda k: Q[(c, s, ph, k)], lambda k: Q[(c, s, dig, k)], sel) for s in range(5)], 0)
            cells.append(f"{v[0]:+.3f} {ci(v)}")
        L.append(f"| Q3 {c} | " + " | ".join(cells) + " | - | - |")
    L.append("")
open(os.path.join(a.cikti, "q2_donukluk.md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))

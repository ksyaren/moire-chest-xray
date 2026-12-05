"""
20_kalibrasyon_kumesi.py - Simulator/banka kalibrasyonu ve moire skoru dogrulamasi icin ~200 fotografLIK ayri kume.

Kural (docs/degerlendirme_protokolu.md): hasta duzeyinde rastgele secim (tohum 42); her hastadan TEK fotograf;
Nokia ve iPhone fotograflarindan, orijinali bulunan FRONTAL fotograflar; telefonlar test kumesindeki oranlariyla.
Bu hastalarin TUM fotograflari Q3 test analizinden cikarilir (15_q3_sonuclari.py --haric).
Cikti: results/kalibrasyon_kumesi.csv (key, source, patient, path, orig_path)
Calistirma: python scripts\\20_kalibrasyon_kumesi.py
"""
import csv, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 200
rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "data", "splits.csv"), encoding="utf-8"))
        if r["split"] == "test" and r["excluded"] == "0" and r["source"] in ("nokia", "iphone") and r["orig_path"]]
rng = np.random.default_rng(42)
by_phone = {ph: [r for r in rows if r["source"] == ph] for ph in ("nokia", "iphone")}
n_pat = {ph: len({r["patient"] for r in v}) for ph, v in by_phone.items()}
quota = {"nokia": round(N * n_pat["nokia"] / sum(n_pat.values()))}; quota["iphone"] = N - quota["nokia"]
chosen, used = [], set()
for ph in ("nokia", "iphone"):
    pats = sorted({r["patient"] for r in by_phone[ph]} - used)
    for p in rng.permutation(pats)[:quota[ph]]:
        cand = sorted((r for r in by_phone[ph] if r["patient"] == p), key=lambda r: r["key"])
        chosen.append(cand[int(rng.integers(len(cand)))]); used.add(p)
out = os.path.join(ROOT, "results", "kalibrasyon_kumesi.csv")
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["key", "source", "patient", "path", "orig_path"])
    for r in chosen: w.writerow([r["key"], r["source"], r["patient"], r["path"], r["orig_path"]])
hp = {r["patient"] for r in chosen}
excl = [r for r in rows if r["patient"] in hp]
print(f"Kalibrasyon kumesi: {len(chosen)} fotograf, {len(hp)} hasta (Nokia {quota['nokia']}, iPhone {quota['iphone']})")
print(f"Bu hastalarin testteki toplam foto sayisi (Q3'ten cikarilacak): {len(excl)}")
print(f"Kalan Q3 test fotografi: Nokia {sum(r['source']=='nokia' and r['patient'] not in hp for r in rows)}, "
      f"iPhone {sum(r['source']=='iphone' and r['patient'] not in hp for r in rows)}")
print("Yazildi:", out)

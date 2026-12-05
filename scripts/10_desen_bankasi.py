"""
10_desen_bankasi.py - C4 icin fiziksel moire desen bankasi (duz beyaz ekran simulasyonu).

Calistirma:  python scripts\\10_desen_bankasi.py --n 500 --paralel 3
             (kaldigi yerden devam eder; tohum i -> desen i, tamamen tekrarlanabilir)
Cikti:       bank/physical/desen_XXXX.npy  (float16, 400x400, ortalama 0 carpimsal modulasyon)
             results/q3_banka_parametreleri.csv  (her desenin a, theta, psf, fill, tilt, jpeg_q, std)
Parametre araliklari (PROJE_BAGLAMI 5.1): a 1.3-3.5, theta +-10, psf 0.2-0.6, fill 0.6-0.9, tilt 0-0.03, JPEG 70-95.
"""
import argparse, csv, os, sys, time
from multiprocessing import Pool
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
OUT = os.path.join(ROOT, "bank", "physical")

def one(i):
    from moire_aug import physical_pattern
    f = os.path.join(OUT, f"desen_{i:04d}.npy")
    rng = np.random.default_rng(1000 + i)
    m, p = physical_pattern(rng)
    np.save(f, m.astype(np.float16))
    return dict(i=i, **{k: (round(float(v), 4) if not isinstance(v, int) else v) for k, v in p.items()}, std=round(float(m.std()), 5))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=500); ap.add_argument("--paralel", type=int, default=3)
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    pcsv = os.path.join(ROOT, "results", "q3_banka_parametreleri.csv")
    done = {}
    if os.path.exists(pcsv):
        done = {int(r["i"]): r for r in csv.DictReader(open(pcsv))}
    todo = [i for i in range(a.n) if not (i in done and os.path.exists(os.path.join(OUT, f"desen_{i:04d}.npy")))]
    print(f"{len(done)} hazir, {len(todo)} uretilecek"); t = time.time()
    rows = list(done.values())
    with Pool(a.paralel) as pool:
        for k, r in enumerate(pool.imap_unordered(one, todo), 1):
            rows.append(r)
            if k % 20 == 0 or k == len(todo):
                rows.sort(key=lambda r: int(r["i"]))
                with open(pcsv, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
                el = time.time() - t
                print(f"  {k}/{len(todo)}  {el/60:.1f} dk, kalan ~{el/k*(len(todo)-k)/60:.0f} dk", flush=True)
    s = np.array([float(r["std"]) for r in rows])
    print(f"Bitti: {len(rows)} desen. std medyan {np.median(s):.3f}, %10-%90: {np.percentile(s,10):.3f}-{np.percentile(s,90):.3f}")

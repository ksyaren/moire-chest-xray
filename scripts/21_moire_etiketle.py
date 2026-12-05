"""
21_moire_etiketle.py - Kalibrasyon kumesindeki 200 fotografi elle etiketleme (moire var mi?).

Calistirma:  python scripts\\21_moire_etiketle.py
Tuslar (pencere seciliyken):
    0 = moire YOK        1 = HAFIF moire (yakindan bakinca)      2 = BELIRGIN moire (ilk bakista)
    u = emin degilim     b = bir onceki fotografa don           q = kaydet ve cik (sonra kaldigin yerden devam)
Ekran: solda fotografin tamami; sagda iki yakin plan (piksel piksel, buyutulmus). Moire: duzenli, renkli/gri,
dalgali veya cizgili bantlar; rontgenin kendi dokusundan (kaburga, damar) farkli, goruntunun genelinde tekrar eder.

Tarafsizlik: telefon adi GOSTERILMEZ, sira karistirilmistir (tohum 7), otomatik moire skoru hicbir yerde gosterilmez.
Her tus basiminda kaydeder: results/moire_labels_kalibrasyon.csv (key, source, patient, label, zaman). Depoya girmez.
"""
import csv, os, sys, time
import numpy as np, cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIST = os.path.join(ROOT, "results", "kalibrasyon_kumesi.csv")
OUT = os.path.join(ROOT, "results", "moire_labels_kalibrasyon.csv")
KEYS = {"0": 0, "1": 1, "2": 2, "u": -1}


class Etiketleyici:
    def __init__(self):
        self.items = list(csv.DictReader(open(LIST, encoding="utf-8")))
        order = np.random.default_rng(7).permutation(len(self.items))
        self.items = [self.items[i] for i in order]
        self.labels = {}
        if os.path.exists(OUT):
            for r in csv.DictReader(open(OUT, encoding="utf-8")): self.labels[(r["source"], r["key"])] = r
        self.i = next((k for k, it in enumerate(self.items) if (it["source"], it["key"]) not in self.labels), len(self.items))

    def save(self):
        with open(OUT, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["key", "source", "patient", "label", "zaman"]); w.writeheader()
            for it in self.items:
                r = self.labels.get((it["source"], it["key"]))
                if r: w.writerow(r)

    def key(self, k):
        """Tus isle. Dondurur: 'devam' / 'bitti' / 'cik'."""
        if k in KEYS and self.i < len(self.items):
            it = self.items[self.i]
            self.labels[(it["source"], it["key"])] = dict(key=it["key"], source=it["source"], patient=it["patient"],
                                                          label=KEYS[k], zaman=time.strftime("%Y-%m-%d %H:%M:%S"))
            self.save(); self.i += 1
            return "bitti" if self.i >= len(self.items) else "devam"
        if k == "b" and self.i > 0: self.i -= 1; return "devam"
        if k == "q": self.save(); return "cik"
        return "devam"

    def draw(self, fig, axs):
        it = self.items[self.i]
        img = cv2.imread(os.path.join(ROOT, it["path"]), cv2.IMREAD_COLOR)[..., ::-1]
        h, w = img.shape[:2]; s = min(h, w) // 5
        crops = [img[h // 2 - s // 2:h // 2 + s // 2, w // 2 - s // 2:w // 2 + s // 2],
                 img[int(h * 0.62):int(h * 0.62) + s, int(w * 0.25):int(w * 0.25) + s]]
        for ax in axs: ax.clear(); ax.axis("off")
        axs[0].imshow(img); axs[0].set_title("fotografin tamami", fontsize=9)
        axs[1].imshow(crops[0], interpolation="nearest"); axs[1].set_title("yakin plan: merkez", fontsize=9)
        axs[2].imshow(crops[1], interpolation="nearest"); axs[2].set_title("yakin plan: sol alt", fontsize=9)
        done = len(self.labels)
        mevcut = self.labels.get((it["source"], it["key"]))
        fig.suptitle(f"[{self.i + 1}/{len(self.items)}]  etiketlenen: {done}" + (f"   (bu foto: {mevcut['label']})" if mevcut else "") +
                     "\n0 = yok   1 = hafif   2 = belirgin   u = emin degilim   b = geri   q = kaydet ve cik", fontsize=10)
        fig.canvas.draw_idle()


def main():
    import matplotlib.pyplot as plt
    E = Etiketleyici()
    if E.i >= len(E.items):
        print(f"Hepsi etiketlenmis ({len(E.labels)}). Dosya: {OUT}"); return
    fig, axs = plt.subplots(1, 3, figsize=(15, 6.5), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    def on_key(ev):
        r = E.key(ev.key)
        if r == "devam": E.draw(fig, axs)
        else:
            print(f"Kaydedildi: {len(E.labels)}/{len(E.items)} etiket -> {OUT}" + ("" if r == "bitti" else "  (tekrar calistir: kaldigin yerden devam)"))
            plt.close(fig)
    fig.canvas.mpl_connect("key_press_event", on_key)
    for k in [k for k in plt.rcParams if k.startswith("keymap.")]: plt.rcParams[k] = []   # matplotlib'in kendi kisayollari karismasin
    E.draw(fig, axs); plt.show()


if __name__ == "__main__":
    main()

"""
19_zip_paket.py - data/colab klasorunu Drive'a yuklenecek TEK dosyaya cevirir: data/moire_colab_paket.zip
(sikistirma yok: goruntu dizileri zaten sikistirilamaz; zip hizli olusur ve Colab'da hizli acilir).
Calistirma:  python scripts\\19_zip_paket.py
Sonra:       data\\moire_colab_paket.zip  ->  Google Drive: MyDrive/moire-chest-xray/
"""
import os, sys, time, zipfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data = os.path.join(ROOT, "data"); src = os.path.join(data, "colab")
out = os.path.join(data, "moire_colab_paket.zip"); tmp = out + ".tmp"
if not os.path.exists(os.path.join(src, "manifest.json")): sys.exit("Once: python scripts\\14_colab_paketi.py")
t = time.time()
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
    for dp, _, fs in os.walk(src):
        if "__pycache__" in dp: continue
        for f in sorted(fs):
            p = os.path.join(dp, f); z.write(p, os.path.relpath(p, data).replace(os.sep, "/"))
            print(f"  {os.path.relpath(p, data)}  ({os.path.getsize(p)/1e6:.0f} MB, {time.time()-t:.0f} s)", flush=True)
with zipfile.ZipFile(tmp) as z:
    bad = z.testzip()
    if bad: sys.exit(f"Zip dogrulamasi basarisiz: {bad}")
    n = len(z.infolist())
os.replace(tmp, out)
print(f"Tamam: {out}  ({os.path.getsize(out)/1e9:.2f} GB, {n} dosya, CRC kontrolu gecti, {time.time()-t:.0f} s)")

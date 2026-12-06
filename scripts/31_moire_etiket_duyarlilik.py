"""
31_moire_etiket_duyarlilik.py - Olcum hatasina karsi duyarlilik analizi (sonuclar goruldukten sonra eklendi).
(1) Moire gruplari olcum yerine ELLE ETIKETLERLE (kalibrasyon kumesi, 0 = yok, 1-2 = var; -1 haric) tanimlanir;
    acik (foto - dijital) TXRV (ham/hizali) ve Q3 C0/C1/C4 (ham/otomatik dik) icin karsilastirilir. Hasta bootstrap.
(2) Olcumle siniflamanin zayiflatma katsayisi (PPV + NPV - 1), elle etiketlere gore.
Calistirma: python scripts/31_moire_etiket_duyarlilik.py [proje_koku]   (cikti ekrana; results/q2/q2_etiket_duyarlilik.md'ye kaydedin)
"""
import importlib.util,csv,json,numpy as np
import os,sys
HERE=os.path.dirname(os.path.abspath(__file__))
spec=importlib.util.spec_from_file_location("q2",os.path.join(HERE,"27_q2_analiz.py")); q2=importlib.util.module_from_spec(spec); spec.loader.exec_module(q2)
F,macro,weights,lab,ci=q2.F,q2.macro,q2.weights,q2.lab,q2.ci
U=sys.argv[1] if len(sys.argv)>1 else os.path.dirname(HERE)
L={(r["source"],r["key"]):int(r["label"]) for r in csv.DictReader(open(f"{U}/results/moire_labels_kalibrasyon.csv",encoding="utf-8"))}
T={(r["source"],r["key"]):r for r in csv.DictReader(open(f"{U}/data/colab/test.csv",encoding="utf-8"))}
O={(r["source"],r["key"]):r for r in csv.DictReader(open(f"{U}/results/olcum_test.csv")) if r["hizalama_ok"]=="1"}
K={(r["source"],r["key"]):int(r["k_oracle"]) for r in csv.DictReader(open(f"{U}/results/yon/yon_k.csv"))}
esik=json.load(open(f"{U}/results/moire_skoru_esik.json"))["esik"]
P={}
for r in csv.DictReader(open(f"{U}/results/q2_txrv_tahminler.csv")): P[("tx_"+r["model"],r["goruntu"],r["source"],r["key"])]=[float(r["p_"+f]) for f in F]
for r in csv.DictReader(open(f"{U}/results/yon/yon_tahminler.csv",encoding="utf-8")): P[(r["model"],r["goruntu"],r["source"],r["key"])]=[float(r["p_"+f]) for f in F]
for c in ["C0","C1","C4"]:
    for s in range(5):
        for r in csv.DictReader(open(f"{U}/runs/{c}/seed{s}/tahminler_test.csv",encoding="utf-8")):
            if r["source"]=="digital_train": P[(f"{c}_seed{s}","dijital","digital_train",r["key"])]=[float(r["p_"+f]) for f in F]
items=[k for k in L if L[k]>=0 and k in O]
src=np.array([k[0] for k in items]); key=[k[1] for k in items]
Y=np.array([[lab(T[k][f+"_raw"]) for f in F] for k in items]); pats=np.array([T[k]["patient"] for k in items])
mo=np.array([L[k]>=1 for k in items]); rot=np.array([K[k]!=0 for k in items]); meas=np.array([float(O[k]["siddet"])>esik for k in items])
print("n",len(items),"moireli",mo.sum(),"donuk orani moireli %.2f moiresiz %.2f"%(rot[mo].mean(),rot[~mo].mean()), "telefon",dict(zip(*np.unique(src,return_counts=True))))
W=weights(pats,2000,np.random.default_rng(3))
def gapm(model_f,model_d,sel):
    return macro(Y[sel],np.array([P[model_f(k)] for k in np.array(items,dtype=object)[sel]]),W[:,sel])-macro(Y[sel],np.array([P[model_d(k)] for k in np.array(items,dtype=object)[sel]]),W[:,sel])
it=np.empty(len(items),dtype=object); it[:]=items
def gap(fk,dk,sel): return macro(Y[sel],np.array([P[fk(k)] for k in it[sel]]),W[:,sel])-macro(Y[sel],np.array([P[dk(k)] for k in it[sel]]),W[:,sel])
res={}
for nm,fk,dk in [
 ("TXRV ham",lambda m:lambda k:("tx_"+m,"foto_ham",k[0],k[1]),lambda m:lambda k:("tx_"+m,"dijital",k[0],k[1])),
 ("TXRV hizali",lambda m:lambda k:("tx_"+m,"foto_hizali",k[0],k[1]),lambda m:lambda k:("tx_"+m,"dijital",k[0],k[1]))]:
    for g,sel in (("moireli",mo),("moiresiz",~mo)):
        res[(nm,g)]=np.mean([gap(fk(m),dk(m),sel) for m in ["nih","pc","mimic_nb"]],0)
for c in ["C0","C1","C4"]:
    for how in ["ham","otomatik_dik"]:
        for g,sel in (("moireli",mo),("moiresiz",~mo)):
            res[(f"Q3 {c} {how}",g)]=np.mean([gap(lambda k,s=s:(f"{c}_seed{s}",how,k[0],k[1]),lambda k,s=s:(f"{c}_seed{s}","dijital","digital_train",k[1]),sel) for s in range(5)],0)
names=sorted({n for n,_ in res},key=lambda x:list(dict.fromkeys(n for n,_ in res)).index(x))
for n in dict.fromkeys(n for n,_ in res):
    a,b=res[(n,"moireli")],res[(n,"moiresiz")]
    print(f"{n:22} moireli {a[0]:+.3f} {ci(a)}  moiresiz {b[0]:+.3f} {ci(b)}  fark {a[0]-b[0]:+.3f} {ci(a-b)}")
# olcum hata duzeltme katsayisi
ppv=mo[meas].mean(); npv=(~mo[~meas]).mean(); print("PPV %.3f NPV %.3f -> zayiflama katsayisi %.3f"%(ppv,npv,ppv+npv-1))

# Olcum hatasina karsi duyarlilik: elle etiketlerle moire gruplari (kalibrasyon kumesi)

SONUCLAR GORULDUKTEN SONRA eklenen duyarlilik analizi. Acik = makro AUROC(foto) - makro AUROC(dijital); [%95 GA], hasta bootstrap.

```
n 192 moireli 114 donuk orani moireli 0.50 moiresiz 0.33 telefon {np.str_('iphone'): np.int64(34), np.str_('nokia'): np.int64(158)}
TXRV ham               moireli -0.110 [-0.159, -0.063]  moiresiz -0.102 [-0.158, -0.048]  fark -0.008 [-0.080, +0.066]
TXRV hizali            moireli -0.017 [-0.042, +0.009]  moiresiz -0.000 [-0.041, +0.050]  fark -0.017 [-0.071, +0.031]
Q3 C0 ham              moireli -0.125 [-0.168, -0.082]  moiresiz -0.099 [-0.166, -0.032]  fark -0.026 [-0.110, +0.054]
Q3 C0 otomatik_dik     moireli -0.026 [-0.044, -0.009]  moiresiz -0.049 [-0.099, +0.007]  fark +0.023 [-0.037, +0.075]
Q3 C1 ham              moireli -0.124 [-0.177, -0.074]  moiresiz -0.076 [-0.131, -0.018]  fark -0.048 [-0.126, +0.028]
Q3 C1 otomatik_dik     moireli -0.018 [-0.047, +0.008]  moiresiz -0.028 [-0.061, +0.005]  fark +0.010 [-0.035, +0.052]
Q3 C4 ham              moireli -0.120 [-0.173, -0.069]  moiresiz -0.076 [-0.131, -0.024]  fark -0.043 [-0.122, +0.032]
Q3 C4 otomatik_dik     moireli -0.013 [-0.042, +0.012]  moiresiz -0.040 [-0.093, +0.005]  fark +0.026 [-0.027, +0.085]
PPV 0.867 NPV 0.615 -> zayiflama katsayisi 0.482
```

Zayiflatma katsayisi ile duzeltme (ana olcum analizi, Nokia ham, TXRV): gozlenen fark +0.013 [-0.017, +0.044] / 0.482 ~ +0.027 [-0.035, +0.091] (yaklasik).

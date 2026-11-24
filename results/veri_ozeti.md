# Veri ozeti ve denetim

splits.csv MD5: `7c1d18458e61d3e99b7fa53f1f60cf8a` · bolme tohumu 42 · dogrulama orani %10 (hasta bazinda)

## Tablo 1

| Kume | Goruntu | Hasta | Yas ort±ss | Kadin % | AP % | Atelectasis +/? % | Cardiomegaly +/? % | Consolidation +/? % | Edema +/? % | Pleural Effusion +/? % |
|---|---|---|---|---|---|---|---|---|---|---|
| Egitim (train) | 26994 | 18229 | 60.8±17.9 | 41.6 | 84.6 | 15.9 / 15.9 | 13.9 / 1.7 | 6.4 / 12.4 | 26.3 / 5.9 | 41.8 / 3.2 |
| Dogrulama (val) | 3006 | 2026 | 60.3±17.1 | 41.3 | 84.3 | 16.2 / 15.3 | 14.3 / 1.9 | 5.6 / 11.6 | 27.8 / 5.5 | 42.1 / 3.1 |
| Test - Nokia foto | 2036 | 1225 | 61.0±17.9 | 37.3 | 86.0 | 16.2 / 16.1 | 12.1 / 3.4 | 5.1 / 13.5 | 26.7 / 5.9 | 40.8 / 5.5 |
| Test - iPhone foto | 847 | 295 | 59.2±18.0 | 35.4 | 84.1 | 15.5 / 16.3 | 10.2 / 3.9 | 6.4 / 13.6 | 24.2 / 5.0 | 39.4 / 5.7 |
| Test - OnePlus foto | 202 | 200 | 60.8±18.4 | 46.5 | 83.7 | 37.1 / 0.0 | 32.7 / 0.0 | 15.8 / 0.0 | 20.8 / 0.0 | 31.7 / 0.0 |
| Test - dijital (valid) | 202 | 200 | 60.8±18.4 | 46.5 | 83.7 | 37.1 / 0.0 | 32.7 / 0.0 | 15.8 / 0.0 | 20.8 / 0.0 | 31.7 / 0.0 |
| Test - dijital (foto orijinalleri) | 2697 | 1405 | 60.7±17.9 | 37.0 | 85.5 | 16.1 / 16.4 | 11.6 / 3.6 | 5.5 / 13.8 | 26.1 / 5.6 | 40.3 / 5.5 |

`+/? %` = pozitif / belirsiz (-1) orani, ham etiketlerden. Yas, cinsiyet, AP/PA CheXpert Plus meta verisinden.

## Denetimler

- **Hasta duzeyinde kesisim:** {'train-val': 0, 'train-test': 0, 'val-test': 0} — GECTI
- **Birden fazla kumede gorunen goruntu:** 0 — GECTI
- **Egitim/val'de frontal olmayan veya meta'sizi:** 0 — GECTI
- **Test etiketi (CheXphoto) ile CheXpert Plus uyumu (kesin etiketler):** {'Atelectasis': '0.948 (n=462)', 'Cardiomegaly': '0.977 (n=444)', 'Consolidation': '0.964 (n=478)', 'Edema': '0.966 (n=967)', 'Pleural Effusion': '0.978 (n=1559)'}
- **Hem Nokia hem iPhone ile cekilmis rontgen:** 186

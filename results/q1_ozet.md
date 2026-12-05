# Q1 ozeti: simulator ve aliasing teorisi

Izgara: a = 1.3-3.5 (0.2 adim), theta = 0/2/5/10 derece, PSF sigma = 0.4; her durumda en guclu 6 tepe. FFT kutusu = 1/512 devir/piksel.

| Tepeler | n | Teoriye 1 kutu icinde | Medyan uzaklik (kutu) | %90 yuzdelik (kutu) |
|---|---|---|---|---|
| En guclu 2 | 96 | %97.9 | 0.41 | 0.60 |
| En guclu 6 | 288 | %70.8 | 0.47 | 91.42 |

Tepe sirasina gore teoriyle eslesme orani (1 kutu icinde):

| Sira | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Oran | %98 | %98 | %90 | %90 | %25 | %25 |

Zayif tepeler (5-6. sira) cogunlukla teorinin kapsamadigi yuksek dereceli/karisim bilesenleridir; en guclu tepeler teoriyle eslesir.

## Moire siddeti (std/ortalama, theta = 4 derece)

| a | PSF 0.2 | PSF 0.4 | PSF 0.6 |
|---|---|---|---|
| 1.0 | 0.004 | 0.004 | 0.004 |
| 1.5 | 0.034 | 0.015 | 0.003 |
| 2.0 | 0.114 | 0.057 | 0.016 |
| 2.1 | 0.119 | 0.056 | 0.025 |
| 2.5 | 0.105 | 0.057 | 0.027 |
| 3.0 | 0.069 | 0.031 | 0.020 |
| 3.5 | 0.046 | 0.034 | 0.024 |

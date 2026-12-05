# Q2: moire'li ve moire'siz fotograflarda acik (foto - ayni rontgenin dijitali), TorchXRayVision 3 model ortalamasi

Moire'li: olculen siddet > 0.000745 (kalibrasyon kumesinde Youden J, onceden sabit). Negatif fark = moire'li fotograflarda kayip daha buyuk.
Ana analiz: kalibrasyon hastalari haric. Protokol geregi dahil hali de verildi. Alt gruplar yalnizca moire bakimindan degil,
baska fotograf ozellikleri bakimindan da farkli olabilir (gozlemsel karsilastirma).

| kalibrasyon | telefon | foto | n_moireli | n_moiresiz | acik_moireli | acik_moiresiz | fark_moireli_eksi_moiresiz | GA_sifiri_icermiyor |
|---|---|---|---|---|---|---|---|---|
| haric | nokia | ham | 825 | 898 | -0.087 [-0.108, -0.067] | -0.100 [-0.123, -0.079] | +0.013 [-0.017, +0.044] | hayir |
| haric | nokia | hizali | 825 | 898 | -0.022 [-0.033, -0.011] | -0.031 [-0.043, -0.019] | +0.009 [-0.007, +0.025] | hayir |
| haric | iphone | ham | 101 | 496 | -0.047 [-0.108, +0.006] | -0.059 [-0.083, -0.034] | +0.011 [-0.050, +0.070] | hayir |
| haric | iphone | hizali | 101 | 496 | -0.038 [-0.086, +0.008] | -0.034 [-0.055, -0.010] | -0.005 [-0.052, +0.037] | hayir |
| haric | oneplus | ham | 133 | 69 | -0.130 [-0.166, -0.093] | -0.125 [-0.189, -0.061] | -0.005 [-0.079, +0.069] | hayir |
| haric | oneplus | hizali | 133 | 69 | -0.076 [-0.105, -0.049] | -0.008 [-0.050, +0.037] | -0.068 [-0.123, -0.018] | evet |
| dahil | nokia | ham | 952 | 1073 | -0.091 [-0.111, -0.073] | -0.098 [-0.117, -0.079] | +0.007 [-0.020, +0.034] | hayir |
| dahil | nokia | hizali | 952 | 1073 | -0.020 [-0.030, -0.010] | -0.029 [-0.039, -0.019] | +0.009 [-0.006, +0.024] | hayir |
| dahil | iphone | ham | 134 | 628 | -0.035 [-0.087, +0.010] | -0.052 [-0.074, -0.030] | +0.017 [-0.033, +0.063] | hayir |
| dahil | iphone | hizali | 134 | 628 | -0.032 [-0.068, +0.001] | -0.028 [-0.046, -0.010] | -0.004 [-0.040, +0.028] | hayir |
| dahil | oneplus | ham | 133 | 69 | -0.130 [-0.168, -0.092] | -0.125 [-0.193, -0.063] | -0.005 [-0.080, +0.075] | hayir |
| dahil | oneplus | hizali | 133 | 69 | -0.076 [-0.103, -0.048] | -0.008 [-0.049, +0.040] | -0.068 [-0.124, -0.019] | evet |

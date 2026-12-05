# Q3 kosul farklari: test ve egitim (tohum) belirsizligi

Kalibrasyon hastalari (200) cikarildi. Makro AUROC (5 bulgu), 5 tohum ortalamasi. Bootstrap 2000 tekrar, hasta duzeyinde, eslesmis.
GA_test: yalnizca test ornekleme belirsizligi (15_q3_sonuclari.py ile ayni). GA_hiyerarsik: hastalar + tohumlar birlikte yeniden orneklenir.
welch_p: tohum basina tam-test AUROC'lari (5 vs 5) uzerinde Welch t-testi. Tum 10 cift raporlanir; coklu karsilastirma duzeltmesi yapilmadi.

| olcut | test | karsilastirma | fark | GA_test | GA_hiyerarsik | hiyerarsik_sifiri_icermiyor | welch_p |
|---|---|---|---|---|---|---|---|
| foto AUROC | nokia | C1 - C0 | +0.0066 | [-0.000, +0.013] | [-0.006, +0.019] | hayir | 0.235 |
| foto AUROC | nokia | C2 - C0 | +0.0041 | [-0.004, +0.012] | [-0.009, +0.016] | hayir | 0.368 |
| foto AUROC | nokia | C3 - C0 | +0.0082 | [+0.002, +0.014] | [-0.003, +0.020] | hayir | 0.079 |
| foto AUROC | nokia | C4 - C0 | +0.0135 | [+0.006, +0.021] | [+0.002, +0.025] | evet | 0.006 |
| foto AUROC | nokia | C2 - C1 | -0.0025 | [-0.009, +0.005] | [-0.016, +0.011] | hayir | 0.677 |
| foto AUROC | nokia | C3 - C1 | +0.0015 | [-0.004, +0.007] | [-0.011, +0.014] | hayir | 0.794 |
| foto AUROC | nokia | C4 - C1 | +0.0069 | [+0.001, +0.012] | [-0.005, +0.020] | hayir | 0.242 |
| foto AUROC | nokia | C3 - C2 | +0.0041 | [-0.003, +0.012] | [-0.010, +0.018] | hayir | 0.439 |
| foto AUROC | nokia | C4 - C2 | +0.0094 | [+0.003, +0.016] | [-0.003, +0.022] | hayir | 0.081 |
| foto AUROC | nokia | C4 - C3 | +0.0054 | [+0.000, +0.011] | [-0.006, +0.017] | hayir | 0.259 |
| foto AUROC | iphone | C1 - C0 | +0.0116 | [+0.004, +0.020] | [-0.001, +0.025] | hayir | 0.023 |
| foto AUROC | iphone | C2 - C0 | +0.0149 | [+0.006, +0.025] | [-0.001, +0.030] | hayir | 0.022 |
| foto AUROC | iphone | C3 - C0 | +0.0066 | [-0.001, +0.015] | [-0.008, +0.023] | hayir | 0.318 |
| foto AUROC | iphone | C4 - C0 | +0.0132 | [+0.005, +0.023] | [-0.000, +0.029] | hayir | 0.021 |
| foto AUROC | iphone | C2 - C1 | +0.0033 | [-0.003, +0.010] | [-0.011, +0.016] | hayir | 0.496 |
| foto AUROC | iphone | C3 - C1 | -0.0050 | [-0.013, +0.003] | [-0.021, +0.011] | hayir | 0.408 |
| foto AUROC | iphone | C4 - C1 | +0.0016 | [-0.006, +0.009] | [-0.011, +0.015] | hayir | 0.686 |
| foto AUROC | iphone | C3 - C2 | -0.0083 | [-0.018, +0.001] | [-0.025, +0.009] | hayir | 0.240 |
| foto AUROC | iphone | C4 - C2 | -0.0017 | [-0.009, +0.005] | [-0.016, +0.015] | hayir | 0.755 |
| foto AUROC | iphone | C4 - C3 | +0.0066 | [-0.000, +0.014] | [-0.009, +0.022] | hayir | 0.311 |
| foto AUROC | oneplus | C1 - C0 | +0.0048 | [-0.004, +0.014] | [-0.020, +0.028] | hayir | 0.657 |
| foto AUROC | oneplus | C2 - C0 | +0.0099 | [-0.002, +0.021] | [-0.014, +0.032] | hayir | 0.349 |
| foto AUROC | oneplus | C3 - C0 | +0.0113 | [+0.001, +0.021] | [-0.011, +0.034] | hayir | 0.270 |
| foto AUROC | oneplus | C4 - C0 | +0.0022 | [-0.008, +0.012] | [-0.019, +0.023] | hayir | 0.812 |
| foto AUROC | oneplus | C2 - C1 | +0.0051 | [-0.005, +0.015] | [-0.017, +0.027] | hayir | 0.605 |
| foto AUROC | oneplus | C3 - C1 | +0.0065 | [-0.003, +0.016] | [-0.014, +0.027] | hayir | 0.490 |
| foto AUROC | oneplus | C4 - C1 | -0.0026 | [-0.012, +0.007] | [-0.022, +0.017] | hayir | 0.761 |
| foto AUROC | oneplus | C3 - C2 | +0.0014 | [-0.008, +0.011] | [-0.017, +0.022] | hayir | 0.871 |
| foto AUROC | oneplus | C4 - C2 | -0.0077 | [-0.016, +0.001] | [-0.026, +0.012] | hayir | 0.345 |
| foto AUROC | oneplus | C4 - C3 | -0.0091 | [-0.018, +0.000] | [-0.027, +0.009] | hayir | 0.230 |
| dijital AUROC | digital_train | C1 - C0 | +0.0031 | [-0.000, +0.007] | [-0.003, +0.009] | hayir | 0.157 |
| dijital AUROC | digital_train | C2 - C0 | +0.0029 | [-0.001, +0.007] | [-0.003, +0.009] | hayir | 0.123 |
| dijital AUROC | digital_train | C3 - C0 | +0.0046 | [+0.001, +0.008] | [-0.001, +0.010] | hayir | 0.011 |
| dijital AUROC | digital_train | C4 - C0 | +0.0053 | [+0.002, +0.009] | [-0.001, +0.011] | hayir | 0.031 |
| dijital AUROC | digital_train | C2 - C1 | -0.0002 | [-0.004, +0.003] | [-0.007, +0.006] | hayir | 0.919 |
| dijital AUROC | digital_train | C3 - C1 | +0.0014 | [-0.002, +0.005] | [-0.005, +0.007] | hayir | 0.510 |
| dijital AUROC | digital_train | C4 - C1 | +0.0022 | [-0.001, +0.005] | [-0.004, +0.009] | hayir | 0.396 |
| dijital AUROC | digital_train | C3 - C2 | +0.0017 | [-0.002, +0.006] | [-0.004, +0.008] | hayir | 0.380 |
| dijital AUROC | digital_train | C4 - C2 | +0.0024 | [-0.001, +0.006] | [-0.004, +0.009] | hayir | 0.306 |
| dijital AUROC | digital_train | C4 - C3 | +0.0007 | [-0.002, +0.004] | [-0.005, +0.007] | hayir | 0.721 |
| acik (foto - ayni dijital) | nokia | C1 - C0 | +0.0028 | [-0.004, +0.009] | [-0.012, +0.016] | hayir | 0.646 |
| acik (foto - ayni dijital) | nokia | C2 - C0 | +0.0013 | [-0.007, +0.010] | [-0.012, +0.015] | hayir | 0.803 |
| acik (foto - ayni dijital) | nokia | C3 - C0 | +0.0030 | [-0.003, +0.009] | [-0.008, +0.014] | hayir | 0.488 |
| acik (foto - ayni dijital) | nokia | C4 - C0 | +0.0080 | [+0.001, +0.016] | [-0.004, +0.019] | hayir | 0.052 |
| acik (foto - ayni dijital) | nokia | C2 - C1 | -0.0015 | [-0.008, +0.005] | [-0.016, +0.013] | hayir | 0.826 |
| acik (foto - ayni dijital) | nokia | C3 - C1 | +0.0002 | [-0.005, +0.006] | [-0.012, +0.014] | hayir | 0.976 |
| acik (foto - ayni dijital) | nokia | C4 - C1 | +0.0052 | [-0.000, +0.011] | [-0.007, +0.019] | hayir | 0.376 |
| acik (foto - ayni dijital) | nokia | C3 - C2 | +0.0017 | [-0.006, +0.010] | [-0.012, +0.015] | hayir | 0.752 |
| acik (foto - ayni dijital) | nokia | C4 - C2 | +0.0067 | [+0.000, +0.014] | [-0.006, +0.019] | hayir | 0.195 |
| acik (foto - ayni dijital) | nokia | C4 - C3 | +0.0050 | [-0.000, +0.010] | [-0.005, +0.015] | hayir | 0.191 |
| acik (foto - ayni dijital) | iphone | C1 - C0 | +0.0089 | [+0.001, +0.018] | [-0.004, +0.023] | hayir | 0.050 |
| acik (foto - ayni dijital) | iphone | C2 - C0 | +0.0101 | [+0.001, +0.022] | [-0.006, +0.026] | hayir | 0.075 |
| acik (foto - ayni dijital) | iphone | C3 - C0 | +0.0044 | [-0.003, +0.014] | [-0.008, +0.018] | hayir | 0.321 |
| acik (foto - ayni dijital) | iphone | C4 - C0 | +0.0073 | [-0.002, +0.017] | [-0.007, +0.021] | hayir | 0.110 |
| acik (foto - ayni dijital) | iphone | C2 - C1 | +0.0011 | [-0.006, +0.009] | [-0.011, +0.016] | hayir | 0.805 |
| acik (foto - ayni dijital) | iphone | C3 - C1 | -0.0045 | [-0.012, +0.004] | [-0.018, +0.008] | hayir | 0.245 |
| acik (foto - ayni dijital) | iphone | C4 - C1 | -0.0016 | [-0.010, +0.006] | [-0.015, +0.011] | hayir | 0.648 |
| acik (foto - ayni dijital) | iphone | C3 - C2 | -0.0056 | [-0.015, +0.004] | [-0.021, +0.009] | hayir | 0.269 |
| acik (foto - ayni dijital) | iphone | C4 - C2 | -0.0028 | [-0.011, +0.004] | [-0.017, +0.011] | hayir | 0.568 |
| acik (foto - ayni dijital) | iphone | C4 - C3 | +0.0029 | [-0.005, +0.010] | [-0.010, +0.015] | hayir | 0.474 |

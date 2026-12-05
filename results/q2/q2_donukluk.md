# KESIF: ~90 derece donuk fotograflar (sonuclar goruldukten sonra eklendi)

Donuk = homografinin donme acisi |aci| > 45 derece. Kalibrasyon hastalari haric; hizalamasi kabul edilen fotograflar.
Acik = makro AUROC(foto) - makro AUROC(ayni rontgenin dijitali), %95 GA hasta duzeyinde eslesmis bootstrap (Q3: 5 tohum ortalamasi, test belirsizligi).

## nokia: 1723 foto, donuk 851 (%49.4); donuk oran moire'li %49.5, moire'siz %49.3

| model | ham foto, donuk | ham foto, duz | hizali foto, donuk | hizali foto, duz |
|---|---|---|---|---|
| TorchXRayVision (3 model ort.) | -0.142 [-0.166, -0.119] | -0.052 [-0.069, -0.036] | -0.028 [-0.042, -0.015] | -0.028 [-0.039, -0.017] |
| Q3 C0 | -0.222 [-0.248, -0.197] | -0.023 [-0.033, -0.014] | - | - |
| Q3 C1 | -0.212 [-0.237, -0.187] | -0.020 [-0.029, -0.012] | - | - |
| Q3 C2 | -0.221 [-0.250, -0.195] | -0.016 [-0.025, -0.007] | - | - |
| Q3 C3 | -0.219 [-0.246, -0.194] | -0.018 [-0.027, -0.010] | - | - |
| Q3 C4 | -0.203 [-0.229, -0.180] | -0.018 [-0.027, -0.010] | - | - |

## iphone: 597 foto, donuk 1 (%0.2); donuk oran moire'li %0.0, moire'siz %0.2

## oneplus: 202 foto, donuk 0 (%0.0); donuk oran moire'li %0.0, moire'siz %0.0


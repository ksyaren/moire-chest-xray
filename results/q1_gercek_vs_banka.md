# Kalibrasyon: gercek fotograflar ve desen bankasi (320 px model girdisi, ayni olcum)

Gercek: 192 foto (hizalama basarili, 'emin degilim' haric); etiket 0/1/2 = 78/27/87. Moire yayginligi (etiket >= 1): %59.4.

| | n | siddet medyan [%10, %90] | KS (gercek moire'li ile) | tepe frekansi* medyan [%10, %90] |
|---|---|---|---|---|
| Gercek, moire yok | 78 | 0.0003 [0.0001, 0.0016] | | |
| Gercek, hafif | 27 | 0.0023 [0.0004, 0.0093] | | |
| Gercek, belirgin | 87 | 0.0010 [0.0001, 0.0101] | | |
| **Gercek, moire'li (1+2)** | 114 | 0.0014 [0.0001, 0.0100] | - | 0.401 [0.316, 0.611] |
| Banka v1 (tum desenler, PSF 0.20-0.60) | 500 | 0.0039 [0.0007, 0.0220] | 0.285 | 0.424 [0.273, 0.579] |
| **Banka v2 (PSF >= 0.45, C4'te kullanilan)** | 174 | 0.0021 [0.0007, 0.0092] | 0.264 | 0.422 [0.280, 0.600] |

*Tepe frekansi yalnizca olculebilir moire'li orneklerde (siddet > 0.0007).
Not: dagilimlarin alt ucu iki olcumun gurultu tabanindan etkilenir (gercek fotograflarda ~0.0001, sentetikte ~0.0007);
karsilastirma bu yuzden medyan ve %90 yuzdelik uzerinden yapildi. v1 ust ucu (%90) gercegin ~2.2 kati; v2 ust ucu gercekle esit.

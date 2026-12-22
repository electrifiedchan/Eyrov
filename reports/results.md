| Method | KTH 5-fold CV acc (by person) | CV AUC | Out-of-domain acc | OOD F1 | OOD AUC |
|---|---|---|---|---|---|
| zero_shot_siglip2 | 0.875 ± 0.022 | 0.972 | 0.567 | 0.606 | 0.670 |
| mobilenet_frame | 0.945 ± 0.024 | 0.988 | 0.567 | 0.688 | 0.708 |
| mobilenet_crop | 0.970 ± 0.024 | 0.998 | 0.378 | 0.500 | 0.408 |
| dinov3_probe | 0.995 ± 0.010 | 1.000 | 0.411 | 0.442 | 0.236 |
| pose_legs_mlp | 0.980 ± 0.019 | 0.996 | 0.489 | 0.549 | 0.505 |
| pose_all_mlp | 0.995 ± 0.010 | 0.998 | 0.467 | 0.586 | 0.475 |

Out-of-domain accuracy per clip

| Method | bagrati | crossing | geghard | hongkong | kobuleti | sands |
|---|---|---|---|---|---|---|
| zero_shot_siglip2 | 0.48 | 0.00 | 0.83 | 1.00 | 1.00 | 0.67 |
| mobilenet_frame | 0.52 | 0.33 | 0.08 | 0.70 | 1.00 | 1.00 |
| mobilenet_crop | 0.04 | 0.29 | 0.00 | 0.60 | 0.83 | 0.92 |
| dinov3_probe | 0.26 | 0.00 | 0.92 | 0.80 | 0.00 | 1.00 |
| pose_legs_mlp | 0.48 | 0.24 | 0.00 | 0.40 | 1.00 | 1.00 |
| pose_all_mlp | 0.26 | 0.00 | 0.17 | 1.00 | 1.00 | 1.00 |

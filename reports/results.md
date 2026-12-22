| Method | KTH 5-fold CV acc (by person) | CV AUC | Out-of-domain acc | OOD F1 | OOD AUC |
|---|---|---|---|---|---|
| zero_shot_siglip2 | 0.875 ± 0.022 | 0.972 | 0.567 | 0.606 | 0.670 |
| mobilenet_frame | 0.955 ± 0.033 | 0.991 | 0.578 | 0.667 | 0.699 |
| mobilenet_crop | 0.975 ± 0.016 | 0.997 | 0.411 | 0.555 | 0.442 |
| dinov3_probe | 0.985 ± 0.020 | 0.998 | 0.256 | 0.230 | 0.139 |
| pose_legs_mlp | 0.960 ± 0.020 | 0.997 | 0.556 | 0.474 | 0.574 |
| pose_all_mlp | 0.975 ± 0.016 | 1.000 | 0.467 | 0.510 | 0.492 |

Out-of-domain accuracy per clip

| Method | bagrati | crossing | geghard | hongkong | kobuleti | sands |
|---|---|---|---|---|---|---|
| zero_shot_siglip2 | 0.48 | 0.00 | 0.83 | 1.00 | 1.00 | 0.67 |
| mobilenet_frame | 0.74 | 0.43 | 0.00 | 0.30 | 0.92 | 1.00 |
| mobilenet_crop | 0.35 | 0.00 | 0.00 | 0.70 | 0.83 | 1.00 |
| dinov3_probe | 0.39 | 0.00 | 0.33 | 1.00 | 0.00 | 0.00 |
| pose_legs_mlp | 0.48 | 1.00 | 0.00 | 0.10 | 0.42 | 1.00 |
| pose_all_mlp | 0.13 | 0.43 | 0.50 | 0.40 | 0.67 | 1.00 |

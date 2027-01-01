# Sphere B-K spectral conditioning comparison

The comparison uses 2,800 common held Oracle observations. Both histories use fixed HDR and 10,000 updates.

| Arm | Q median / p95 / p99 | Major / minor median | Major saturation | Common orientation p95 | Original / novel HDR RMSE |
|---|---:|---:|---:|---:|---:|
| B-K | 0.60003 / 0.60209 / 0.61064 | 1.00000 / 0.06369 | 2787/2800 | 1.6143449650507424 | 0.01422 / 0.01344 |
| B-P | 0.58846 / 0.81044 / 0.95943 | 0.99579 / 0.12499 | 1677/2800 | 2.5083367242433514 | 0.02232 / 0.02242 |

The penalty changes median relative Q by -0.011562 and novel-HDR RMSE by +0.008989. This fixed-seed result jointly reflects the conditioning penalty and subsequent parameter adaptation.

[Physical, scalar, component and compute metrics](summary.json) · [Trajectories and relighting](comparison.png) · [Saturation](saturation.png)

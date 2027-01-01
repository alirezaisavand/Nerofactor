# Sphere B-P spectral-conditioning results

The matched 10k B-P comparison completed and verified. The spectral penalty delayed and reduced major-width saturation. B-P nevertheless had worse tensor-error tails, director accuracy and held relighting than B-K. Retain B-K as the stronger recipe for this fixed-HDR, Oracle-geometry comparison.

## Physical recovery

The comparison uses 2,800 matched Oracle observations across ten held cameras. Widths and errors below are medians unless a percentile is specified. The authored major and minor widths are .79057 and .07906.

| Held metric | B-K | B-P |
|---|---:|---:|
| Relative tensor error, median / p95 / p99 | .60003 / .60209 / .61064 | .58846 / .81044 / .95943 |
| Major width and signed bias | 1.00000 / +.20943 | .99579 / +.20522 |
| Minor width and signed bias | .06369 / −.01537 | .12499 / +.04594 |
| Major saturation, width ≥ .995 | 2,787/2,800 | 1,677/2,800 |
| Minor saturation, width ≤ .045 | 0/2,800 | 0/2,800 |
| Major/minor ratio | 15.70 | 7.68 |
| Normalized anisotropy gap | .99192 | .96665 |
| Orientation eligibility | 2,800/2,800 | 2,791/2,800 |
| Common-eligible director error, median / p95 / p99 | .245° / 1.614° / 3.538° | .438° / 2.508° / 7.289° |
| Metallicity signed median error | −.03903 | −.03032 |
| Linear base-color MAE, RGB | .04319 / .00019 / .00629 | .04329 / .00022 / .00778 |

B-P removed 1,110 points from the major-saturation category. Median relative tensor error fell 1.9%, while p95 increased 34.6% and p99 increased 57.1%. Minor-width bias crossed zero and grew in magnitude, so the reduced anisotropy ratio does not establish better width recovery. The median metallicity bias improved, while base-color errors increased slightly in every channel.

## Independent rendering

| Oracle Beckmann target | Component | B-K linear RMSE | B-P linear RMSE |
|---|---|---:|---:|
| Fitting HDR | Total RGB | .01422 | .02232 |
| Fitting HDR | Diffuse | .00466 | .00380 |
| Fitting HDR | Specular | .01619 | .02352 |
| Rotated HDR | Total RGB | .01344 | .02242 |
| Rotated HDR | Diffuse | .00434 | .00328 |
| Rotated HDR | Specular | .01518 | .02305 |

Total RMSE rose 56.9% under fitting HDR and 66.9% under rotated HDR. Rotated-HDR total RMSE rose in every held camera. Diffuse errors fell under both lights, while specular errors increased. With the original Cycles images as transport-mismatch context, total RMSE changed from .18961 to .19323 under fitting HDR and from .17968 to .17977 under rotated HDR. Both optimizers used the same fixed illumination without learned-light adaptation.

## Trajectory and interpretation

Both histories produced identical reported validation metrics through 2k. B-K saturated 32/32 camera-5 validation widths by 4k and stayed there through 10k. B-P had 0/32 saturated widths at 4k and 6k, 4/32 at 8k, and 14/32 at 10k. B-P validation median tensor error reached .27995 at 6k and rose to .58438 at 10k. This is a one-camera trajectory, and the held comparison uses the prespecified 10k endpoint.

The spectral hinge first activated at update 2,991 and was active on at least one observation in 4,582 updates. At the last update it was active on 378/512 observations and its measured gradient norm was .01560 versus .87482 for the photometric term. The hinge discouraged extreme logits but did not eliminate late saturation. The fixed-field escape result remains evidence that extremely compressed width coordinates can prevent a useful local move. A persistent objective penalty modifies the full joint material trajectory, and this single-seed result does not establish how a physical-coordinate update during training would perform.

## Execution and verification

B-P completed exactly 10,000 updates, 5.12 million photometric exposures, 7,866,753,024 shadow slots, 36 diagnostic reverse sweeps and the five owned checkpoint roundtrips. The verified initializer and byte-identical photometric-index, proposal-tape and Gaussian-tape ledgers bind the matched comparison. B-P training took 537.92 s versus 541.97 s for B-K. Peak allocated CUDA memory was 526.8 MiB versus 545.6 MiB. These are observed per-run costs.

The independent held worker took 59.01 s and used 779,616,256 integration and visibility direction slots and 1,559,232,512 light slots. All original convergence checks passed. The maximum final absolute discrepancy was .001585 and the maximum component relative L2 was .001994. All phases exited zero, both native containers were removed, and the V1 escape evidence was reused under its original identity.

[Width trajectories and held RGB](comparison.png) · [Saturation and hinge activity](saturation.png) · [Per-camera and pooled metrics](summary.json) · [Verification](verification.json) · [Execution manifest](execution-manifest.json)

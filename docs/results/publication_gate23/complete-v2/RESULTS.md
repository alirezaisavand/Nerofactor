# Gate 23 · Practical same-acquisition joint inverse rendering

**PROCEED, with the host-record qualification below.** The authenticated L1 geometry supports a complete fresh 10k Final-Ambient-Joint recovery. Typical physical recovery remains competitive with the Oracle joint recipe, while orientation tails, illumination error and held rendering expose remaining limitations. Preserve this same-acquisition baseline for an isolated anisotropy-aware geometry investigation. The evidence does not establish that the geometry stage's isotropic appearance approximation caused its errors.

## Execution and evidence qualification

The four native phases completed under source commit `689427d191d823468f317d8bd6d908f965a8d788`, freeze `244dfafbae1c612007a76445c2eecfe14487679af561bbe16a032ffb9de62833` and the approved corrected image. Training returned exactly 10,000 optimizer updates, five owned checkpoint roundtrips, 5,120,000 exposures, the expected actual index hash, and complete ordinary/Gaussian sampling ledgers. The full initial state matched the accepted anchor. On the actual receiving geometry, paired initialization had maximum world-Q difference 1.67e−16 and zero sampled RGB-component difference. All 491,272 fitting rows were retained, including 231 excess hits and 2,191 failed common correspondences. No Oracle correspondence selected optimization rows.

The original reference, compatibility and training host exit/cleanup files are present. Training outputs were collected only after container removal. [Actual fitting mounts](fitting-mounts.json) confirm that its writable `/outputs` contained only the fresh fitting root; references and compatibility arrays were outside its accessible data mounts. The learned directional-light guard and zero indirect path remained unchanged. Construction metadata was not active analytic-light supervision.

The usage interruption removed the host launcher while its held container continued. The held native receipt reports complete numerical work and cleanup, but original `held-exit-code.txt` and `held-container-absent.txt` were never emitted. They remain absent. Docker daemon events independently identify that exact image/container, exit code 0 and destruction. A separate file-only admission replayed every frozen scientific check while reporting the unavailable host-client check explicitly as unavailable. It does **not** claim that the original full host verifier passed. No native phase, checkpoint load or rendering was repeated. [Separate admission](held-offline-admission.json) · [Original Docker events](held-docker-events.jsonl) · [File-only analysis completion](file-only-analysis-completion.json)

Gate 22's previously accepted native geometry-training admission and missing host-training-record disclosure also remain unchanged. Its mesh and producing checkpoint hashes remain `e1b81601da48a113052fe9486d2205fe5c334c2a14973396a1646573d5cb5224` and `4da406dff11e1d3552c3a39c99032d6e3c88e2c79b732126fec4b016ba1c5086`. This is controlled synthetic same-acquisition evaluation using image-derived masks, not a demonstration on real imperfect segmentation.

## Fixed-endpoint physical recovery

These pixel-weighted held metrics use 19,739 valid source correspondences. Source tensors are transported to the Oracle tangent plane; receiving-field truth is evaluated separately at qualified reconstructed points. Unmatched points receive no invented material labels.

| Metric at 10k | Result |
| --- | ---: |
| Source relative Q median / p95 / p99 | .10120 / .20456 / .24818 |
| Receiving relative Q median / p95 / p99 | .10044 / .19284 / .23397 |
| Source major / minor width MAE | .01912 / .00883 |
| Source major / minor signed bias | −.01236 / −.00170 |
| Source orientation median / p95 / p99 | 1.164° / 4.787° / 9.485° |
| Jointly prediction/truth-eligible orientation observations | 18,595 |
| Median predicted normalized anisotropy gap | .46289 |
| Source base-color / metallicity MAE | .01968 / .02323 |

The result retains anisotropy rather than collapsing globally to isotropy. In the 545 nearly isotropic truth observations, predicted gap median/p95 is .0406/.0725 and Q median/p95 is .1207/.1791. Orientation remains subject to the original gap eligibility rule. Receiving-field and source-transported errors differ most in their tails; neither reference is substituted for the other. [All pooled physical distributions](pooled-physical.json) · [Material maps](material-camera-11.pdf)

Held Q median evolves 1.489 → 1.761 → 1.677 → .449 → .135 → .101 at 0/2k/4k/6k/8k/10k. Minor-width MAE improves to .01067 at 6k, worsens to .01167 at 8k, then reaches .00883 at 10k. Photometric improvement therefore does not imply monotonic physical improvement. The 10k endpoint is a fixed-budget comparison, not a convergence guarantee. The native Charbonnier formula is `sqrt(sum_RGB(error²)+.001)`, with floor `sqrt(.001)`. The frozen generated CSV incorrectly subtracts `.001`; it is preserved externally. The separately corrected trajectory gives final-500 mean excess .00032946. No loss computation changed. [Corrected trajectory](floor-corrected-training-trajectory.csv) · [Reporting correction](reporting-correction-and-diagnostics.json) · [Trajectory figure](corrected-recovery-trajectories.pdf)

## Shared-support historical comparisons

All three rows below use the same 19,480 physical observations. Orientation uses the same 18,282 jointly eligible observations across all three methods. Gate 19 is known-light Ambient on broad-light O1 geometry; Gate 20 is Joint Ambient on Oracle geometry with correspondence-restricted fitting; Gate 23 uses geometry reconstructed from the actual L1 acquisition and the full geometry-derived fitting pool. Geometry, geometry-training illumination/masks, fitting membership and main pixel streams differ. These are whole-recipe/pipeline comparisons, not isolated geometry or representation interventions.

| Recipe | Q median / p95 / p99 | Major / minor MAE | Common orientation median / p95 |
| --- | --- | --- | --- |
| Gate 19 Ambient O1, known L1 | .09343 / .18971 / .23332 | .01766 / .01008 | 1.209° / 4.960° |
| Gate 20 Joint Ambient, Oracle | .10508 / .20497 / .23763 | .02003 / .00866 | .839° / 3.056° |
| Gate 23 practical joint | .10127 / .20445 / .24778 | .01912 / .00885 | 1.157° / 4.525° |

Relative to Gate 20, typical Q and major width improve slightly, while minor width, Q p99 and orientation tails worsen. There is no uniform dominance or statistical significance claim from this one seed. [Matched comparison](matched-comparison.json) · [Comparison figure](matched-pipeline-comparison.pdf)

On that identical support, true-L1 RGB RMSE is .002946 / .003072 / .003631 for Gates 19/20/23; third-light RMSE is .002561 / .003588 / .003928. Estimated-light fitting reconstruction is .000929 for Gate 20 and .002199 for Gate 23. Gate 23's matched unseen-light RMSE is about 9.5% higher than Gate 20's. K1, D2 and Ambient remain developed project recipes; no external-competitiveness or representation-only claim follows.

## Independent rendering, light and residual interactions

RMSE in units of 10⁻³ on the 19,739 common physical observations. Each value pools residual sums and denominators across all five cameras, rather than averaging camera scores. Exposure is unchanged.

| Material / illumination on practical geometry | RGB | Diffuse | Specular | RGB relative L2 |
| --- | ---: | ---: | ---: | ---: |
| Recovered / estimated, compared with true L1 | 2.255 | 1.150 | 2.234 | .04440 |
| Recovered / true L1 | 3.655 | 2.700 | 2.250 | .07196 |
| Recovered / unseen third | 3.981 | 3.181 | 2.023 | .06990 |
| True receiving material / L1 | 2.051 | .677 | 1.890 | .04038 |
| True receiving material / third | 1.774 | .969 | 1.138 | .03114 |

Replacing estimated light with true L1 worsens recovered-material RGB even though it supplies the correct illumination. The fitted material and light compensate. Geometry/material/light RGB residual RMS norms are .002051/.003040/.003085; the material–light cross sum is −1.04547 and their residual cosine is −.9413. The total squared-norm identity closes within 2.22e−16. Geometry–material and geometry–light cross sums are −.00526/−.00793. These ordered substitutions measure interacting residuals, not independent additive causal contributions. The learned combination still has higher aggregate error than fixed true receiving material under L1. Neither fixed-material discrepancy is an irreducible optimization bound. [Pooled components and all scopes](pooled-independent-RGB.json) · [Pooled interactions](pooled-residual-interactions.json)

Raw/gain-aligned illumination relative L2 is .3273/.3041, with evaluation-only global gain 1.1453. Estimated spherical mean RGB is [.14780,.14787,.14768], compared with true L1 [.13989,.14648,.16736]. The nearly gray light accompanies source color bias [−.02233,−.00794,+.02801] and metallic bias −.01550. At the final probe the white prior's directional-light gradient norm is 3.31 times the photometric light-gradient norm. These observations do not establish that the white prior caused compensation, and the accepted .01 coefficient remains fixed. [Light maps](illumination-comparison.pdf) · [Signed scalar bias](signed-scalar-bias.json) · [Gradient diagnostics](gradient-diagnostics.json)

Native positive-geometry RGB RMSE is .002778/.002728/.002749 for fitting/validation/held; full-raster values are .001661/.001493/.001564. The native and independent estimators retain distinct uncertainties and supports. Native-versus-independent held RMS is .000468 RGB, .000357 diffuse and .000302 specular. Eight-draw empirical SE RMS is .000304 for RGB/specular but effectively zero for diffuse because the native diffuse tape is fixed. That conditional SE does not measure deterministic diffuse quadrature bias. Independent integration remains the primary relighting estimator. [Additional diagnostics](additional-diagnostics.json) · [Native/independent comparisons](native-independent.csv)

## Coverage and geometry-associated tails

The complete five-camera raster has 81,920 pixels: 19,739 physically qualified common hits, 85 invalid common correspondences, 14 excess hits, 22 missing foreground hits and 62,060 shared-background pixels. RGB predictions are retained on all 19,838 receiving hits; only physical truth is undefined on 99 of them. Full-raster RGB RMSE/relative L2 is .001548/.06200 under estimated light, .002101/.08413 under true L1, and .002295/.08196 under the third light. The foreground-union denominator is 19,860, with RMSE .003144/.004267/.004661. [Coverage](coverage.json)

The 121 invalid/excess/missing pixels contribute 48.9% of full-raster estimated-light squared RGB error. Excess and missing RGB RMS are .04670 and .04792, respectively. This is why the common physical score cannot stand in for full-raster accuracy. There is no physical Q score for excluded correspondences or missing surfaces.

| Normal discrepancy cohort | RGB observations | Physical observations | Estimated-light RGB RMSE ×10⁻³ | Source Q p95 |
| --- | ---: | ---: | ---: | ---: |
| 0–5° | 18,766 | 18,754 | 1.589 | .1984 |
| 5–15° | 813 | 811 | 6.401 | .2695 |
| 15–30° | 179 | 174 | 10.634 | .3878 |
| >30° | 66 | 0 | 14.729 | undefined |

The grazing cohort has 141 RGB / 121 physical observations and RGB RMSE .006562. Displacement >.02 has 41 RGB observations, RMSE .007722 and no valid physical score. On the fixed 320-point incident panel, visibility-difference and horizon-difference cohorts contain 79/193 observations and have RGB RMSE .002929/.002675, versus .002249 for the full panel. This sparse panel cannot establish surface-wide visibility statistics. These are associations among coupled geometry, material and light errors. [Pooled geometry cohorts](pooled-geometry-cohorts.json) · [Cohort figure](geometry-error-cohorts.pdf)

## Numerical checks, cost and next contribution

All component-level convergence and native precision gates passed without refinement. Exactly 330 missing third-light observations and the independent 24-point panel were integrated; compatible old reference values were retained. Pooled coarse–fine changes of the common RGB residual are 2.28e−5 under estimated light, 2.33e−5 under true L1 and 9.70e−6 under the third light, well below the corresponding measured discrepancies. Numeric light restoration is exact on all 32,768 saved directions.

Reference, compatibility, training and independent held rendering took 7.79s, 6.27s, 2,844.22s and 807.46s—61.1 native minutes total. Training used exactly 61,506 shader calls and 45,853,851,648 shadow-ray slots; isolated compatibility added 32 calls and 1,179,648 slots. Held visibility used 6,500,515,840 directions, below its 7,171,604,480 ceiling. Training peak allocated/reserved CUDA memory was 6.62/19.78 GiB and host RSS 5.22 GiB. Its observed output peak was about 2.01 GB; total post-analysis batch storage was about 2.62 GB, below the unchanged caps. The pool gives 10.4219 effective passes. No scientific horizon, threshold or coefficient changed. [Cost record](execution-costs.json) · [Artifact manifest](publication-manifest.json)

Prioritize a single matched anisotropy-aware directional appearance change in the geometry stage. Preserve this acquisition, image masks, initialization, original geometry losses/schedules and fixed endpoint; evaluate signed normals, silhouette/support tails and independently recomputed visibility before reusing the unchanged Joint Ambient recipe. Normal-associated RGB/specular errors and rare support failures are the measured targets. The present study does not isolate position, frame, visibility or appearance-model causality, and does not justify another regularizer or illumination sweep. Retain unknown-light cross-object/real-object confirmation and external comparisons as publication requirements. Bell remains development evidence, and the single-seed synthetic pipeline does not establish robustness on real acquisitions.

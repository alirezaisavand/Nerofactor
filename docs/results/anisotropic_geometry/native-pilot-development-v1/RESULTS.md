# V2 native derivative validation and CUDA optimization

The fused V2 CUDA implementation passed the fixed numerical, composited-gradient and runtime checks on one A100. The original 1.30× runtime ceiling was met. The repaired evidence supports one separately authorized conditional 50k I-A/T-A pilot on the authenticated anisotropic Sphere acquisition. [Numerical results](metrics.json) · [Execution manifest](execution-manifest.json) · [Runtime and derivative figure](runtime-and-validation.svg)

## Evidence from the actual render and backward profile

| Native measurement | Original NeRO | Original V2 T-A |
|---|---:|---:|
| Advanced-index backward writes, CUDA profiler total | 0.88 ms, 6 calls | 51.50 ms, 20 calls |
| GPU intervals in the instrumented trace | 7,300 | 9,555 |
| Scalar anchor interpolation | — | 4.56 ms |
| Power construction across three calls | — | 4.87 ms |
| Harmonic rotation | — | 3.39 ms |
| Bandwidth and its FP64 projection | — | 2.91 ms |

The operator profiler totals overlap. For example, the V2 rotation includes a power-construction call and the backward index scopes contain their own child writes. The reported GPU intervals count instrumentation events. The timing comparison below uses twelve uninstrumented render/backward calls per arm after replay and warm-up.

The largest measured overhead was the repeated-index adjoint. The fused replacement computes its transpose through disjoint sums, with no repeated-index atomic updates. It also fuses the padded residual reduction and the separable 4×4 Hermite contraction. The formulas, signed harmonic layout, knot tables, width mapping, frozen parameters and 144 features are the same. Higher-order gradients use equivalent differentiable Torch expressions. The measured runtime improvement made further changes to the rotation, powers, FP64 map and training objectives unnecessary.

| Arm | Original median | Optimized median | Optimized ratio to N | Optimized peak allocated / reserved |
|---|---:|---:|---:|---:|
| Original NeRO | 78.87 ms | 83.02 ms | 1.000× | 5.95 / 6.64 GiB |
| I-A | 144.61 ms | 92.34 ms | 1.112× | 6.39 / 7.29 GiB |
| T-A | 144.75 ms | 92.72 ms | 1.117× | 6.41 / 7.31 GiB |

The optimized I-A and T-A median calls were about 36% faster than their original measurements. On the contemporaneous native NeRO control, the efficiency threshold was 107.93 ms. Exact initial-state fingerprints matched the original measurements, and every repeated render/backward witness had zero reported difference. The six-case FP32 CPU/CUDA replay observed maximum feature and first-derivative errors of 1.12e-7 and 2.35e-6, with finite second derivatives.

## Composited derivative and shared-nuisance validation

The repaired AD/FD witness evaluates one local RGB function. Along each normal axis a quadratic diffuse term matches the archived center and the two half-step samples. Normal and depth differences and autodiff call the same compositor, including predicted Fresnel masses, diffuse, opacity and background. The scientific reference keeps the full archived, physically varying diffuse stencil.

The fused run with the original TF32 policy still failed the L0 I-A normal-v witness. The aggregate total residual was .07020 against the original .06187 tolerance. Its depth residual was .00150 against .15181. A focused CPU reconstruction of that fixture passed in FP32. Emulating reduced-mantissa inputs to the linear layers increased its largest normal discrepancy from .00209 to .04221. That diagnostic approximates GPU TF32 arithmetic.

The confirmation disabled TF32 only within the short numerical witness and restored it before continuing. Both AD and FD used FP32 with the original steps and tolerances. All six light/arm cases passed normal-u, normal-v and depth for both total and specular. The final L0 I-A total normal-v residual was .000411. The benchmark and science panel used the native TF32 policy. Per-view values, allowable residuals, eligibility, foreground sample counts and work counters were recorded before each mandatory assertion. [TF32 failure witness](tf32-L0-I-A-gradient-witness.json) · [CPU precision fixture](cpu-precision-fixture.json)

| Native scientific check | I-A | T-A | Frozen result |
|---|---:|---:|---|
| Fixed total and specular wrong descent | 0/6 each | 0/6 each | No harm |
| Profiled total wrong descent | 2/6 | 1/6 | 16.7-point improvement |
| Profiled specular wrong descent | 2/6 | 1/6 | 16.7-point improvement |
| Held display-space RGB RMSE | .016587 | .006876 | 0.415× I-A |

Six of twelve candidates met the reference direction floor for each loss/component summary, and all groups met the nuisance rank check. The pooled gain is one matched group under L1. Both arms were tied under L0 and L2. The archived CPU own-mass comparison also passes its profiling and RGB requirements. These are controlled gradient-transfer measurements. Geometry quality and a full jointly learned light/material result require the conditional experiment.

## Execution disposition

The first profile launch stopped during a staged import with zero native calls. The corrected profile completed 38 native calls. The TF32 validation stopped at its mandatory numerical witness with 79 calls. The separate full-FP32 witness confirmation completed 165 calls and 5,907,840 final sample slots in 40.70 seconds, including compilation. Across the three numerical phases the native receipts total 91.10 seconds and 282 calls. All owned containers were removed. Every original output and failure remains identified in the manifests. The work used zero geometry updates, checkpoint reads, approximation-fitting updates and reserved physical-accuracy cells.

The exact pilot still requires approval. It repeats native admission under the same implementation and 1.30× bound before starting either 50k arm. Both arms preserve the 300k scheduler horizon, original geometry losses and resumable endpoint state. The endpoint measures early geometry. [Conditional pilot](../../../protocols/SPHERE_V2_NATIVE_PILOT_V2.md)

Eight focused CPU tests passed. The exact preparation passed host preflight, raw-data material-role checks, a saved-data replay of all six admission predicates, and the pinned CPU check of the staged worker, authenticated weights, generated native entries and fused source inventory. The original training work, geometry criteria and watchdogs were compared field by field.

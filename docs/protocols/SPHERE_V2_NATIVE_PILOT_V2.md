# Sphere V2 fused CUDA and conditional 50k geometry pilot

This batch uses the selected width-64 V2 approximate appearance encoding with two 72-channel moment blocks and authenticated numeric weights. Its physical approximation decision remains failed. The 512 final physical-accuracy cells are reserved. [Learned transfer](../results/anisotropic_geometry/learned-transfer-v1/RESULTS.md)

## Admission before geometry optimization

1. Authenticate the pinned Stage-I source, image, JIT plugin and V2 numeric arrays. Check FP32 CPU/CUDA values and first derivatives on six fixed ordinary, polar, grazing and nonfacing states. Check finite second derivatives and restore the TF32 setting used by the original training. Replay identical native render outputs, SDF gradients and RNG states. Verify the FG texture and optimizer inclusion of the new tensor and light heads. Frozen physical weights receive no gradients.
2. Run the native NeuS compositor on the two archived Gate 27 multiview groups at two centers under all three lights. Each light uses the existing matched seed-6033 fitted decoders. Keep native SDF-to-alpha, transmittance and outer NeRF output. Change both plane normal and placement on the prescribed stencils. Compare the two encodings with the independently integrated surface radiance passed through the same compositor. Preserve sampled weights, inside masks, background and a miss-only witness. The specular route is the incremental display-space contribution above separately converted diffuse. The CPU preparation reports the linear-space comparison separately.
3. Use both predicted Fresnel masses for the approximate specular route and the Gate 27 exact diffuse control. Compare fixed and local Charbonnier-weighted profiled directions. Project a single shared light-gain direction and a single shared log-width direction for each three-view group. Require both nuisance directions to be resolved. Color and metallicity are fixed to the captured fixture values. The probe measures local transfer. Full learned-light and material-head behavior remains the conditional geometry experiment. The volume comparison scales a depth coordinate by .1 scene units per unit alongside the two angular coordinates. Report per-light and pooled fixed/profiled counts and spectra. All arms use identical samples and support.
4. Require CPU shared-nuisance improvement of at least 5 percentage points over I-A on at least four resolved groups, with T-A held RGB RMSE at most 1.05× I-A. Require native profiled improvements of at least 5 points for both total and specular routes on at least six resolved groups each. The fixed-nuisance check requires at least six resolved groups per route and no increase in wrong descents. Require native total RGB RMSE at most 1.05× I-A. Count an opposing or flat predicted direction as wrong. Use the frozen 2e-5 floor on the independent direction norm. Ranks and low-signal exclusions remain visible.
5. Run identical 512-ray native render/backward fixtures for original N, I-A and T-A, with 160 final samples per ray and replayed random inputs. The cost witness uses step 15,001 and measures the actual renderer and gradient path without an Adam update. Report timings, peak allocated and reserved GPU memory and the median ratios. Both arms must be at most 1.30× original N. A scientific screen-out completes the probe and leaves optimizer updates at zero. A mandatory failure stops with partial receipts.

The repaired derivative witness evaluates the same local RGB function in AD and FD. A quadratic diffuse term matches the center and half-step values on both normal axes. The scientific panel still uses the archived physically varying diffuse. The AD/FD numerical witness scopes TF32 off and restores it for the full science panel, runtime measurement and geometry training. Original normal and depth steps and error tolerances apply. Record six per-case reports with AD, FD, tolerances, support and work counters before enforcing the numerical assertion.

V2 uses fused deterministic CUDA reductions, the same scalar Hermite spline, frozen weights and harmonic layout, and differentiable Torch fallbacks for higher derivatives. Both arms measured below the 1.30× ceiling in development. No exploratory efficiency exception is needed. The proposed batch reruns the same qualification before either history starts. [CUDA development results](../results/anisotropic_geometry/native-pilot-development-v1/RESULTS.md) · [Original stopped batch](../results/anisotropic_geometry/native-pilot-v1-blocked/RESULTS.md)

The native check has a ceiling of 165 render calls and 5,907,840 final sample slots. The small CPU reference augmentation and saved-decoder replay are complete. The future batch generates zero new quadrature reference directions. [Preparation evidence](../results/anisotropic_geometry/native-pilot-preparation/RESULTS.md)

## Conditional histories and fixed screening endpoints

I-A and T-A both receive the authenticated anisotropic Sphere inventory under the corrected material-role mapping. Both use original NeRO geometry losses and Adam, 89 fitting views, one validation view, ten held views, seed 6033, 512 rays per update and native validation every 5k. Both share identical initialized tensors. Only T-A enables the trace-free bandwidth term. The fitting worker mounts official code, restricted experiment code, the frozen moment arrays and sealed RGB/calibration through independent roots. The held images, reference mesh, targets, depth, masks and prior probe output are outside the worker mounts.

The original Trainer.run executes unchanged. The boundary observer stops it after the periodic 50k save and before the next batch. The warmup and cosine schedule still runs over the original 300k horizon, as do all absolute schedules. The observer records true ray indices and default CPU/CUDA RNG digests, including any divergence caused by model-dependent sampling. The paired verifier requires exact main index parity and initialization. The natural 1k Adam and network checkpoint check remains mandatory. Each arm uses one fresh owned CPU load at 1k and one at 50k for extraction.

Keep the 50k model, Adam state, next absolute step, learning-rate manager, best validation state, full composed ray order and cursor, Python/NumPy/Torch RNG states, renderer metadata and live dummy-loader counters. The loader yields constant empty records and the parent injects the absolute step. Exact continuation requires a separate bounded successor replay and authorization.

Export both official and shared-policy meshes from one 512³ SDF grid per arm. Use existing triangulated-reference scoring, fitting visibility, two sample seeds, depth and outward-normal qualification, support counts, topology and inward-deformation area at .01 scene units. Include held common support and map panels. The shared-policy 50k endpoints define the screening decision. Let the distance margin be the largest of 10% of I-A normalized symmetric error, the summed two-seed repeat difference, and twice the 2e-6 numerical distance allowance divided by the reference diagonal. Classify **harmful** if T-A worsens that distance by more than the margin, loses over .005 held IoU, or increases inward area by over .005. An empty T-A endpoint with a nonempty I-A endpoint is harmful. Classify **promising** for an improvement beyond the distance margin or a reduction of inward area greater than .005, with no harm trigger. Remaining outcomes are **inconclusive**. These thresholds screen early geometry. Historical localized deformation emerged at 150k.

## Exact execution proposal

- Protocol `sphere-v2-native-pilot-v2`
- [Exact freeze](SPHERE_V2_NATIVE_PILOT_V2.freeze.json) SHA-256 `e0c07304e4c02865235e50bd097dee38b9abb23926ddf1e459b38eede5c9fc6d`
- Runtime `sha256:40024bfedce45251e359d6af63f26bf5a497136d2916d8b06046cc09b5f45331`
- Fresh output `/home/isavand/paper/evidence/sphere-v2-native-pilot-v2-87dd6ddd9a874593896c056601e0cee`
- Acquisition seal `ac8134e0a3fa881f6801facbb47f0db388b8f253fd5882426d07525f360d78d2`

The freeze binds exactly one detached tmux batch and its phase/work dictionaries. Estimated cost if admitted is three to five hours on one A100 based on the existing Sphere history rate and the 1.30× render/backward threshold. The frozen watchdogs include one hour for the native probe, up to 12 hours per training phase, one hour per extraction and four hours of CPU scoring. Both arms together use 51.2 million fitting rays and 8.192 billion final training sample slots. The full-raster scorer has 583.2 million primary ray slots. Native limits are 16 GiB phase output, four CPUs, 128 GiB RAM without swap and a .75 CUDA allocator fraction. Each retained composed order takes about 400 MiB. The pinned image compiles the frozen CUDA kernel source for A100 compute capability 8.0. Preserve records on stop and never retry automatically.

After exact source and freeze approval, use the matching clean checkout and the existing independent tmux server. Bind the authorization using the full approved commit and freeze digest.

```bash
export APPROVED_COMMIT='<approved commit>'
export APPROVED_FREEZE='<approved SHA-256>'
export SPHERE_V2_PILOT_AUTH='<fresh authorization JSON path outside the checkout>'
/home/isavand/farima/bin/python3 -B - <<'PY'
import os
from pathlib import Path
from benchmarks import sphere_native_pilot as p

commit = os.environ['APPROVED_COMMIT']
sha = os.environ['APPROVED_FREEZE']
p.baseline.clean(commit)
plan = p.plan(sha)
p.gate.write(Path(os.environ['SPHERE_V2_PILOT_AUTH']), p.authorization(plan, commit, sha))
PY
bash experiments/run_sphere_native_pilot.sh
```

The batch preserves phase exit status, container absence records, artifact manifests and final host status. It authorizes zero historical checkpoints, independent acquisitions, extra native arms, endpoint continuations or approximation fits.

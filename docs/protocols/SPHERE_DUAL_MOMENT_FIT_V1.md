# Sphere dual-moment approximation · first bounded fit

One scene-independent fit is ready for review. Seed 6033 motivates the method through exploratory localized deformation. Its frozen global screen remains inconclusive. The seed-6034 replication stopped before either fixed endpoint. [Seed-6033 results](../results/anisotropic_geometry/baseline-v2-scoring-complete/RESULTS.md) · [Seed-6034 stop record](../results/anisotropic_geometry/replication-6034-interrupted/RESULTS.md)

## Implementation and data

Keep the two 72-slot SH moment blocks at degrees 1, 2, 4, 8 and 16 and the two separate Schlick masses. Both scalar and tensor shader designs use the same 144-feature map. The width-64 SiLU network predicts real covariant coefficients and positive masses. The existing polynomial reconstruction and rotations preserve tangent gauge. The same map can receive scalar or anisotropic squared widths. This numerical fit uses no images, camera IDs, geometry, surface labels or illumination targets.

The FP64 teacher integrates the additive Kurt/Beckmann kernel with Gaussian slopes and exact positive incident support, using the Gate 28 radial formulation. It integrates the weighted world harmonics for the two Schlick terms and returns conditional moments and unnormalized energy through their masses. The radius cap is six in whitened Gaussian units. A separately implemented Gaussian-CDF integration with eigencoordinates and SciPy harmonics checks values and derivatives on the reserved finer audit. Both preserve the tiny-mass and back-facing conventions. The outgoing horizon remains a one-sided branch.

Sample 8,192 training and 512 held states in disjoint checkerboard cells across outgoing cosine, log lower width, fractional log-width gap and relative azimuth. Each has an independent world rotation. The 16 additional analytic stress states exercise polar incidence, isotropy, high aspect ratios, the Gate 28 chart region and two historical grazing width/view combinations. The historical rows use the new scalar/deviator ambient projection, so their normal derivatives have the new head semantics. The held state inventory stays out of the optimizer.

Use center values and paired .001-step differences per training state, one normal axis and one of three physical tensor directions selected deterministically. Perturb normals in radians with fixed world view and ambient logits. Perturb log-SPD along a Frobenius-orthonormal symmetric tangent basis using congruence by the current square root. Optimize conditional moments, masses and unnormalized harmonic integrals with fixed norm floors and their derivative terms. Run one Adam fit with learning rate .001, batch 64 and 3,000 updates. Export the final map in numeric NPZ and keep count, loss and source receipts. There is no held-set selection.

## Evaluation and decision

Compute exact surrogate derivatives in its smooth regions with forward AD. Compare both normal axes and all three tensor directions with held teacher centered derivatives. Also compare normal derivatives with a transported physical tensor to distinguish frame motion from the ambient head response. Measure relative error with the inherited Gate 28 floors. Use the nominal p95 limits .08 feature, .20 normal and tensor, .02 mass and .12 mass Jacobian. Preserve nominal feature maximum .30, stress feature maximum .40 and stress normal and tensor p95 .35. Require the finer independent comparisons for both historical grazing normal probes individually to meet .35. Publish teacher resolution and step differences separately. Their prespecified p95 ceilings are .12 for independent normal and tensor agreement, .01 for mass and .04 for the finer normal step check. Report FP32 versus FP64 and tangent-gauge agreement. Require FP32 normal p95 ≤ .035 and maximum gauge relative difference ≤ 1e-10 in FP64.

Use a positive band-limited RGB light and fixed channel-specific Fresnel mixture for exact moment-based RGB and normal-descent diagnostics. Use observations at a fixed, slight normal displacement. Report wrong or flat descent, excluding and counting negligible reference gradient vectors. This evaluates the analytic kernel under a fixed light. The Gate 27 C-style fitted-light decoder, shared nuisance profiling, actual composited geometry gradients and native GPU cost remain later checks using the admitted evidence and protocols. The fit alone grants no geometry-training admission. Gate 28 online integration remains blocked.

Time the fitted approximation with the shared 512-point NeRO appearance fixture and its original N and project G controls. Keep the inherited 4× G CPU ceiling and report N separately. The focused CPU development check used unfitted weights. The measured forward/backward medians were 43.10 ms N, 63.90 ms G and 45.45 ms for the approximation. The polar teacher reference agreed within 4.10e-12 absolute. The surrogate AD and centered checks agreed within 5.39e-8 absolute on the small panel. Gauge value agreement was 3.89e-16 absolute. The disjoint sampling, stress/held dispatch, known-light sign and derivative-loss backward checks passed. Benchmark results are local fixtures. Learning accuracy, grazing teacher convergence and end-to-end rendering cost remain unmeasured.

## One-shot execution proposal

- Protocol `sphere-dual-moment-fit-v1`
- Freeze SHA-256 `93d4251164ce3e6cf9730f9ce59689a28e304047ee7e2e1158a49867e9076282`
- Fresh output `/home/isavand/paper/evidence/sphere-dual-moment-fit-v1-894ae812fc0f44ce9c76a67babf8db2`
- Four CPU cores, 24 GiB process address-space limit, 128 MiB artifacts, 10,800-second watchdog and 30-second kill grace
- 262,029,312 planned teacher directions with a 280,000,000 hard cap. No GPU work, geometry or material training, checkpoint reads, acquisitions, retries or feature-size sweep
- Estimated 10–25 minutes from the small CPU measurements of roughly 1.33M radial nodes/s and 97k independent nodes/s, plus optimizer and reporting time

After separate approval, use the clean approved commit and set `APPROVED_COMMIT` and `APPROVED_FREEZE` to the approved hashes. The fresh directory is the one-shot claim. Preserve any failure or failed scientific threshold.

```bash
export APPROVED_COMMIT APPROVED_FREEZE
export MOMENT_AUTH=/home/isavand/paper/evidence/sphere-dual-moment-fit-v1-894ae812fc0f44ce9c76a67babf8db2-authorization.json
export PYTHONPATH=. CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
/home/isavand/farima/bin/python3 -B - <<'PY'
import json
import os
from pathlib import Path
from experiments import fit_sphere_moments as fit

freeze = json.loads(fit.FREEZE.read_text())
assert fit.digest(fit.FREEZE) == os.environ['APPROVED_FREEZE']
path = Path(os.environ['MOMENT_AUTH'])
with path.open('x') as stream:
    json.dump(dict(approved=True, protocol=freeze['protocol'],
                   commit=os.environ['APPROVED_COMMIT'],
                   freeze_sha256=os.environ['APPROVED_FREEZE'],
                   output=freeze['output'], limits=freeze['limits']), stream)
PY
(
    ulimit -v 25165824
    timeout --foreground --signal=TERM --kill-after=30s 10800s \
        taskset -c 0-3 /home/isavand/farima/bin/python3 -B -m experiments.fit_sphere_moments \
            --authorization "$MOMENT_AUTH"
) >"${MOMENT_AUTH%-authorization.json}-console.txt" 2>&1
```

The fit emits progress, target and held inventories, optimizer loss, numeric map parameters, accuracy and work receipts. The terminal exit status remains separate from numerical and scientific gate results.

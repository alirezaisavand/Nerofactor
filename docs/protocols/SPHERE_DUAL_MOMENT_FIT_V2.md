# Sphere dual-moment approximation V2

Prepare one scalar-anchored residual fit. V1’s teacher and CPU cost passed while its feature and derivative accuracy failed, including at the polar and isotropic limits. V2 keeps the physical kernel, the two 72-slot blocks and their separate masses. [V1 results](../results/anisotropic_geometry/dual-moment-fit-v1/RESULTS.md)

## Numerical design

The scalar anchor tabulates isotropic Kurt/Beckmann moments of the same conditional measures in the reflection frame. It uses 65 incidence knots and 65 log mean-squared-width knots with compact tensor-product C1 Hermite interpolation. Symmetry fixes the scalar phase. Bounded spin coordinates leave the correct vanishing orders at the pole. Two shrinking offset probes determine the first-order polar coefficients without dividing high bands by vanishing powers. The prepared table is fixed and hash-bound. The angular approximation and its derivatives near polar incidence retain the one-sided outgoing horizon convention.

The anisotropic map predicts a gauge-covariant residual using the V1 rotation and harmonic layout. Terms independent of the explicit spin-two power are modulated by either squared deviator magnitude or a signed alignment invariant. The remaining terms carry the deviator explicitly. This makes the forward residual exactly zero at isotropy while preserving a linear response to anisotropy. Spin magnitudes are smoothly compressed to improve coefficient conditioning without dividing by zero. The physical mass of the zeroth contribution uses a log correction around the isotropic anchor. The fifth-to-zeroth mass ratio uses anchored log odds, including an explicit log-odds fitting term, so near-zero values can remain small. The output dimensionality stays 144. The upper bands receive extra conditional-value and derivative weight in the original mixed conditional and energy-weighted objective.

Reuse all 8,192 authenticated V1 training states, their centered derivative labels, and the V1 development captures. Precompute the center and four displaced input states and their scalar table values in FP32. Optimize 30,000 Adam updates of 64 states. Warm up linearly from .0002 to .001 over updates 1–500 and cosine-decay to .0001 at update 30,000. Keep the fixed endpoint and no hyperparameter sweep. The authorized fit requires **zero teacher directions**. The only new physical data are the prepared scalar grid, its polar probes and the scalar validation panel. [Focused preparation evidence](../results/anisotropic_geometry/dual-moment-fit-v2-preparation/)

## Development versus final admission

Score the trained model against the saved 512 V1 development states, 16 stress states and 32-state independent quadrature audit. Keep all V1 numerical thresholds and norm floors. Report conditional and energy-weighted moments and Jacobians, mass and log odds, exact-isotropic rows, historical grazing rows, FP32 agreement, tangent gauge and 512-point original N and G fixture timing. The V1 archive carries the teacher-resolution and step witness. Its exact displaced RGB target is absent. For a fair same-target normal-descent comparison, use the archived teacher value plus its recorded Jacobian times the original displacement for **both** V1 and V2. Report the result as linearized and preserve the original exact V1 statistic separately.

The freeze reserves 512 untouched intrinsic cells unused by V1 training or development. Select them in frozen order, with one reproducible jittered state per cell, following the V1 local-coordinate transform, world rotation and ambient cross-term procedure. The independent seeds and cell-identity digest are frozen. These cells receive no labels, model evaluations, or acceptance decision in this batch. Even a full development pass needs independent final admission. The future native shader, fitted-light gradient transfer, and I-A/T-A histories remain separate.

## Execution proposal

- Protocol `sphere-dual-moment-fit-v2`
- Freeze SHA-256 `08dfa7cdcc7c00d603a46f3427b9f8099b54e9bb1229e4142de2e713f250ce23`
- Fresh output `/home/isavand/paper/evidence/sphere-dual-moment-fit-v2-77342e82e2714cd3811e96fdbc61c5bb`
- Four CPU cores, 24 GiB address-space cap, 128 MiB outputs and 7,200-second watchdog plus 30-second kill grace
- Estimated 5–10 minutes from the focused cached-stencil benchmark, plus final development scoring. No GPU, new references, baseline reconstruction, geometry training, retries, or feature-size changes.

Use a clean checkout of the approved source. Set `APPROVED_COMMIT` and `APPROVED_FREEZE` to the separately approved identities and run this exact procedure. The authorization file and output directory must be fresh.

```bash
export APPROVED_COMMIT APPROVED_FREEZE
export MOMENT_AUTH=/home/isavand/paper/evidence/sphere-dual-moment-fit-v2-77342e82e2714cd3811e96fdbc61c5bb-authorization.json
export PYTHONPATH=. CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
/home/isavand/farima/bin/python3 -B - <<'PY'
import json
import os
from pathlib import Path
from experiments import fit_sphere_anchored_moments as fit

freeze = json.loads(fit.FREEZE.read_text())
assert fit.v1.digest(fit.FREEZE) == os.environ['APPROVED_FREEZE']
with Path(os.environ['MOMENT_AUTH']).open('x') as stream:
    json.dump(dict(approved=True, protocol=freeze['protocol'],
                   commit=os.environ['APPROVED_COMMIT'],
                   freeze_sha256=os.environ['APPROVED_FREEZE'],
                   output=freeze['output'], limits=freeze['limits']), stream)
PY
code=0
(
    ulimit -v 25165824
    timeout --foreground --signal=TERM --kill-after=30s 7200s \
        taskset -c 0-3 /home/isavand/farima/bin/python3 -B -m experiments.fit_sphere_anchored_moments \
            --authorization "$MOMENT_AUTH"
) >"${MOMENT_AUTH%-authorization.json}-console.txt" 2>&1 || code=$?
printf '%s\n' "$code" >"${MOMENT_AUTH%-authorization.json}-exit-code.txt"
exit "$code"
```

Scientific threshold failures are retained in the development receipt. A mandatory execution or numerical error leaves partial output and stops the batch.

# Sphere B-K escape-step and spectral-conditioning ablation

Independent loss favored widening at 2k and narrowing at 4k. The median fixed-eigenbasis physical-width derivative fell to 2.97e-8 at 4k, while the native estimator and AD/FD contrasts at that state remained unresolved. This protocol tests escape from the saturated coordinate, then permits one matched ablation if the fixed-field gate passes. [Verified mechanism diagnostic](../results/anisotropic_geometry/stage2-identifiability-v3/bk-width-execution/RESULTS.md)

## Fixed-field gate

Reuse the archived 4k numeric field on the same 32 camera-5 rays, with known HDR and matching observed RGB. Hold geometry, director, minor width, color and metallicity fixed. Both proposals receive the same signed scalar gradient +.021918826826919913, the archived pooled independent physical-width slope. The common signed information isolates the coordinate effect.

- **Pre-bound update.** Invert the D9 width map at the archived width, multiply the gradient by the map Jacobian, and take the first scalar Adam step with zero moments, archived update-4k learning rate and accepted .0001 epsilon. Decode and cap physical displacement at .01. This is a coordinate-level control with the original optimizer's first-step scaling. The historical parameter state and Adam moments are outside the diagnostic.
- **Physical update.** Apply the same sign as an inward physical-width step of .01 and recover its pre-bound coordinate by inversion. Verify exact correspondence to the saved −.01 candidate.

Reuse the converged base and inward radiances and their 1,024 paired native tapes. Integrate the original-coordinate candidate with the verified mechanism-diagnostic quadrature and render it with the same 1,024 native seeds. Compare per-ray and pooled losses, both motions, and block-jackknife uncertainty. Admit training only if the original motion is at most 1% of the cap, the physical step respects the cap, the physical step lowers pooled independent loss against both the base and original proposal in all four coarse/fine scramble witnesses, and its paired native loss change versus baseline has a 95% upper bound at most .02 times sqrt(.001). The nonharm margin uses the Charbonnier floor. The fixed-field gate tests the existence of a useful physical displacement. The training history tests a distinct objective intervention.

## One training intervention

Add a one-sided spectral hinge to the unchanged B-K objective:

$$
P = \frac{\lambda}{2}\,\operatorname{mean}\left[\max\left(0,\frac{z_+-2}{2}\right)^2\right],
\qquad \lambda=.01\sqrt{.001}.
$$

Here `z₊` is the largest eigenvalue of the existing projected, anchored pre-bound 2×2 tensor. At the knee `z₊ = 2`, the covariance eigenvalue response is `5^(-3/2) = .08944` times its central response. The penalty is zero at the accepted initializer and has continuous first derivative at onset. Its scale is 1% of the Charbonnier floor, with one knee's excess costing half that scale. The choices use the bounded map and existing objective scale. Authored widths are excluded from the training loss and hyperparameter selection.

The penalty gradient above the knee is `λ(z₊ − 2)/4`, even where the rendering derivative through the width map is small. The largest eigenvalue is tangent-gauge invariant. At isotropy the norm implementation supplies a finite symmetric subgradient. The six-entry Ambient representation, forward tensor, physical range, BRDF, visibility and fixed HDR remain unchanged.

Direct physical-gradient preconditioning would require inverse-Jacobian scaling plus gain or trust-region controls near saturation. At the archived 4k state `1/J` is approximately 3.4 × 10⁷. Transporting an ordinary physical-coordinate gradient step to the pre-bound coordinate scales the pre-bound gradient by `1/J²`. This also amplifies uncertain native gradients and interacts with the other tensor coordinates and shared Adam moments. The deterministic hinge leaves the renderer gradients and optimizer mechanics intact, while adding a preference against extreme logits. Evaluate potential bias through physical and relighting metrics alongside saturation.

## Conditional training and held evaluation

Train one fresh B-P history for exactly 10,000 updates against archived B-K. Reuse the authenticated 2,848 fitting observations, seed, optimizer, schedules, photometric and Gaussian tapes, priors and fixed-light dispatch. Match all 5,120,000 training exposures, the 2k validation cadence, and diffuse-white .01. Verify the exact initializer and full random-input ledgers. Record penalty activity and spectrum summaries at each update, and one additional penalty reverse sweep at each of the six existing diagnostic steps.

Evaluate on all ten common held cameras. Reuse B-K's converged independent original and rotated HDR results and render only the new B-P endpoint. Use the accepted adaptive quadrature to level 21 and the original held tolerances of .003 absolute and .002 relative. Score Q median/p95/p99, width biases and saturation, anisotropy, common-eligible orientation, color, metallicity, total/diffuse/specular errors, validation trajectories and compute. Keep Oracle Beckmann as the primary rendering comparison and Cycles as transport-mismatch context. Interpret saturation jointly with material and independent rendering accuracy. This is a fixed-seed known-light study.

## Bounded batch

Execute escape, file-only admission, B-P training and verification, then independent B-P held and reporting. Escape allows at most 450 million independent direction/visibility/light slots and 1,024 paired native calls with 50,331,648 native shadow slots. Training retains 7,866,753,024 shadow slots including validation and five new owned checkpoint reads, with 36 total diagnostic reverse sweeps. Held allows four billion direction/visibility slots and eight billion light slots. Preserve the pinned A100 GPU 0, four CPUs, 64 GiB RAM with no swap, .25 CUDA allocator limit and existing native caps. Zero historical checkpoint reads or automatic retries.

The escape, training and held watchdogs are 1,800, 9,000 and 7,200 seconds, with 22,500 s overall and 30 s host kill grace. Escape and held outputs are each capped at 512 MiB. The original per-arm training cap is 8 GiB. Archived B-K took approximately nine minutes. Estimate 15–35 GPU minutes for the complete batch, depending on held refinement. A mandatory failure stops the batch with evidence preserved.

- Protocol `sphere-bk-conditioning-v1`
- Freeze `docs/protocols/SPHERE_BK_CONDITIONING_V1.freeze.json`
- Fresh output `/home/isavand/paper/evidence/sphere-bk-conditioning-v1-a85130ad16e546c0a4577782a846887f`
- Launcher `experiments/run_sphere_bk_conditioning.sh`

After approval of the exact clean commit and freeze, generate fresh authorization and launch from persistent tmux:

```bash
export SPHERE_BK_CONDITIONING_AUTH=/home/isavand/paper/evidence/sphere-bk-conditioning-v1-authorization.json
/home/isavand/farima/bin/python3 -B - <<'PY'
import os
from pathlib import Path
import subprocess
from experiments import sphere_bk_conditioning as p
freeze=p.ROOT/p.FREEZE
digest=p.g.digest(freeze)
commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
p.g.write(Path(os.environ['SPHERE_BK_CONDITIONING_AUTH']),
          p.authorization(p.frozen(freeze,digest),commit,digest))
PY
bash experiments/run_sphere_bk_conditioning.sh
```

# Sphere uniform-width conditioning diagnostic

Keep B-K as the strongest verified fixed-HDR neural-field baseline. B-P is a negative ablation. Its lower major-width saturation came with worse tensor tails and independent relighting. This two-arm experiment tests the roughness coordinates in a spatially uniform field. [B-P results](../results/anisotropic_geometry/stage2-identifiability-v3/bk-conditioning-v2/RESULTS.md)

## Matched optimization

Use the same Oracle mesh and BVH, HDR-only illumination, model-matched Beckmann RGB, 2,848 fitting observations, camera-5 validation panel and ten-camera held evaluation as B-K. Each arm optimizes six shared scalars: two ordered principal widths, three linear base-color channels and metallicity. Both use the authenticated authored director as a fixed tangent field. The CPU staging payload includes only the director, geometry and RGB for the admitted fitting and validation observations. Authored widths, color, metallicity and held observations are reserved for offline evaluation. Orientation is supplied, so it is not a recovered quantity in this study.

- **D9** uses the exact D9 spectral map (w(z)=\sqrt{m+s,z/\sqrt{1+z^2}}), where (m=(1+.04^2)/2) and (s=(1-.04^2)/2). The two logits are eigenvalues in the fixed authored basis. At a crossing project to their pooled logit, preserving the axis assignment.
- **Physical** uses (w=w_0+J_0 x), where (J_0) is the D9 width derivative evaluated at the common initialization. Project the resulting widths onto (.04\le w_{\mathrm{minor}}\le w_{\mathrm{major}}\le 1) after Adam, clipping and pooling at a crossing. The constant affine scale is a change of units. The physical-width derivative stays nonzero at the boundary and inward Adam steps remain admissible.

Both arms start at widths (.52, .48), linear base color (.5, .5, .5), and metallicity .5. The common widths come from the D9 weak-start policy and the scalar starts are neutral. Use common sigmoid coordinates for color and metallicity. The width-coordinate Jacobians agree at initialization, so before projection the initial gradients, Adam units and infinitesimal physical update scales agree. The actual initial RGB and gradients and first nonzero physical update are checked. Once the paths leave the start, D9's nonlinear Jacobian and Adam state can diverge. This comparison estimates the effect of the coordinate policy including the stated projections.

Preserve the original Adam/AMSGrad settings, epsilon .0001, gradient norm clip .7, learning-rate warmup and 100k schedule horizon, seed 6033, 512 observations per update and fixed 10k endpoints. Match B-K's photometric index and explicit Gaussian tape ledgers, and require identical default CUDA sampling tapes between the two uniform arms. Share the corrected tensor shader, stable HDR lookup, linear Charbonnier loss, legacy material priors and diffuse-white .01. The scalar spatial perturbation evaluates to zero for a uniform material and still consumes its accepted draws. Diffuse-white has zero material derivative under the fixed light. No B-P penalty enters either objective.

## Evaluation and interpretation

Record each update's widths, raw coordinates, gradients, scalar parameters and objective terms, with matched eight-draw native validation every 2k including initialization. Independently integrate original and rotated HDR on the same 2,800 held observations with the accepted QMC seeds, component tolerances and level-21 maximum. Compare against the existing model-matched Oracle truth. Report endpoint parameter errors, saturation at the accepted .995/.045 thresholds, normalized tensor errors, total/diffuse/specular RGB, trajectories and actual cost. Keep 10k primary for both arms. Use B-K results as historical context because fixing the director and replacing the shared neural field both change its experiment.

If Physical recovers widths and relighting better while D9 saturates under matched exposures, that supports a role for the nonlinear map even without a neural field. If both converge well, the original B-K failure may depend on neural-field optimization or the jointly learned director. This experiment cannot distinguish those two changes. If both retain width bias, examine accompanying color/metallicity errors and independent components for evidence consistent with coupling or the shared stochastic and regularized objective. Neither a poor fit nor a successful fit alone identifies a global optimum or rules out material ambiguity.

Five focused CPU checks cover the D9 spectral map, matching initial derivatives, both ordering projections, the paired trainer entry on a synthetic CPU fixture and authenticated payload staging. The mathematical and two-step fixtures also passed on pinned Python 3.8.10 and Torch 1.8.1+cu111 with CUDA unavailable. A file-only smoke test replayed ten archived held captures and wrote the pooled report and figure. The captures were substitutes for the unexecuted uniform endpoints.

## Execution envelope

File-only input staging, sequential D9 and Physical training, file-only pairing and endpoint admission, independent held rendering and report. Each arm has 10,000 updates, 5,120,000 fitting exposures, 10,048 native shader calls, and 7,866,679,296 native shadow slots. Held allows 4 billion independent direction and visibility slots and 8 billion light slots per arm. Use the pinned runtime on one A100 GPU 0, four CPUs, 64 GiB RAM without swap, 25% CUDA allocator limit, 128 PIDs and 2 GiB shared memory. Native train and held watchdogs are 4,800 and 3,600 seconds, with a 12,000-second host watchdog and 30-second kill grace. Each native phase has a 512 MiB cap and the entire batch a 2 GiB cap. Estimate 18–30 GPU minutes from the archived B-K and B-P costs. Retain all partial evidence and stop on mandatory failure. Zero retries, checkpoint loads or new truth-reference integrations.

- Protocol `sphere-uniform-width-v1`
- Freeze `docs/protocols/SPHERE_UNIFORM_WIDTH_V1.freeze.json`
- Fresh output `/home/isavand/paper/evidence/sphere-uniform-width-v1-241fb804fc444290a90bb4fa6355cbb`
- Launcher `experiments/run_sphere_uniform_width.sh`

After approval of the exact commit and freeze, generate the authorization in the clean checkout and invoke the tracked launcher inside a persistent tmux session.

```bash
export SPHERE_UNIFORM_WIDTH_AUTH=/home/isavand/paper/evidence/sphere-uniform-width-v1-authorization.json
/home/isavand/farima/bin/python3 -B - <<'PY'
import os
import subprocess
from pathlib import Path
from experiments import sphere_uniform_width as p

path = p.ROOT / p.FREEZE
digest = p.g.digest(path)
commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
p.g.write(Path(os.environ['SPHERE_UNIFORM_WIDTH_AUTH']),
          p.authorization(p.frozen(path, digest), commit, digest))
PY
bash experiments/run_sphere_uniform_width.sh
```

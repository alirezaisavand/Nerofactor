# Gate 35 · Bear stability strength and curvature at 150k

**PROCEED after exact execution approval.** Screen two isolated interventions against authenticated Gate 34 V3 A. The researcher reports that the original thesis reconstruction also missed the Bear tray with foreground-only mask supervision, and that stronger stability historically improved the tray. The first observation lowers the priority of removing the background term as a standalone intervention. The second motivates testing a higher stability coefficient. These reports leave both causal questions open. [Gate 34 results](../results/publication_gate34/complete-v3/RESULTS.md)

| Arm | Source | Stability | Optimized curvature |
| --- | --- | ---: | ---: |
| A | Archived Gate 34 V3 original normalization | 3 | .001 |
| C | Fresh `strong` | 10 | .001 |
| D | Fresh `zero` | 3 | 0 |

All arms use original inner and outer normalization, radial bounds .1 and 1.05, the stability plateau through step 500 and the cosine taper to zero at 1k. The early .1 mask schedule rejoins the original schedule at 1k. The combined foreground/background mask, separate opacity term, RGB, Eikonal, occlusion, appearance, acquisition, seed 6033, initialization, optimizer and 300k LR horizon carry forward. Stop both histories at exactly 150k. Commit `e421a55a16b6f3fe78f0419de78f7ba1dd00beb9` contains a source default of 10 and a different stability schedule. It supplies coefficient precedent only. No successful historical run was authenticated for that coefficient. [Pinned stability arithmetic](../../scientific_sources/geometry_g/network/loss.py)

## Native diagnosis

The Gate 34 A numeric receipt, host exit and cleanup records, verification, endpoint mesh, early numeric snapshots, and continuation sidecars were reconciled without loading a historical checkpoint. Each new trainer checks initial network fingerprint, initial ray panel and training prefix, model and renderer settings, FG witness, loader, optimizer and scheduler against A before training, allowing the explicit stability coefficient change. Step 1k requires the natural validation and fresh owned checkpoint roundtrip. Optimization and geometry trajectories may differ by design. The only archived file in the fitting worker's auxiliary mount is A's numeric training receipt.

- The existing first-1k observer records each inner and outer hinge's population, positives, threshold count, mean and maximum, normalization branch and weighted loss. The eight established probes record raw and weighted parameter-gradient norms, direction cosines, native backward agreement, Adam moments and actual parameter updates. Six existing 64³ snapshots retain coarse geometry and fitting opacity. Compare realized activation and gradients to A. On an identical graph the stability coefficient alone multiplies the stability gradient by 10/3. The treatment trajectory can change the graph, active samples, normalization branch and Adam moments.
- The native curvature term averages `acos(clamp(dot(n, n_shifted), -1+1e-6, 1-1e-6))/pi` over unit-domain samples. Each shift adds `1e-4 * cross(n, normalize(random_direction))`. For the ordinary `N×3` case the norm of that cross product depends on the random angle, so the displacement varies up to about `1e-4`. The inherited `torch.cross` default selects axis 0 when `N=3`. The observer records that case and leaves the dispatch intact. The upper FP32 clamp begins at a normal change of about .08156°, and prevents a local dot gradient above its upper endpoint. A nonzero loss floor can coexist with saturated samples. [Pinned curvature forward](../../scientific_sources/geometry_g/network/renderer.py)
- C and D record displacement, unclamped dot, clamp counts and local clamp-gradient eligibility at the eight early probes and the last training forwards before natural 15k, 50k and 150k validation. The native unshifted `abs(SDF) <= .01` defines the near-surface diagnostic cohort. This is an SDF-value proxy, in normalized model coordinates. Clamp eligibility counts describe the local angle path. Shared-SDF parameter norms also depend on normal and ray derivatives, reductions and cancellation.
- D's loss multiplies the native curvature mean by zero, preserving the forward, its random draw and all other objective terms. Early counterfactual raw curvature gradients are measured separately and excluded from the reconstructed optimized gradient sum. The three later probes compare raw curvature, RGB and Eikonal gradient norms and cosines and record their actual weighted values. The later probes are partial measurements of the objective. There are no added diagnostic forward invocations beyond the inherited Gate 34 snapshots.
- Compare the initial pooled ray prefix and the recorded RNG states of both shuffles against A. Count exact positional agreement in the final composed ray vector. Identical seed and algorithm allow treatment-dependent realized ray-order differences. Keep both 149k and 150k continuation captures and 149,001 native successor witnesses. Continuation and restoration replay require separate approval.

## Endpoint comparisons

Use the Gate 34 domain-aware 512³ extraction and fixed scan alignment. A–C and A–D use separate pairwise valid supports, alongside own support and the four-method intersection. Prioritize signed recess and absolute bias, wall height and inclination, floor relief amplitude and error, rim and body depth/normal tails, cross sections, bidirectional distances, F-scores and missing/excess counts. Retain topology and fitting-support diagnostics. Carry continuous B's archived own-support metrics and Gate 31's 300k metrics as context. A's published recess is −.01640 versus the scan's +.07729, with absolute bias .09369. The primary question is whether an intervention measurably restores concavity and detail at the fixed screening endpoint while preserving body accuracy and coverage. The single-seed 150k experiment cannot settle transfer or final 300k behavior.

## Exact execution proposal

| Binding | Value |
| --- | --- |
| Source | Published commit containing this freeze |
| Protocol | `bear-geometry-regularization-gate35-v1` |
| Freeze | `docs/protocols/BEAR_GEOMETRY_REGULARIZATION_GATE35_V1.freeze.json` |
| Freeze SHA-256 | `002e0495f31c5f6b5983c5d1cc4fee2d332b5ce3632f25bec330d9e7387ee82e` |
| Fresh output | `/home/isavand/paper/evidence/bear-geometry-regularization-gate35-v1-40e114e9e73f4d88962efe42fa11cabd` |
| Image | `sha256:40024bfedce45251e359d6af63f26bf5a497136d2916d8b06046cc09b5f45331` |
| Geometry source | `79252178e65914ad1acbc14790b1514f276bfea0` |
| Launcher | `experiments/run_bear_regularization_gate35.sh` |
| Authorization variable | `BEAR_GATE35_AUTH` |

After approval, generate the exact JSON using `experiments.bear_regularization_gate35.plan` and `authorization` with the approved commit and digest. Bind the complete work, resources, diagnostics, checkpoint-read, regional and continuation-state dictionaries. Use the persistent tmux launcher for C training → C extraction → D training → D extraction → file-only verification. Stop on the first mandatory failure and preserve evidence.

| Limit | Per arm unless specified |
| --- | --- |
| Training | 150,000 optimizer returns, 76,800,000 rays and 12,288,000,000 final sample slots |
| Natural validation | 150 calls, 7,372,800 rays and 1,179,648,000 final sample slots |
| Inherited prefix | 6 coarse 64³ grids with 1,572,864 SDF points and 768 fitting panel rays, plus up to 64 component reverse sweeps |
| Added probes | 11 captures, at most 901,120 curvature samples and 9 later reverse sweeps per arm. D alone has up to 8 extra early raw-curvature sweeps |
| Checkpoint reads | 4 total, one fresh 1k lifecycle load and one fresh 150k extraction load per arm |
| Extraction | 134,217,728 grid points, 512 SDF gradient points, 1,536 witness points, 67,682,304 primary ray slots |
| Offline comparison | 5,898,240 held closest-hit rays over A/C/D, 89,610 tray profile rays, 1,000,000 new distance queries. Reuse A's and Gate 31's saved bidirectional distances |
| Hardware | A100 GPU 0, allocator .75, four CPUs, 128 GiB RAM without swap, 256 PIDs, 4 GiB shared memory and 16 GiB output per native phase |
| Time | Train 72,000 s outer and 71,940 s inner, first checkpoint by 5,400 s. Extract 14,400 s outer and 14,340 s inner. Verify 7,200 s. Batch 181,800 s and 30 s kill grace |

Zero historical checkpoint reads, retries, continuations, material updates, segmentation, or independent rendering. Both existing Bear material endpoints, all Gate 34 evidence and the pinned sources remain immutable. Sphere authentication is pending. Smoothcylinder remains reserved.

Preparation passed 30 focused CPU checks across Gate 35 and the inherited Gate 34 lifecycle. The tests exercise both generated startup bindings, both exit paths, fitting mount isolation, all four phase dispatches, parities of the pinned curvature values, gradients and CPU RNG, exclusion of D curvature from the backward comparison, and the file-only verifier's support/endpoint bindings. These tests and the numeric archive checks establish readiness. They leave GPU performance and the scientific outcomes to the authorized run.

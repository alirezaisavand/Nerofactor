# Gate 23 v2 — focused isolation and pooled reporting correction

**PROCEED to separately authorized execution after review.** This version
supersedes preparation at `0da50c47297ad37ee4ffb1659b999cebf5dcba48`.
Preserve the [v1 protocol](BELL_PRACTICAL_JOINT_GATE23_V1.md), freeze and
preparation records unchanged. All scientific definitions, numerical thresholds
and work ceilings in that accepted design carry forward.

## Fitting-worker mount boundary

Create a fresh `fitting-worker` directory inside the new batch. Bind only that
directory at the fitting container's `/outputs`. The inherited trainer still
creates `/outputs/Final-Ambient-Joint` itself and requires that path to be fresh.
The batch root, independent reference outputs, third-light truth, compatibility
numeric arrays and host console logs are outside the fitting output mount.

The fitting input mounts remain the reconstructed data and the two scalar public
compatibility admission JSONs. Source and authorization are read-only. Pinned
construction metadata remains unchanged for exact state-signature checks. Its
presence does not authorize analytic-light evaluation: the existing learned-only
dispatch guard and forbidden analytic-light callback remain in force.

Only after container removal, rename the native history into the batch's usual
`Final-Ambient-Joint` location. Both paths are on the same filesystem. Preserve
receipts, relative filenames, native identities and all numerical bytes without
rewriting them. Apply collection to successful and failed histories. If collection
cannot finish, retain the worker root and stop. Never overwrite an existing
collected history. Other phases retain their original mounts and scientific APIs.

Focused CPU fixtures execute the actual Bash mount branch and collection
function. They check that prior phase references lie outside accessible data,
scalar-admission and writable-output roots, and that both completed and partial
history collection preserves hashes and inodes. Docker and scientific models are
not invoked by those tests.

## Pooled held-camera reporting

For each of the existing five routes, each compatible support scope and each
diffuse/specular/total RGB component, pool the five cameras using:

- `SSE = sum_camera sum_pixel,channel (prediction - target)^2`.
- `TSS = sum_camera sum_pixel,channel target^2`.
- `N = sum_camera number of supported scalar channel observations`.
- `RMSE = sqrt(SSE / N)` and `relative_L2 = sqrt(SSE / TSS)`.

Record pixel and scalar counts, SSE and TSS. A zero target norm has undefined
relative L2, represented explicitly as null. These are pixel-weighted metrics,
not averages of camera scores or area-weighted surface metrics. Retain all
existing per-camera metrics, undefined-support rules and full-raster accounting.
True-material routes retain their qualified support; they gain no invented
labels on unmatched geometry.

On identical common-valid L1 support, define geometry residual as true receiving
material minus true Oracle radiance, material residual as recovered material
under L1 minus true receiving radiance, and light residual as estimated-light
reconstruction minus recovered-material L1 rendering. Pool squared norms and
twice the pairwise inner products separately for diffuse, specular and RGB.
Report L2 norms, RMSE, raw cross sums, normalized cross terms and the numerical
squared-norm closure. This is an ordered residual identity with interacting
terms, not an independent additive causal decomposition. Reuse saved captures
only; no new rendering is introduced by reporting.

## Unchanged science and execution envelope

Retain the admitted mesh, 491,272 fitting rows (including excess and unmatched
hits), original split, exact optimizer-loop AST, initial weights, seed 6033,
diffuse-white .01, 10k endpoint, five fresh owned checkpoint roundtrips, 24-point
independent compatibility panel, 330 third-light reference additions and all
five held rendering routes. Preserve 5,120,000 photometric exposures and all
original compatibility/convergence gates.

The corrected runtime image, A100 GPU 0, four CPUs, 64 GiB/no swap, 25% CUDA
allocator, 128 PIDs, phase limits, 10 GiB batch cap and 29,400-second foreground
envelope are unchanged. Stop on mandatory failures without retry or extension.

The adjacent `BELL_PRACTICAL_JOINT_GATE23_V2.freeze.json` binds the exact sources,
unchanged data inventory and fresh output:
`/home/isavand/paper/evidence/bell-practical-joint-gate23-v2-7316f3825cda45ee9373aaa67423a9ba`.
Use `experiments/run_bell_practical_joint_gate23.sh` only after exact
commit/freeze/output-bound execution authorization. This preparation performs no
scientific rendering, checkpoint loading or optimization.

# Publication Gate 14 combined geometry and material relighting

## Scene and frozen inputs

Start from the accepted Gate 13 v3 results in
`9641571fed3cb68a1bc65367e55d56e9cb057cde`. Use the held views
11, 105, 114, 17 and 76. Score the 19,516 oracle-assisted common observations
on calibrated saved hits, with 4,307, 3,525, 3,430, 4,305 and 3,949 observations
respectively. O1 is the admitted perfect-synthetic-mask-assisted reconstruction.
The Gate 13 pair, its failure archive and its fixed endpoints are retained.
[Parent results](../results/publication_gate13/complete-v3/RESULTS.md) ·
[Prepared identities and work bounds](../results/publication_gate13/complete-v3/relighting-inputs.json).

Use the Gate 6 environment, analytic L2 rotated 45 degrees around normalized
(1,1,1). Keep linear exposure one and zero indirect light. Evaluate true and
recovered material on each geometry. True Oracle uses the analytic field at
Oracle hits. True O1 evaluates that same analytic definition at O1 hits in its
receiving plane. The recovered roles use Gate 13's accepted 10k world tensors,
base color and metallicity. Recover principal widths and directors in each
receiving plane with the accepted Gate 6 numerical export check. Geometry,
camera rays, outgoing directions and support are the original input arrays.
[Prospective design](BELL_GATE13_RELIGHTING_PROSPECTIVE.md).

## Shared integration and convergence

Run the accepted Gate 6 independent float64 Kurt quadrature once per geometry
and grid with two material roles. Both roles use the same world directions,
light and visibility at each observation. Recompute incident visibility
independently on each mesh with the admitted corrected tracer. Keep the native
shadow origin offset and depth convention, hemisphere midpoint rule, point batch
of four and direction chunks of 16,384. The execution uses two tracers, zero
primary rays, zero native material models, zero checkpoint deserializations and
zero optimizer updates. Only the 10k numeric map directories are mounted as
endpoint inputs.

The baseline uses 256² and 512² directions. Apply the existing .003 maximum
absolute RGB difference and .002 pooled relative L2 convergence independently
to diffuse, specular and total RGB for each of the four conditions. The Gate 12
selector treats the four roles as separate candidates. The fixed role order for
ties is Oracle true, Oracle recovered, O1 true, O1 recovered. Absolute failures
take precedence, followed by the descending discrepancy and ascending pixel
ID. When selected, refine one common pixel for **both** geometries and **all
four** roles on 1024² and 2048² grids. Retain the raw base captures, each
selected high-resolution pair, per-geometry visibility counts and the final
grid on every observation. Cap refinement at 32 per camera and 128 across the
batch. Stop on exhausted limits or unresolved convergence and preserve the
incomplete captures.

## Verification and scientific interpretation

The file-only analyzer verifies execution identity, cleanup, exact work
counters and raw artifact hashes before comparing outputs. It replays the
ordered refinement and each component gate from the raw captures. Require
finite nonnegative components, exact diffuse-plus-specular total, matching
saved pixel order, integer visibility counts within the grid size and the
complete declared capture inventory.

Report recovered Oracle and recovered O1 each against true Oracle. Also report
learned versus true within each geometry, true versus true across geometries
and recovered versus recovered across geometries. Preserve per-camera and
pooled RGB RMSE, relative L2, signed luminance and per-point tails for all
three components. Report two-grid uncertainty for each condition and the
contrast change between the two grids. Quadrature agreement is evidence about
discretization under these grids, with residual bias still possible.

Preserve the complete masks for the original and reconstructed rasters.
Defined foreground is the declared common support. Within a geometry, known
background includes that geometry's misses. Across geometries, a background
comparison is defined only where both miss. Retain missing and excess foreground
and invalid correspondence masks, including the original overlapping failure
reasons. Mark undefined foreground in the figures and exclude it from scores.
Report the known and undefined denominators and distinguish the common
foreground score from the known-background-inclusive score.

Use the saved geometry cohorts for grazing, normal difference over 15 degrees,
displacement over .01 and proximity to open boundaries. Report weak true and
weak recovered width gaps under the existing .1 definition. Keep the accepted
receiving-angle eligibility and angle arrays. Highlights are the top decile of
true Oracle specular luminance per camera, with separate membership under original
and rotated illumination and inclusion of ties. Report descriptive associations
of receiving Q error, absolute width bias, recovered gap and eligible angle
error with relit specular residual magnitude. Empty cohorts retain their counts.
O1's weak predictions and Oracle's substantial Q errors motivate these
comparisons. Changes in normals, visibility and material interact within the
observed residuals, which cannot be assigned to separate additive causal effects.

Produce shared-scale RGB and specular comparisons, physical width and gap maps,
RGB error maps, and empirical error distributions. Report the display-only
scales. Preserve the linear numeric channels and physical arrays in the analysis
artifacts.

## Exact execution envelope

| Work | Baseline | Ceiling |
| --- | ---: | ---: |
| Incident shadow directions | 12,790,005,760 | 14,132,183,040 |
| Environment point-directions | 12,790,005,760 | 14,132,183,040 |
| BRDF point-directions | 25,580,011,520 | 28,264,366,080 |
| Primary rays, models, checkpoint loads, optimizer updates | 0 | 0 |

Use the pinned corrected image
`sha256:40024bfedce45251e359d6af63f26bf5a497136d2916d8b06046cc09b5f45331`,
A100 GPU0, four CPU threads, 64 GiB RAM with no swap, 128 PIDs, .25 CUDA
allocator fraction and 2 GiB cooperative output cap. Render foreground timeout
is 7,200 s plus 30 s grace, with the 7,080 s inner timeout plus 20 s grace.
File-only analysis has a separate 600 s timeout plus 20 s grace. Use the
reviewed read-only mounts, non-root execution and networkless image.
The new illumination's runtime remains unmeasured.

Fresh output is
`/home/isavand/paper/evidence/bell-relight-gate14-7500784a8136412d8e3f42327d8b2637`.
The launcher is `experiments/run_bell_relight_gate14.sh`. After approval of the
exact commit, freeze SHA-256, image, work and output path, use the existing
foreground workflow with `BELL_RELIGHT_SOURCE` and `BELL_RELIGHT_AUTH`.
A native failure stops the sequence before scoring. A verifier failure leaves
the native captures intact and stops without an automatic retry.

## Preparation status

**PROCEED to execution review.** The preparation verified the ten exports and
five common supports from saved arrays, exercised pairing, bounded refinement,
support and contrast checks on CPU, and tested the analysis and figure layouts
with surrogate values from archived arrays. No relighting result is implied
by those checks. Scientific acceptance depends on execution and numerical
validity rather than a favorable recovery outcome. The new approval and output
directory are pending. [Research backlog](../RESEARCH_BACKLOG_GATE14.md).

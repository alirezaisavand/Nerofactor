# Gate 13 v3 execution repair

**FIX AND PROCEED** to review of the fresh matched-pair freeze. Execution still
requires approval of the new commit, freeze hash and output path. The v2 batch
stopped at 6,210 Oracle updates, before O1. The fixed 10k pair is pending.
[Preserved timeout evidence](../results/publication_gate13/timeout-v2/RESULTS.md).

## Output accounting

Every call to the native work guard still checks wall time and charges the same
shader, shadow and reverse-sweep counters. The output-byte check now reads a
running total. Application writers account for completed checkpoints, NumPy
archives, images, append-only observer tapes, and JSON writes at their write
boundaries. Each flat per-camera map directory is counted once when its writer
returns. The UTF-8 training log is counted before each buffered write, and its
size is checked when flushed. Atomic progress replacement accounts for both
files until the rename. The final receipt size is checked before writing it.

Reconcile the complete inventory after initialization, after each of the six
saved states and before successful finalization. Compare application file paths
and sizes exactly and include native runtime cache bytes in the same cap.
Reuse the final inventory for artifact hashing. A successful arm must report
eight full reconciliations and matching bytes before its receipt. A failed arm
preserves its artifacts and reconciles its partial inventory for the receipt
when there is space. The existing 8 GiB per-arm cap is cooperative. A synchronous
opaque writer can finish its current file or one camera directory before the
cap check rejects further work. There is no kernel quota.

On the saved 12,823-file Oracle tree, the CPU benchmark reconstructed the
1,356,811,296-byte inventory at the application writer boundaries and reconciled
it exactly. The original guard took about 0.205 s per scan at that tree size.
Cached checks were below 1 µs, file accounting took tens of µs per append, and
one camera directory took about 1 ms to account for. These measure the guard
and metadata work on the host. The original run's 86,602 inferred scans, growing
artifact spans and interrupted stack motivate the repair. Removed native wall
time has yet to be measured.
[Archive replay and CPU timings](../results/publication_gate13/repair-v3/offline-checks.json).

## Orientation replay

The attempt to replay the archived arrays in the pinned native image used a
read-only mount, no GPU and a bounded file-only entry point. Access to the Docker
socket was denied before container start. Host NumPy 1.21.5 and native NumPy
1.24.4 are recorded with the resulting host verification.

Retain the v2 absolute 2e−12-degree replay check as the first test. Where it
fails, compare the cosine reconstructed from the saved unoriented angle with
the clipped absolute major-axis dot recomputed from the archived frames and
truth. The fallback requires an absolute float64 dot discrepancy of at most
eight machine epsilons (1.78e−15), a small rounding allowance for the dot
reduction, angle conversion and inverse cosine round trip. The derivative of
arccos grows without bound as the dot approaches one. A fixed degree tolerance
therefore rejects some machine-scale differences in the underlying orientation.
Fail if the cosine comparison exceeds that allowance.

The original modulo-pi angle calculation, archived angle values, exact
eligibility masks and scientific metrics remain the basis for reporting.
Every other replay tolerance is inherited. The host check covered 512
camera-state archives and 2,026,676 observations. All 643 degree discrepancies
were equivalent under the proposed cosine check. The largest degree difference
was 1.50e−10 and the largest fallback dot difference was 3.33e−16. V3 analysis
records both the fallback count and maximum differences. The original strict v2
failure remains recorded. [Worst v2 witness](../results/publication_gate13/timeout-v2/source-and-timing-audit.json).

## Fresh pair and execution envelope

Inherit the [v2 scientific protocol](BELL_MATCHED_MATERIAL_GATE13_V2.md), including
its initialization signature projection, conditional native checks and the
immutable original Bell v3 data. The fresh order is K1-Oracle then K1-O1. Each
uses 10,000 optimizer returns, seed 6033, 483,062 matched fitting observations,
the original projection and RGB targets, and independent visibility for its
geometry. Sample tapes, indices, full initial-weight parity, evaluation cadence,
ten owned CPU checkpoint roundtrips and all 128-camera scoring remain required.
The pair uses the same K1 recipe, model, priors, optimizer, schedule and known
Bell environment. O1 is the perfect-synthetic-mask-assisted geometry derivative.
Common support uses the original oracle-assisted correspondence restriction.

The per-arm limits remain 8,940 s inside the container and 9,000 s foreground
with the original kill grace. The whole launcher remains bounded by 18,600 s
plus 30 s of grace. Early v2 timestamps span 520 s for the first panel and 387 s
from that panel to 2k. Repeating these observed spans at fixed cost gives
roughly 5,100 s for six panels and five training intervals, before startup,
verification and other overhead. This is a planning illustration rather than
a measured prediction for v3 or O1. Later v2 intervals grew with the output
inventory. The CPU benchmark addresses that growth, and the original caps leave
margin for remaining writes, work and final verification. Any timeout retains
partial evidence and stops the sequence.

Use the frozen corrected image `sha256:40024bfedce45251e359d6af63f26bf5a497136d2916d8b06046cc09b5f45331`,
GPU 0 (A100), four CPU threads, 64 GiB RAM with no swap, 128 PIDs, .25 CUDA
allocator fraction and 8 GiB per arm. Pair maxima remain 121,920 shader calls,
90,442,383,360 shadow slots, 60 diagnostic reverse sweeps and 20,000 updates.
Inputs, source and root are read-only with a non-root, networkless container.

The fresh output root is
`/home/isavand/paper/evidence/bell-material-gate13-v3-354f4ce4dc5b461da15e1d512ff7ca28`.
After fresh approval, bind it through the v3 authorization helper and use the
existing foreground workflow with `experiments/run_bell_material_geometry_gate13_v3.sh`.
The launcher and freeze bind the full pair and file-only analysis. This
preparation issued no execution authorization. The original 6k checkpoint is a
diagnostic artifact. [Research backlog](../RESEARCH_BACKLOG_GATE13.md).

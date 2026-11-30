# Gate 13 unseen-light follow-up

The completed 10k pair supplies numerical material arrays for five held-out
cameras (11, 105, 114, 17, 76) and 19,516 matched points. The prepared inventory
binds the ten exports, both meshes, the original ray and label inputs, and the
common-pixel inventory per camera. Saved world tensors passed the existing
Gate 6 physical-axis export check with maximum absolute reconstruction error
1.17e−8. Use the same receiving normals when recovering principal widths and
axes, and copy base color and metallicity directly from the exports.
[Prepared input inventory](relighting-inputs.json).

Use the predeclared L2 environment rotated 45° about normalized (1,1,1).
Keep exposure one and indirect light zero. Run true and recovered materials on
each of Oracle and O1. On O1, evaluate the fixed true material field at its
receiving position and normal. Reuse saved camera hits and outgoing directions.
Trace visibility once per geometry and grid and share it between the two
material conditions on that geometry.
[Prospective design](../../../protocols/BELL_GATE13_RELIGHTING_PROSPECTIVE.md).

Adapt the accepted Gate 6 two-material shared quadrature call to each Bell
geometry, using the same independent float64 Kurt kernel, 4-point batches,
16,384-direction chunks and corrected visibility backend. Reuse Gate 12's
paired refinement rule with each of the four conditions scored separately for
all RGB components. Evaluate the 256²/512² pair on every common point. If a
condition fails either .003 absolute or .002 pooled relative convergence,
select a point deterministically with the accepted rule (absolute failures
first, descending discrepancy, then pixel and condition order). Refine both
geometries and all four conditions at that pixel with 1024²/2048² grids.
Recheck every condition before accepting the camera. Retain the raw base and
refinement outputs, actual counters and stops. Cap refinement at 32 points per
camera and 128 across the run. Preserve evidence and stop on budget exhaustion,
material or geometry identity mismatch, or unresolved convergence.
[Gate 6 independent integration loop](../../../../experiments/donut_relighting_gate6_v1.py:92) ·
[Gate 12 refinement rule](../../../../benchmarks/bell_geometry_rgb_gate12.py:215).

The proposed ceiling is 14,132,183,040 shadow and environment directions each
with 28,264,366,080 BRDF point-directions. The expected baseline accounts for
12,790,005,760 shadow and environment directions each with 25,580,011,520 BRDF
point-directions. The draft resource envelope reuses Gate 12's pinned image,
A100 GPU0, four CPU threads, 64 GiB RAM, .25 CUDA allocator fraction, 128 PIDs,
2 GiB outputs, 7,080 s inner and 7,200 s watchdog with 30 s kill grace. Feasibility
of this envelope remains unmeasured for the new light. No primary rays, native
model construction or checkpoint deserialization are required.

Compare true versus recovered within each geometry, true versus true across
geometries and recovered versus recovered across geometries. Report linear RGB,
diffuse and specular errors on common support with convergence uncertainty,
highlight, weak-anisotropy, normal, grazing and displacement cohorts. Preserve
full-raster missing and excess foreground and the denominators for any
known-background scores. A geometry change also alters visibility and normals,
so report the conditional comparisons without subtracting them as an additive
causal decomposition. The minimum remaining preparation before approval is to
bind the shared-call adapter and launcher in a separate executable freeze.

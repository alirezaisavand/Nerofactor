# Gate 14 v2 capture-axis repair

The v1 batch stopped on the first baseline capture for camera 11. The accepted
Gate 6 integration returns axes `(role, pixel, component, channel)`. Gate 14
validates and refines arrays with axes `(pixel, role, component, channel)`. The
four conditions have no verified relighting results from v1.
[Failure evidence](../results/publication_gate14/failure-v1/RESULTS.md).

At the adapter boundary, v2 verifies the upstream shape and moves the role
axis behind the pixel axis before invoking the original validator. Pixel order,
role order, component values and visibility counts are retained. The original
validator and file-only replay operate on their existing point-first format.
Two focused synthetic tests check role and pixel identity through the real
adapter and paired replay, rejection of an unexpected upstream shape, and
the one-point refinement layout. Native behavior under the repaired adapter
remains unmeasured.

Use the full [v1 scientific protocol and execution envelope](BELL_UNSEEN_RELIGHT_GATE14_V1.md),
including its receiving-field and recovered materials, immutable geometry and
saved physical exports, rotated L2, five cameras, 19,516 common observations,
convergence gates and bounded paired refinement. The only rendering-path
change is the capture layout normalization after the accepted integration
returns. The verifier keeps all coverage, contrast, and scoring rules.
Preserve the v1 execution, freeze, authorization and failure files.

The fresh approved-once batch, if separately authorized, uses
`experiments/run_bell_relight_gate14_v2.sh` and writes to
`/home/isavand/paper/evidence/bell-relight-gate14-v2-efe5b91148ef4c45846abf3a3a52c9d9`.
The render ceiling is 14,132,183,040 shadow and environment directions each
and 28,264,366,080 BRDF point-directions. The existing 7,200 s render and 600 s
file-only analysis watchdogs, memory and storage limits apply. The preparation
made zero GPU calls, model loads or new checkpoint deserializations. The next
required step is approval bound to the fresh commit, freeze hash and output
path. The consumed v1 authorization cannot launch v2.

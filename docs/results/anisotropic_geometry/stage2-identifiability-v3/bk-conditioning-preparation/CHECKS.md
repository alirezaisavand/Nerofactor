# B-K conditioning preparation checks

The archived 4k learning rate is 0.000499094987702. Across the 32 camera-5 points, the proposed cold scalar Adam step has a maximum physical displacement of 3.85022e-11. The median width-map derivative is 2.96858e-8. The signed physical proposal moves inward by .01 and matches the converged archived candidate exactly. These are arithmetic checks on the saved field. The GPU escape comparison remains pending.

The 29 focused CPU tests cover the width calculation, zero initializer penalty, gauge and isotropy behavior, unchanged D9 tensor output, generated trainer, archive-backed gate calculation and conditional data binding. The gate fixture substitutes the saved baseline for the tiny original-coordinate step. The pinned Python 3.8 and PyTorch 1.8 container checks ran with CUDA hidden.

A file-only reporting smoke test used the authentic ten-camera B-K numeric captures as stand-ins for B-P. It exercised the 2,800-point pooled report, ten per-camera summaries and both figure writers. The fixture establishes the reporting path and is excluded from scientific results.

[Protocol and frozen budget](../../../../protocols/SPHERE_BK_CONDITIONING_V1.md)

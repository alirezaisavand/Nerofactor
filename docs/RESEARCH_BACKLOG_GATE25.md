# Geometry research opportunities

## Gate 24 and Gate 25 update · 2026-12-03

Gate 22 geometry and Gate 23 Final-Ambient-Joint remain the practical baseline. Gate 24 reduced median displacement and missed foreground while increasing normal-error tails, excess hits and independent specular error. Gate 25 isolates whether the degree-two tensor intervention behaves differently without explicit silhouettes. [Gate 24 results](results/publication_gate24/complete-v1/RESULTS.md) · [Gate 25 protocol](protocols/BELL_MASK_TENSOR_GATE25_V1.md)

## Gate 25 results · 2026-12-05

The tensor correction improves matched fixed-material rendering without explicit masks on Bell L1, but only partly recovers the lost silhouette support. Keep Gate 22/23 as the practical pipeline and defer RGB-only downstream material optimization. Prioritize independent realistic-object validation and a compatible external comparison. Retain native and foreground-normalized depth and normals, foreground opacity, signed mesh-intersection normals and an explicit opacity/mesh disagreement map in future diagnostic designs, including high-opacity mesh misses. Gate 25 added no native volumetric queries. [Four-cell results](results/publication_gate25/complete-v1/RESULTS.md)

| Priority | Opportunity | Scientific goal and cost |
| --- | --- | --- |
| Essential | Independent realistic-object validation and external comparison | Establish transfer and compare with prior methods on compatible acquisitions and metrics. Freeze the selected method before evaluating a realistic object. High publication value and acquisition cost. |
| High | Physically constrained higher-order anisotropic encoding | Test whether the current degree-two correction misses directional structure relevant to geometry. Preserve principal-axis symmetries and measure geometry and fixed-material rendering on matched support. |
| High | Deterministic directional integration | Use a small fixed directional rule as a higher-fidelity controlled comparison. Measure additional calls and gradients before a full history. |
| Conditional | Anisotropic FG | Isolate integrated reflectance and masking changes after there is evidence to distinguish them from the directional encoding. |
| Conditional | Directional visibility | Resolve lobe-integrated visibility separately from FG and encoding changes, concentrating diagnostics on measured grazing and self-shadow errors. |

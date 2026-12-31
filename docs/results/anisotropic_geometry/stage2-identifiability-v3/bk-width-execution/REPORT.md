# Fixed-field B-K major-width diagnosis

Signs apply to increasing physical major width. Negative slopes favor wider values.

| Archived field | Independent FD | Expected native FD | Native mean-radiance FD | Native AD | Median bound derivative |
|---|---:|---:|---:|---:|---:|
| 2000 | -0.114452 | -0.10106 | -0.116168 | -0.11305 | 0.17255 |
| 4000 | +0.0219188 | +0.00460117 | +0.0169587 | +0.0137835 | 2.9686e-08 |

## 2000 updates

Independent fine-stencil numerical proxy 0.00063916. The two stencils resolve 23 outward and 6 inward preferences among 32 rays.

| Paired slope contrast | Fine-stencil estimate | 95% tape interval |
|---|---:|---:|
| Expected native minus native mean-radiance loss | +0.015108 | [+0.01173, +0.018487] |
| Native mean-radiance minus independent loss | -0.0017158 | [-0.01191, +0.0084783] |
| Native AD minus expected-native finite difference | -0.011991 | [-0.046124, +0.022143] |

## 4000 updates

Independent fine-stencil numerical proxy 0.0017862. The two stencils resolve 3 outward and 25 inward preferences among 32 rays.

| Paired slope contrast | Fine-stencil estimate | 95% tape interval |
|---|---:|---:|
| Expected native minus native mean-radiance loss | -0.012358 | [-0.041128, +0.016413] |
| Native mean-radiance minus independent loss | -0.0049601 | [-0.031452, +0.021532] |
| Native AD minus expected-native finite difference | +0.0091823 | [-0.015343, +0.033708] |

The paired stencils do not establish one 4k mechanism on this panel. Prioritize the largest resolved loss or derivative discrepancy in the saved decomposition, with no optimizer change based on unresolved signs.

This fixed-field experiment assesses local photometric preference and directional gradients. The two exported states do not identify the historical cause of the optimizer trajectory. Intervals quantify random-tape uncertainty on a fixed 32-ray panel, and the quadrature proxy is reported separately.

[Per-ray and pooled intervals, both stencils and loss decomposition](summary.json) · [Loss curves](loss-curves.png)

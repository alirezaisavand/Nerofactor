# Gate 24 retrospective · Background normals, surfaces, and opacity

**Recommendation B. Run one targeted native diagnostic before Gate 25.** The broad normal artifacts first appear around 5k in both Bell L1 histories and persist in both. At the 300k endpoint, none of the 53 bright background-normal pixels in Gate 24 hits the saved mesh on the actual 32² validation rays. Gate 24 still has real full-resolution geometry and rendering regressions. The available files cannot identify the specific full-volume depth mechanism behind the displayed normals. A small instrumented forward replay can test those mechanisms before committing to two more 300k histories.

## What the archived native displays show

All 300 JPEGs per run are matched by completed update, camera 58, layout and the same 32² calibration. The filename uses the zero-based loop index. The analysis keeps the decoded normal crop unmasked. Counts use a maximum channel code of at least 96 as a conservative display criterion. The far-background subset excludes a one-cell dilation of any 128² oracle footprint or exact 32² oracle hit, leaving 639 cells. The large effects below survive thresholds of 64 and 128. JPEG and display mapping preclude exact gradient recovery from these colors. [Matched original panels](native-normals.pdf) · [Shared RGB and normal panels](rgb-and-normal.pdf) · [All 600 frame counts](normal-display-counts.csv)

| Completed updates | Gate 22 bright background / far | Gate 24 bright background / far |
| --- | ---: | ---: |
| 1k | 0 / 0 | 0 / 0 |
| 4k | 3 / 0 | 3 / 0 |
| 5k | 107 / 57 | 105 / 54 |
| 6k | 129 / 64 | 130 / 65 |
| 10k | 84 / 34 | 76 / 34 |
| 15k | 78 / 28 | 49 / 19 |
| 30k | 76 / 33 | 56 / 21 |
| 50k | 78 / 34 | 59 / 34 |
| 300k | 55 / 24 | 53 / 26 |

At 5k the far pixels are all in the lower half, on both sides of the bell. The broad skirt contracts after 6k. Upper and side spots remain and move. Every frame from 200k to 300k has far-background signal, with a median of 24 pixels in both histories. Between 200k and 300k, 18 Gate 22 and 17 Gate 24 far pixels recur at both endpoints. In that interval, 20 and 24 pixels respectively occur in at least half the frames. Sixteen of the two histories’ far pixels coincide at 300k. Gate 24 has more persistent sites by this definition. Its total far extent is similar and its whole-background count is frequently lower. The earlier Gate 11 broad-light O1 run uses the same camera 58 calibration. It also shows a skirt near 5–6k, with visibly fewer surviving spots at 300k. The light and mask provenance differ from L1, so this comparison cannot assign the difference to illumination alone. The cleaner archived thesis Bell normal panels are a useful qualitative reference at 200². Producing camera and run are unauthenticated, and resolution, inputs and acquisition differ. [Persistence maps](persistence.pdf) · [Gate 11 broad-light comparison](../../publication_gate11/RESULTS_V1.md) · [Historical Bell provenance](../../../BASELINE_PREPARATION.md)

## What the normals correspond to

The native display computes an unnormalized full-weight depth `d = Σᵢ wᵢ zᵢ`, then normalizes the SDF gradient at `o + d v`. The display gate is whether this point lies inside the unit sphere. It tests neither a zero level crossing nor foreground accumulation. In the renderer, full weights combine inner NeuS and outer NeRF alpha with full transmittance. The saved numeric `fg_acc` instead sums independently composited inner weights. Total mass below one, outer weights, or foreground weights spread across multiple sections can all move (d) away from a surface. The native formula supplies these mechanisms, but the archives do not identify their separate effects on camera 58. [Native validation and render core](../../../../scientific_sources/geometry_g/network/renderer.py) · [JPEG export](../../../../scientific_sources/geometry_g/network/metrics.py)

I intersected the frozen camera-58 half-pixel rays at 32² with the already saved meshes and the oracle, using the existing FP64 triangle test. The nine mesh pass-through checks evaluate 9,216 rays in total with image-plane triangle culling and three unculled witnesses per mesh. This mesh-only calculation reads no checkpoint. There are 264 oracle hits. At 300k both meshes have exactly those 264 hits at the coarse pixel centers, with median absolute depth error .001117 for Gate 22 and .000926 for Gate 24. The decoded native and mesh normals differ by median 10.35° and 7.99° on bright common foreground. Those are display-to-face differences affected by JPEG, native depth, and gradient versus face normal definitions. The native depth itself was retained in the live renderer’s return, then omitted from the JPEG export. A native-minus-mesh depth residual cannot be recovered. [Endpoint panels and support](endpoint-spatial.pdf)

| Checkpoint | Gate 22 displayed background / hits among them | Gate 24 displayed background / hits among them |
| --- | ---: | ---: |
| 15k | 78 / 1 | 49 / 1 |
| 30k | 76 / 4 | 56 / 8 |
| 50k | 78 / 4 | 59 / 3 |
| 300k | 55 / 0 | 53 / 0 |

The 50k Gate 24 mesh has a single closed component and still has three background hits on these rays. At 300k the independent 128² held-camera audit still records 35 excess and 8 missing hits, versus 14 and 22 for Gate 22. On identical held foreground, signed-normal p99 worsens from 16.67° to 17.96°, and displacement above .02 increases from 41 to 65 rays. Fixed-material held specular RMSE increases 2.6%. A closed component can have erroneous shape, and the 32² validation centers do not sample all of these failure locations. [Accepted Gate 24 results](../complete-v1/RESULTS.md)

## Implicit field and foreground opacity

The saved 512³ raw grid gives a second check without network inference. Sample 513 trilinear values along each in-sphere camera chord. At 300k none of the 24 Gate 22 or 26 Gate 24 far bright mesh-miss chords has a negative sample. The smallest sampled SDF across these rays is .137 and .103 respectively. The median per-ray p95 of `abs(norm(grad)−1)` from central grid differences is .029 and .028. Quiet far rays also have positive sampled values and similar gradient-norm deviations. These distances support off-surface evaluation in both histories. They are grid proxies and do not recover the precise point used by the native display.

The early field has genuine problems. Both 15k grids have about 3.85M negative nodes outside the unit sphere within the saved cube and roughly 147k axis-aligned edges where negative values cross the sphere-domain boundary. At 30k Gate 24 has 2,744 exterior negative nodes and 81 such edges, versus 4,406 nodes and 3,180 edges for Gate 22. At 50k and 300k Gate 24 has zero exterior negative grid nodes and zero domain-excluded extracted faces. Gate 22 still has 2,987 exterior negative nodes and 3,164 excluded raw faces at 300k, with no negative inside-to-outside edges. The continued Gate 24 display therefore does not require large exterior false surfaces. [Grid, topology and ray statistics](analysis.json)

The precise camera-58 foreground accumulations are unavailable. The metrics source puts `fg_acc` last in the final row of a fully populated display. The archived images have a nonzero grayscale tile at the **left** of that row and black tiles to its right. I preserved the original crop and treated its brightness as an uncalibrated display proxy rather than assigning a raw foreground-opacity value. At 300k, 51 of the 53 Gate 24 background-normal pixels miss the mesh and have a proxy below .5, while two are above that cutoff. This classification cannot certify real opacity on those exact rays.

A separate archive supplies exact `fg_acc` and total `acc` for two perturbed training-mode draws on the frozen 16 fitting-camera panels. Restrict to oracle-background rays that miss the corresponding mesh. The panels emphasize silhouette bands and do not constitute a random sample of the validation camera.

| Checkpoint | Gate 22 p95 of mean `fg_acc` | Gate 24 p95 | Both draws above .5, Gate 22 / Gate 24 |
| --- | ---: | ---: | ---: |
| 15k | .34715 | .32727 | 20/2,000 · 23/2,003 |
| 30k | .00122 | .00121 | 4/1,995 · 6/1,946 |
| 50k | .00122 | .00121 | 1/1,988 · 0/2,027 |
| 300k | .00122 | .00122 | 0/2,043 · 0/2,045 |

At 300k, 2,007/2,043 Gate 22 and 2,036/2,045 Gate 24 background mesh misses have total `acc > .5` and `fg_acc ≤ .1` in both draws. Together the inner and full accumulations establish the presence of outer contributions on this panel. They cannot tell whether outer terms move the validation depth to a particular off-surface point, or whether one or several modes dominate a ray. The retained traces lack per-sample weights, depths and native SDF queries. The 448 endpoint SDF witnesses are drawn from faces, vertices and raster hits. They test local surface consistency. The closest-hit checks test the extracted mesh. Both can pass while missing the background volume behavior. [Numeric fitting-panel summaries and trajectories](analysis.json) · [Optimization figure](optimization.pdf)

## Optimization and likely mechanisms

At zero-based step 4,999 the RGB coefficient is about 5 and Adam’s learning rate is .0004999, just before the cosine phase. Broad artifacts are already visible in the validation capture at that step in both histories. The weighted RGB probe is .19455/.19538 and the mask probe .01273/.01242 for Gate 22/24. Eikonal is active at weight .1. Curvature stays at .001 and its measured weighted probes are approximately 4.5e−7 at onset. The initial SDF constraints have ended at 1k. Inverse variance is frozen until 15k and the recorded reciprocal stays .04979 before unfreeze. Occlusion starts at 20k and ramps to 50k. The mask coefficient ramps .3 to 1 by 30k, retaining its foreground and background parts. Opacity entropy ramps .001 to .01 from 20k to 50k. The NeuS cosine anneal reaches one at 50k. These alignments establish timing. The histories do not isolate any one schedule as the cause.

Gate 24 adds two paths. The affine head backpropagates to the shared 256 SDF features. Its tangent projection and reflection differential depend on the normalized SDF gradient, which connects through a differentiable input-gradient calculation. The new geometry derivative is zero at exact zero head initialization, while the head itself receives a gradient. By 5k its weight norm is 2.685 and gradient norm 1.48e−4. The corresponding whole-network gradient norms are .870/1.039 at 5k and .468/9.392 at the 50k probes. Those are isolated observations of the combined objective. They cannot attribute a large gradient to one tensor path or explain the measured geometry by themselves. [Exact inherited schedules](../../../protocols/BELL_AUTHENTICATED_GEOMETRY_GATE10_V1.md) · [Tensor derivative](../../../../scientific_variants/geometry_tensor_ide_v1.py)

1. **Best supported for the persistent display:** inherited depth and visualization support. Substantial background signal occurs in both histories, often where no mesh or sampled SDF crossing exists. The original display can show off-surface normals whenever its depth point lies inside the sphere.
2. **Demonstrated early and locally:** evolving geometry and volume inconsistency. The early grids extend well outside support, some real background hits remain at intermediate checkpoints, and both fitting panels give confident foreground opacity on some mesh misses at 15k. Those effects do not explain most endpoint display pixels.
3. **Plausible and testable:** outer-volume weighting, attenuation and an unnormalized or spread depth sum. High total and low inner accumulation make this a priority for direct paired capture. Their exact contributions on camera 58 remain unresolved.
4. **Plausible as explanations for the measured Gate 24 geometry regressions:** appearance compensation, adverse tensor-specific gradients and weak early free-space constraints. The common onset, nearly identical early loss probes, and lack of a uniform Gate 24 opacity or exterior-field disadvantage weaken these as explanations for the broad display phenomenon. The single matched histories do not isolate them.

## Next decision

Prioritize a direct, paired numeric validation capture at 15k and 300k before the mask-free factorial. It is the least expensive way to separate true foreground leakage, exterior contributions and spread or unnormalized depth. A better diagnostic should also accompany future geometry runs so a watertight reconstruction cannot substitute for off-surface checks. [Bounded proposal and exact checkpoint identities](DIAGNOSTIC_PROPOSAL.md)

| Priority | Direction | Evidence and cost |
| --- | --- | --- |
| 1 | Direct numeric capture and future volume diagnostics | Strong evidence that the image and mesh measure different things. Four reads and 440 native rays can separate the major depth mechanisms. |
| 2 | Gate 25 unchanged after review of that capture | The factorial tests the appearance–mask interaction directly. It costs two full histories. Its value depends on retaining the factorial question after the volume diagnosis. |
| 3 | One isolated training intervention if the replay motivates it | Early free-space constraints address genuine early foreground leakage. Detaching shared features or detaching normals only in the correction isolates one additional tensor gradient path. Delayed activation tests early coupling and changes the schedule. Each needs a matched training history. |
| 4 | Physically constrained angular perturbation | More substantial model work. Prioritize it if independent evidence implicates limited directional appearance. The archived display gives little leverage on this mechanism. |

Preserve Gate 25 and the practical Gate 22/23 baseline.

# Mask-free anisotropic geometry · Phase 1

**Proceed to one matched acquisition after authorization.** Use the recovered scene for both conditions. Preserve historical Sphere for transfer. No compatible N-I/N-A histories were found. No images were rendered, learned models run, checkpoints read or teacher weights fitted in this preparation.

## What was recovered

[Headless inventory and hashes](scene.json) · [Archive audit](historical.json) · [Registration by camera](registration.json) · [Execution proposal](../../../protocols/SPHERE_MATCHED_ACQUISITION_V1.md)

The available scene is `sphere.blend1`, a backup with file version 4.5.90. Blender 4.5.16 LTS build `3f6797307da5` opened it with add-ons and automatic script execution disabled. The active BlenderNeRF camera exactly matches frame 1. Assigning only the archived translations and retaining its negative-Z Track To / Y up constraint recreated **all 100** recorded c2w matrices with zero maximum absolute error. No new camera draw is needed. BlenderNeRF 6.0.1's archived operator exports the evaluated camera matrix. The backup stores one requested frame, no animation action and empty trajectory dictionaries. The 100-view JSON remains authoritative.

The identity-transformed Cube has six base faces, Catmull–Clark level 5 in both viewport and render and a spherical Cast of factor 1. No adaptive subdivision or simplification is needed. The evaluated reference has 6,146 vertices, 12,288 smooth triangles, 18,432 two-sided edges, Euler characteristic 2 and outward winding. Median vertex radius is .42813212 in NeRO units. Retain the actual triangles, including their small departure from a continuous sphere. Vertices, indices, vertex normals and corner normals were byte-identical across the material switch. The exported [external reference identity](scene.json) binds `reference.npz` to SHA-256 `8f5c7665b1b86ce749449a5fb446aba1e57042db3e83b0de06709a5fe1f4e1a7`. Score surface distance against triangles, geometric orientation against winding, and report interpolated smooth normals separately.

The recovered HDR had a stale relative path. We rebound its existing image in memory to the supplied, hashed 4096 × 2048 Linear Rec.709 environment. Its equirectangular background strength is .29999992. A second source is active, a white 1,000 W point light with radius .1. Both stay on. Film is opaque. Retain full environment RGB on misses. The 100 historical PNGs are opaque, with 342 distinct corner colors across 400 samples. Do not composite white or treat alpha as silhouette.

### Scale and centering

Use 1080², 50 mm on a 36 mm sensor, zero shift, square pixels and focal 1,500 px. The archived angle gives 1499.99989. Sample (column + .5, row + .5) with principal point (540,540). For recorded Blender rotation R and translation t, use world-to-camera rotation diag(1,−1,−1) Rᵀ, translation −Rwc t/2 and divide evaluated world coordinates by two. The original unrounded camera matrices are unavailable. Retain the recorded entries.

[CPU check](../../../../audits/sphere_registration.py) projected triangle outlines into the existing rasters and unprojected 174,100 valid interior depths onto the mesh. No alignment or fitted radius was used.

| Coordinate hypothesis | Support disagreements with nonsaturated depth | Support IoU | RMS point-to-triangle distance |
|---|---:|---:|---:|
| Half pixel, axial code × 7.5/65535 | 101 | .999997 | .00002485 |
| Integer center, same axial units | 92,885 | .997266 | .00032007 |
| Half pixel, range at same scale | same footprint | — | .012075 |
| Half pixel, axial without halving depth | same footprint | — | .971436 |

All 100 views contributed. The axial conversion is consistent with the recovered mesh down to quantization. The separate mask favors integer sampling slightly by IoU (.992955 versus .992868) but misses 241,525 half-pixel mesh hits and adds 467 labels. The independently produced depth support and 3D residuals provide much stronger centering evidence. Preserve boundary discrepancies. The masks and depth codes stay outside optimization.

All 300 historical RGB/mask/depth files match the second local inventory. RGB metadata identifies 4,096 samples and the correct camera in every frame. RGB and depth name different production files. No receipt ties the October 2025 RGB bytes to this backup, the relocated HDR, exact lighting, color configuration and renderer build. Neither the two distinct learned meshes nor the unequal [historical validation targets](../../publication_gate31/historical-geometry-loss-audit/CROSS_OBJECT_REPORT.md) can authenticate an isotropic twin. **Render both together.** Never mix archived A with a newly generated I.

## What changes between captures

One material, `Material.002`, supplies every triangle. Its only surface link is a MULTI_GGX Principled BSDF. Base color is (.800071, 0, .030880), metallic .9, IOR 1.5 and roughness .5. Change only Anisotropic from 1 to 0. Preserve the .25-turn rotation. The shipped Cycles `kernel/svm/closure.h` lines 208–217 use aspect = √(1 − .9a) and slope scales (roughness²/aspect, roughness² × aspect). Thus I has (.25,.25) and A has (.790569,.079057), both with product .0625. A has a 10:1 scale ratio. The trace, brightness, energy and highlight extent can change. These are GGX parameters, distinct from the proposed Beckmann teacher.

Tangent has no link. A UV layer exists but no explicit UV Tangent node drives this material. The [4.5 Principled socket and attribute requests](https://github.com/blender/blender/blob/v4.5.0/intern/cycles/scene/shader_nodes.cpp#L2654) and [default graph connection](https://github.com/blender/blender/blob/v4.5.0/intern/cycles/scene/shader_graph.cpp#L850-L855) route through Geometry Tangent. The hashed local `kernel/geom/primitive.h` projects the generated-coordinate azimuth (−(y−.5), x−.5, 0) onto the shading tangent plane, with a derivative fallback if generated attributes are unavailable. The quarter turn rotates about the shading normal. Preserve this native construction and its polar degeneracies. This is a source trace, without a sampled shader witness or an assumed global ground-truth director.

## Scalar baseline

[Adapter](../../../../experiments/sphere_nero.py) · [CPU evidence and resolved input templates](baseline.json)

N uses official NeRO `89166a96ea81141dfeec5ba0fc541ccaec92aae4`, the Gate 29 glossy-synthetic template and learned outer NeRF. The adapter changes dataset access, accounting, naming and checkpoint retention. It keeps the original Trainer.run, scalar IDE/FG shader, 512 full-frame rays per step, Charbonnier √(sum of squared display-RGB residuals + .001), Eikonal .1, the original 1k cosine stability loss including its inner mean/threshold denominator and occlusion from step 20,000. STD is logged only. No project mask, curvature, entropy, stability boost, depth or normal loss. Seed 6033, native Adam, 5k warmup to .0005, cosine to 5% on a 300k horizon, 15k inverse-scale freeze, 50k NeuS anneal. Retain 1k, 50k, 150k and the fixed 300k endpoint. Validation every 5k. Early comparisons are screens.

The CPU fixture exercised the official loader methods with a PIL PNG reader, all 103,809,600 fitting ray rows and 623 selected fitting rays. Batched versus per-camera origins, directions, bounds and human poses agreed exactly. Blender direction error was below 4e−16. Origin error reached 2.10e−6 from using transposes on rounded rotations. The 270² validation pass ends in 196 rays. Access guards rejected extra files, masks, depth, held and wrong-split reads. Native optimization and extraction remain unexecuted. After acquisition sealing, bind the actual per-arm manifests, compare initial states and realized ray orders and keep official sentinel and common fully-inside extraction from the same 512³ field at each endpoint. Report every component and failed surface. Apply the [reviewed distance and corroboration rule](../../../research/MASK_FREE_ANISOTROPIC_GEOMETRY.md#step-1--establish-the-phenomenon-before-paying-for-a-new-shader) at 300k.

## Moment architecture feasibility

[Encoder](../../../../scientific_variants/sphere_moments.py) · [Physical and cost fixture](../../../../experiments/sphere_moment_fixture.py) · [Numerical evidence](moments.json)

Four invariant inputs drive a 22,420-parameter unfitted map with two hidden layers of width 64. Its 276 outputs encode 137 real covariants per block plus positive mass and bounded mass ratio. Logits use trace plus tangent deviator with the D8 bounded matrix function. Unit complex phase products and a fixed proper axis interchange implement rotations. A well-conditioned alternate chart avoids polar angle divisions. The same constant band transform is shared across samples. There are no per-point Wigner matrices. Guard masses below 1e−14. Specular vanishes for nonpositive outgoing cosine. No two-sided derivative at zero is claimed.

The gauge fixture caught a phase-power indexing error, fixed before timing. In FP64 the maximum basis-change errors were 3.89e−16 for values and 2.40e−14 for projected gradients. The largest projected finite-difference error was 1.57e−9 across positive rows including repeated eigenvalues, normal incidence, both chart boundaries and cosine .012. Scalar gradients agreed to 4.2e−17 at initialization and a traceless perturbation remained observable. On five physical states, moving Gate 28 reference moments through the rotation agreed with direct world evaluation to 7.30e−12 in value and 2.08e−10 in projected derivative using double polynomial coefficients. The independent order-40 SciPy check against order 32 reached 7.73e−5 and .00316 respectively, worst near grazing. These are reference and implementation checks. **Approximation error remains unmeasured.**

| Shaded samples | N ms | Project G ms | T ms | T/N |
|---:|---:|---:|---:|---:|
| 512 | 42.90 | 63.73 | 45.31 | 1.06 |
| 8,192 | 490.44 | 711.75 | 449.69 | .92 |
| 32,768 | 2452.17 | 3351.83 | 2504.48 | 1.02 |

Four CPU threads, median forward plus backward on synthetic 256-feature inputs, five timed repetitions at the first two sizes and three at the largest. T widened direct 72→144 and indirect 123→195 while preserving the 51 position channels. Splitting effective weights then restoring weight normalization preserved duplicated-input responses within 6e−8. The diffuse route shares the direct predictor. The 512-point cost passes the 4× G feasibility screen. No GPU throughput, full-step memory, teacher accuracy or reconstruction gain follows from these timings.

Only after a material-specific N failure, fit one numerical map and require the reviewed value, derivative, stress, nuisance-projected descent and native cost gates. Compare I-A with T-A before completing isotropic cells or seed replication. Retain the analytic all-band correction as the only efficiency fallback. Keep Smoothcylinder independent and reserve ordinary glossy objects for transfer.

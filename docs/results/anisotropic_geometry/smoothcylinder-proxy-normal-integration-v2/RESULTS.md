# Smoothcylinder proxy normal integration V2

**V2 completed once and failed the frozen scientific screen. Stop this mesh-refinement direction.** The correction made the local face constraints feasible, but the refined mesh introduced five new intersecting face pairs. The cap changes were also far below the existing improvement margins. Keep original T-A as the accepted mesh and do not carry this candidate into Stage II. Preserve the stereo failure and the separate, mixed consensus-guided training result.

## V1 failure reproduced

The reference-free V1 replay reproduced rejection at all seven step sizes. At full scale, 5,247 faces failed at least one test. At the smallest allowed scale, 1/64, **200 faces** still failed. Of these, 99 exceeded the fourfold area-growth ceiling and 199 fell below the .50 old-to-new face-normal dot floor, with overlap. None fell below the area-shrinkage floor at that scale. The worst expansion was 419.21× and the lowest normal dot was −.01756. The median and maximum shortest altitudes of these 200 faces were 2.64e-6 and 4.88e-5 scene units. This directly localizes the persistent rejection to very thin triangles.

The replay preserved the full 3D proposal and every tested face's area ratio and normal dot. V2 saved the same arrays before asserting validity. The raw arrays are retained in the evidence directories identified by the verification manifest.

## Correction and held outcome

The frozen correction pinned 3,682 vertices incident to 2,322 triangles with altitude below .00005 scene units. Conditioning itself moved **zero vertices** and changed **zero faces**. V2 solved the same quadratic with those displacement variables fixed at zero. A CPU fixture verified exact pins and nonzero movement on free vertices. Real fitting used 282,799 target-bearing rays and 105,849 qualified vertices. The reduced solve converged in 203 iterations with relative residual 9.86e-7.

The proposed displacement reached .007072 scene units, but the first feasible step was again at 1/64. At 1/32 only one face still failed the normal-dot check (.4980). At 1/64 the area ratios were [.8383, 1.6309] and the minimum normal dot was .7106. The final vertex displacement had median 2.88e-6 and maximum .0001105 scene units.

| Held 50k geometry metric | Original T-A | V2 refined |
|---|---:|---:|
| Cap median elevation above reference | +.028260 | +.028238 |
| Cap vertical spread, p95–p05 | .047842 | .047801 |
| Cap median depth error | .040863 | .040822 |
| Cap normal error, p95 | 18.759° | 18.710° |
| Sidewall median depth error | .002215 | .002213 |
| Sidewall normal error, p95 | 2.066° | 2.056° |
| Rim median depth error | .002200 | .002215 |
| Rim normal error, p95 | 33.125° | 33.078° |
| Silhouette IoU | 98.7460% | 98.7491% |

Depth and normals use pairwise common support. Depth denominators were 1,101,544 cap, 1,115,196 sidewall and 173,402 rim pixels. Sidewall, rim and silhouette passed the regional non-harm criteria. The cap elevation reduction was .0000213 against a .005 margin, spread improved .0000412 against .005, and cap median depth improved .0000405 against a .004086 margin. This tiny feasible step did not meaningfully change placement or planarity.

Both meshes have one edge-connected component, zero boundary and nonmanifold edges, and unchanged face winding. The original mesh had 15 intersecting face pairs. V2 had 18, including five new pairs, while two original pairs were absent. The frozen intersection veto therefore makes the result harmful despite local face validity. The audit and fitting took 386.68 s, and file-only held scoring took 23.73 s for 23,328,000 rays. There were no GPU calls, neural optimization, reference-guided parameter choices or retries. RGB was outside the mesh-only evaluation.

[Face-validity diagnosis](face-validity.png) · [Held geometry comparison](refinement-comparison.png) · [Verification and raw evidence identities](verification.json)

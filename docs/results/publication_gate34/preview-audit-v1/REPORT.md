# Bear geometry previews support a 150k exploratory screen

**FIX AND PROCEED with the paired 150k screen.** The archived previews show that overall shape and the main tray structures are visible at 150k where the recipe recovers them. They also show late changes in wall, rim and floor detail. The screen tests both variants at a matched budget and preserves the option of continuing both to 300k. It cannot substitute for a final-budget geometry result. [Screening protocol](../../../protocols/BEAR_GEOMETRY_SCREEN_GATE34_V2.md)

## Evidence and scope

The seven Gate 31 JPEGs at **50k, 100k, 125k, 150k, 200k, 250k and 300k completed updates** match the original execution manifest byte for byte. Each filename uses the completed update count minus one. Camera 49 is image 1484. Six complete labelled historical sequences, the archived final sequence and two unlabelled partial sequences supply 58 additional JPEGs. The 176k partial lacks 200k, 250k and 300k, and the 229k partial lacks 250k and 300k. The contact sheets mark these cells. The historical inventory matches the displayed target to image 1436. Differences in camera, acquisition preprocessing, objectives and backgrounds limit comparisons to within-sequence changes. Labels do not authenticate a particular source, loss recipe, start state or mesh. [Input file hashes and exact counts](preview-metrics.json) · [Gate 31 execution manifest](../../publication_gate31/geometry-v2/execution-manifest.json) · [Historical audit](../../publication_gate31/historical-geometry-loss-audit/REPORT.md)

All tiles come from saved JPEGs. The Gate 31 normal tile encodes normalized SDF gradients evaluated at the renderer's unnormalized all-volume weighted depth, with out-of-domain pixels black. The foreground-opacity tile sums the inner weights, quantizes them to 8-bit and stores them within the JPEG. Different opacity, outer-volume contributions or off-surface evaluation can change the normal tile without a corresponding change in extracted geometry. The historical producer is unbound, so historical differences use within-sequence RGB display codes and a nonblack normal-tile support proxy. Historical opacity layouts and physical orientation are unverified. [Pinned metric layout](../../../../scientific_sources/geometry_g/network/metrics.py) · [Pinned volume-normal query](../../../../scientific_sources/geometry_g/network/renderer.py)

## Shape, tray and support

- **Overall shape.** Gate 31's body and tray silhouette are recognizably formed by 150k. Most late changes in the full image are localized, including head/foot contours and background islands. At the 0.5 decoded-opacity cutoff, 150k and 300k foreground support overlap at **98.12% IoU**. The 50k support overlaps 300k at 94.38%. Several historical series include a large supporting surface, so their nonblack normal support cannot serve as an object silhouette.
- **Concavity and walls.** Gate 31's tray shows a broad, nearly uniform interior normal through 300k, with little visible separation of the inner walls and floor compared with the photographed recess. Historical labelled and final sequences show a recessed region separated by a band of wall normals by 150k, often already earlier. This contrast is visible evidence about the previews. Confirming an actual recess requires the scan-frame height and mesh comparison.
- **Rim and fine detail.** The Gate 31 rim edge shifts locally but the interior does not gain clear grooves between 150k and 300k in this view. In the historical later-mask series, ribs are apparent by 100–150k and remain visible. The weak-mask-labelled series shows appreciable rim and floor changes at 200–250k, including fading grooves and a changing front rim. Other historical rows show smaller but continuing changes in wall/rim definition or floor ridges. These features cannot be attributed individually to mask, curvature, opacity or stability. [Matched normal contact sheet](normal-contact.jpg) · [Enlarged tray comparisons](tray-contact.jpg)

For Gate 31, a fixed comparison mask comes from the admitted validation mask with at least 8 of 16 source pixels foreground in each 4×4 block. It contains 10,329 pixels at 192×256. The JPEG exposes display precision only. Missing and excess are measured against this mask as a preview support audit.

| Completed | Pixels with opacity ≥ .5 | Missing | Excess | Mean FG opacity | Mean BG opacity | IoU vs 300k |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50k | 10,054 | 383 | 108 | .9609 | .0033 | .9438 |
| 100k | 10,639 | 29 | 339 | .9953 | .0094 | .9916 |
| 125k | 10,780 | 9 | 460 | .9971 | .0127 | .9862 |
| 150k | 10,851 | 7 | 529 | .9975 | .0144 | .9812 |
| 200k | 10,538 | 46 | 255 | .9931 | .0073 | .9886 |
| 250k | 10,686 | 19 | 376 | .9960 | .0104 | .9945 |
| 300k | 10,653 | 19 | 343 | .9960 | .0095 | 1.0000 |

The 150k opacity support is close to 300k, while excess is 186 pixels larger and the subsequent evolution is nonmonotonic. The support sheet marks shared foreground in gray, missing in blue and excess in orange. [Opacity contact sheet](opacity-contact.jpg) · [Support contact sheet](support-contact.jpg)

## Quantified direction changes

Gate 31 uses the intersection of opacity ≥ .5 and nonblack normal codes in both frames with decoded lengths in [.85, 1.15]. Normalize the retained vector before the angle. The boxes are fixed visual windows, including a small tray-floor window. They are not physical region labels or registered 3D correspondences. Historical tables report 8-bit RGB-code RMSE on their own common nonblack support where producing encodings cannot be verified.

| Gate 31 pair | Whole median / p95 | Tray median / p95 | Floor-window median / p95 | Eligible whole / tray / floor |
| --- | ---: | ---: | ---: | ---: |
| 50k → 150k | 4.42° / 25.96° | 3.99° / 26.08° | 1.10° / 8.88° | 9,220 / 4,259 / 1,605 |
| 125k → 150k | 2.23° / 9.71° | 1.97° / 8.79° | .64° / 5.66° | 9,850 / 4,482 / 1,611 |
| 150k → 200k | 2.70° / 12.38° | 2.38° / 12.43° | .64° / 7.20° | 9,630 / 4,410 / 1,616 |
| 200k → 250k | 2.14° / 10.55° | 1.87° / 11.54° | .63° / 7.47° | 9,593 / 4,393 / 1,611 |
| 250k → 300k | 1.65° / 7.76° | 1.47° / 8.02° | .62° / 4.43° | 9,734 / 4,438 / 1,620 |
| 150k → 300k | 2.40° / 11.17° | 2.26° / 11.53° | .69° / 6.51° | 9,757 / 4,447 / 1,617 |

Whole-view changes are smaller in the 150k–300k comparison than 50k–150k. Local tails remain visible. The historical weak-mask-labelled tray code RMSE was 15.88/255 for 50k→150k and 20.30/255 for 150k→300k. The later-mask-labelled sequence was 19.01/255 and 10.27/255, respectively. The variation across sequences makes 150k suitable for a **screen**, with no basis to promise converged concavity or stable ordering between recipes. The recommendation uses geometry diagnostics and explicit support, with no inference from RGB PSNR or SSIM. No previews were rerendered, no new meshes were extracted, and no checkpoints were deserialized. [Machine-readable metrics for every available pair](preview-metrics.json)

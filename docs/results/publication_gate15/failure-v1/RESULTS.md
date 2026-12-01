# Gate 15 v1 — Verified references and saved single-light recovery

**FIX AND PROCEED.** The reference and local-sensitivity phase passed. L1 saved all 10,000 updates and the five checkpoint roundtrips. The launcher stopped during L1 finalization on a freeze-validator dispatch error, leaving L01 and the independent held-endpoint phase unstarted. The saved L1 field has substantially better typical physical recovery than archived L0, alongside worse extreme Q tails. The neural benefit of splitting an equal observation budget across lights remains open. [Frozen protocol](../../../protocols/BELL_ILLUMINATION_RECOVERY_GATE15_V1.md) · [Failure log](L1-console.txt).

## Execution and provenance

The batch used source `53c7ab67b3899e33ceb1664e7f39f64d2c570e1b`, freeze `affd0aac445c48c84f0bc56b726e9aba133001f950b0b8494e9cb260392b482e`, the corrected A100 runtime and the original common positive-facing Bell oracle-geometry inventory. It used the authorized fresh path and the fixed light definitions. The batch is a controlled comparison on oracle-assisted common support.

The reference phase generated 487,153 rotated-L2 fitting and validation targets and reused 19,516 Gate 14 held targets. All 128 cameras passed component-level convergence and file-only replay. The largest coarse–fine absolute change was .001510 for RGB (limit .003), and the largest pooled relative L2 was .001465 for specular (limit .002). The base 256²/512² grids sufficed throughout. The cached sensitivity phase used 12 points and 29 fitting-view pairs without tracing new diagnostic rays. [Reference and sensitivity receipt](reference-receipt.json).

L1 passed the frozen 24-point, 32-draw native gate on camera 58, with pooled relative error .00950 and adequate empirical precision. The L1 initialization, per-step index and CUDA sampling ledgers matched L0 byte for byte. Initial physical maps and broad-light RGB matched exactly on all 128 cameras. The successful training journal contains 5,120,000 fitting exposures, 10,000 ordered Adam returns, finite diagnostic losses, matching learning rates and zero learned-light updates. The post-failure file-only replay verified the 0/2k/4k/6k/8k/10k material and RGB exports for both arms by recomputing the maps' physical metrics and checking the eight-draw component means. It replayed 6,080,028 orientation records, including 6,856 near the conditioning boundary, while retaining the original reported angles. It used no checkpoint deserialization.

The frozen K1 loop reached cleanup and the final work-ledger check. At generated trainer line 664, `hetero.freeze(args.freeze, args.freeze_sha256)` resolved to Gate 13's inherited validator. That validator correctly rejected the Gate 15 path under its own Gate 13 contract. The Gate 15 adapter was missing a matching finalization binding. Exit code was 1, the original recovery receipt retains `failed` and has no native output inventory, and the launcher confirmed the owned container was absent. The new external artifact inventory records the files as found after the failure. It cannot substitute for the absent native finalization.

| Completed work | Elapsed | Observed work |
| --- | ---: | --- |
| References and cached sensitivity | 98.21 min | 159,630,295,040 shadow, environment and reference BRDF directions each. Sensitivity added 275,578,880 BRDF, 551,157,760 light-weighted and 7,864,320 environment directions. |
| L1 through failed finalization | 25.29 min | 60,960 shader calls, 45,221,191,680 shadow slots, 30 component-gradient sweeps, 10,000 updates, five owned roundtrips. |
| Archived L0 | 25.12 min | 10,000 updates and 5,120,000 fitting exposures. |

Peak host RSS was 4.49 GiB for references and 5.53 GiB for L1. Peak allocated CUDA memory was 20.3 MiB and 334.4 MiB, respectively. The batch occupied 2,210,851,041 bytes. The reference costs include the new directional acquisition. Matching neural exposures does not equate the acquisition cost. [Artifact identities and phase receipts](publication-manifest.json).

## Saved 10k results

These are descriptive, file-only comparisons on the same 19,516 held-camera observations. The two checkpoints were trained on different known illumination environments of equal spherical mean RGB. Their directions, radiance distribution and reference quadrature differ. The comparison therefore tests the acquisition as a whole.

| Held metric | L0, original broad light | L1, rotated L2 |
| --- | ---: | ---: |
| Relative Q median / p95 / p99 | .4639 / .5997 / .6494 | **.1482 / .3593** / .7190 |
| Q ≤ .05 | 67 | 1,002 |
| Major / minor width MAE | .09121 / .00994 | .02906 / .00896 |
| Major / minor width signed bias | −.08813 / +.00003 | −.02276 / −.00162 |
| Median normalized width gap | .2307 | .4413 |
| Orientation-eligible observations | 18,968 | 18,968 |
| Angle median / p95 on common eligible support | 14.94° / 68.10° | 3.68° / 17.37° |
| Linear base color / metallicity MAE | .00479 / .02369 | .00428 / .02329 |
| Broad-light RGB RMSE | .001062 | .000753 |
| Broad-light diffuse / specular RMSE | .001112 / .001283 | .001083 / .001217 |
| Broad-light diffuse–specular residual cosine | −.615 | −.791 |
| Broad-light pooled native RGB standard error, eight draws | .000106 | .000110 |

L1 reduced median Q error by 68.1% and p95 by 40.1%. It improved per-observation Q on 18,769 rows. Every held camera had lower median Q and higher p99 in L1. The major-width bias accounts for a large observed difference in recovery; minor-width and scalar errors changed much less. L1 also reduced anisotropy attenuation. True Oracle's median normalized width gap on this support was .480, versus .231 for L0 and .441 for L1. These comparisons cannot isolate individual parameter effects.

L1's lower broad-light RGB RMSE coexisted with smaller reductions in diffuse and specular RMSE. Stronger anti-alignment between the component residuals is consistent with increased compensation in total RGB. The eight-draw standard errors measure stochastic variation in the shared broad-light renderer and leave systematic errors unresolved. The broad-light comparison is held-view reconstruction for L0 and held-view plus unseen-light transfer for L1. L1's held-view reconstruction under its fitting light is unavailable because the independent held stage never started. The original Gate 14 L0 prediction under rotated L2 remains verified. The separate third light remains reserved. Of the five full rasters, 81,590 of 81,920 pixels have defined RGB support, with 330 undefined foreground pixels retained in accounting. [Saved split, camera and paired metrics](saved-analysis.json) · [Camera 11 comparison](camera-11-broad-comparison.pdf).

At 2k/4k/6k/8k/10k, L1 held Q medians were .307/.239/.184/.156/.148. Its p95 went from .487 to .359 and rose slightly after 8k. L0 briefly fell below the .1 gap cutoff across the held views at 4k. L1 had no such collapse at the saved evaluations after initialization. Training RGB above the Charbonnier floor averaged .000072 for L0 and .000126 for L1 across the last 100 batches. Those objectives saw different radiance and estimator variance, so the lower terminal loss does not rank physical recovery. The fixed 10k endpoint remains primary. [Trajectories](saved-trajectories.pdf).

## Nuisance-aware illumination information

The local probe compares equally weighted continuous linear RGB derivatives, using the frozen seven coordinates and shared visibility and incident directions. L01 normalizes the combined rows for a fixed total exposure, splitting it equally between the two lights. Seven of the 12 probes have two fitting views, so either single light has at most six scalar observations for seven unknowns at those probes. The five three-view probes also show a clear difference in the weakest modes.

| Probe statistic | L0 | L1 | L01 |
| --- | ---: | ---: | ---: |
| Full numerical rank, 12 probes | 4 | 5 | 11 |
| All-probe largest full singular value, median | .004890 | .007356 | .006504 |
| Three-view smallest full singular value, median | 2.73e−5 | 8.90e−6 | 2.45e−4 |
| Three-view smallest nuisance-projected tensor singular value, median | 2.75e−5 | 8.90e−6 | 3.11e−4 |
| All-probe median grid / secant-step operator delta | 5.09e−7 / 2.65e−8 | 1.30e−6 / 3.14e−7 | 1.09e−6 / 2.23e−7 |

L1 strengthens the largest responses while leaving its weakest three-view mode below L0's median. The balanced L01 stack lifts the weakest three-view singular value about ninefold over L0 and 27-fold over L1. It also lifts the projected tensor tail after accounting for base color and metallicity. The full spectra, weak directions, nuisance projections, column couplings, and individual grid and step differences are in the saved evidence. Differences between finite grids and secant steps indicate numerical resolution, with absolute bias still possible.

Eleven probes could be associated geometrically with a scored fitting ray. The Spearman association of the weakest projected tensor sensitivity with nearby Q error was −.191 for L0 and +.755 for L1. The positive L1 association illustrates that a single local conditioning statistic does not rank end-to-end recovery error in this small sample. These are exploratory associations, with approximate probe-to-raster alignment and no claim of significance or causality. The local L01 information gain is evidence of complementary observations under the fixed analysis budget. The unstarted L01 training arm leaves the neural benefit unverified. [Singular spectra](cached-sensitivity.pdf) · [Per-probe evidence](saved-analysis.json).

## Smallest next task

Bind the Gate 15 adapter's final check to the exact Gate 15 path and digest. Review a separate file-only L1 reuse decision against the original failed receipt, complete reference receipt, saved states and matching tapes. If accepted, authorize only the unstarted L01 history and held-endpoint evaluation. The verified references and completed L1 training outputs already provide the needed inputs. Use the result to decide whether to prioritize robust single-light recovery of the remaining Q tails or a budget-matched observability-aware optimizer. Keep Chart/Ambient as a separately matched comparison after resolving the acquisition question.

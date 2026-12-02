# Gate 21 · Held-only completion

**FIX AND PROCEED to separate approval for held rendering.** Gate 21 v1 completed all 10,000 native updates in 2,663 seconds and exited zero. File-only verification then stopped on `KeyError: diffuse_white_diagnostic_coefficient`. The generated trainer put that receipt field inside the known-light branch. Its learned-light branch used the same explicit .01 coefficient in the diagnostic calculation and saved the original objective and gradient witnesses. The earlier Cat Gate 18 traceback refers to a different run.

The [offline admission](../results/publication_gate21/training-admission-v1/admission.json) binds the original commit, freeze, authorization, outputs and native receipt without editing them. It verifies all 19,233 native output identities, the matched initialization and sampling streams, the optimizer schedule, work counters, illuminated rendering compatibility and the numeric illumination state. The exact generated trainer matches its frozen digest and uses .01 in the only diffuse-white calculation. Every saved objective equals the FP32 sum of the photometric and material terms. At all six probes the weighted diagnostic agrees exactly with the logged white term and its counterfactual gradient norm is finite. The coefficient is established by the source and saved evidence. The original receipt still lacks the field. The authorized owned CPU roundtrips ran within the completed native loop; the offline admission reads no checkpoints.

## Preliminary saved endpoint evidence

| Fixed 10k held metric | Gate 20 + white | Gate 21 without white |
| --- | ---: | ---: |
| Relative Q median / p95 / p99 | .10514 / .20498 / .23762 | .10611 / .20521 / .24056 |
| Major / minor width MAE | .02004 / .00866 | .02025 / .00878 |
| Base-color MAE | .02192 | .03290 |
| Metallicity MAE | .02250 | .02101 |
| Native estimated-light RGB RMSE | .001052 | .001028 |
| Light-map relative L2, raw / globally aligned | .30992 / .29129 | .27845 / .25936 |

Removal increased held base-color MAE by about 50% while improving both light-map error measures. Q tails moved slightly in the unfavorable direction. The learned spherical means shifted from [.15072, .15065, .15081] with white to [.14962, .16174, .14980] without white, against truth [.13989, .14648, .16736]. The direction of the color degradation resembles free-light D5, though the Q degradation is much smaller and the light-map error improves on Bell. D4's improvement used explicit mean calibration. The saved metrics leave open whether true-L1 and third-light rendering improved. A slightly better native RGB fit under the learned light does not establish better material recovery. [Original experiment and Donut evidence](BELL_REGULARIZATION_GATE21_V1.md)

## Remaining envelope

After exact approval, run [the held-only launcher](../../experiments/run_bell_regularization_gate21_completion.sh). Its [freeze](BELL_REGULARIZATION_GATE21_HELD_V2.freeze.json) binds a fresh output, the original admitted training provenance, and read-only numeric material and light exports. It can dispatch only independent held rendering, its verifier, and file-only analysis. Preserve all five cameras, 19,516 observations, three light roles, fixed raw exposure, visibility, convergence gates and refinement policy. Reuse the Gate 20 control and true references. The results manifest records each phase under its actual source identity.

The original held limits apply. Use the pinned corrected image on A100 GPU 0, four CPUs, 64 GiB RAM with no swap, 128 PIDs, 25% CUDA allocator, no network and a read-only source, data and training archive. Held uses 7,200 s outer and 7,140 s inner, at most 7,066,091,520 shadow, BRDF and learned-light point-directions each, 14,132,183,040 analytic-light point-directions and 21,198,274,560 component point-directions. Check the same 32,768 directions against the saved light map. The watchdog is 11,400 s with 30 s cleanup grace, including 600 s verification and 2,400 s analysis. Cap held files at 512 MiB and total outputs at 1 GiB. The continuation permits zero optimizer updates, checkpoint deserializations, new primary rays and reference regeneration. Stop on failure with the original and continuation evidence intact. Next, prioritize practical same-acquisition geometry and joint recovery regardless of the ablation outcome.

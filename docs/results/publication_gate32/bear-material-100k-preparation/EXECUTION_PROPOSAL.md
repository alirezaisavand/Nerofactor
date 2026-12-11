# Bear material 100k · exact continuation execution proposal

**PROCEED after exact approval.** Execute one replay-gated extension of the verified Gate 31 V3 Joint Ambient history on the same receiving geometry. Keep the archived 10k endpoint and its results immutable. [Continuation assessment](CONTINUATION.md) · [Executable freeze](../../../protocols/BEAR_MATERIAL_EXTENSION_100K_V1.freeze.json)

| Binding | Value |
| --- | --- |
| Execution source | Clean published commit containing this proposal and executable freeze, identified in the delivery |
| Protocol | `bear-practical-material-extension-100k-v1` |
| Freeze | `docs/protocols/BEAR_MATERIAL_EXTENSION_100K_V1.freeze.json` |
| Freeze SHA-256 | `e62315066f891fcbde03b89ae1e6076db5b7ef4de6cab845a2b8a2f492833194` |
| Output | `/home/isavand/paper/evidence/bear-material-extension-100k-v1-8a130e09573f42edb0880eb1e0cbdcec` |
| Launcher | `experiments/run_bear_material_100k.sh` |
| Runtime image | `sha256:40024bfedce45251e359d6af63f26bf5a497136d2916d8b06046cc09b5f45331` |
| Archived 8k SHA-256 | `1463ac76f4aec145512b867e8dd4ca348d13abbe01c11165d55229647b4ee275` |
| Archived 10k SHA-256 | `3878ae6a20eda84352dbdaaeda13165041a8e794f488f0a51579520682cd53cc` |

After explicit approval, generate the exact JSON with `experiments.bear_material_100k.plan(ROOT/FREEZE, digest)` and `authorization(plan, commit, digest)`. Pass its path as `BEAR_MATERIAL_100K_AUTH` to the launcher from a shell outside the existing persistent tmux server's cgroup. The launcher checks the source, image, immutable inputs, free space, host verifier versions and fresh paths.

1. **8k replay.** Mount only the archived 8k checkpoint, the original receiving geometry and RGB, the original initialization anchors and the two compatibility JSON files. Restore all captured state and run exactly zero-based iterations 8,000 and 8,001. Require the archived absolute photometric indices, exact CUDA request and RNG ledger rows, exact Gaussian seeds, and all scientific scalar-row fields within the prescribed tolerances. Known wall and observer timings are excluded from the comparator. Seal the file-only admission before exposing the archived 10k checkpoint to any worker.
2. **10k to 100k.** Start a fresh isolated worker. Require the replay admission and archived 10k state identity, then restore full optimizer, network and RNG/sampler state to the original 100k schedule. Append the 90,000-update suffix and its exact stochastic and photometric ledgers. Retain the original 2k component-gradient cadence and validate at 20k/40k/60k/80k/100k with checked restoration of RNG and module modes.
3. **Held and verify.** Mount only the 100k checkpoint, its numeric receipt bindings and the original held inputs and receiving geometry. Run the original ten photo views and four additional proxy-light routes at the original raster size. Compare held raster masks, pooled and per-camera appearance, learned light scale, scalar material and anisotropy distributions. Use the archived 10k scores and captures. Real material truth and independently measured relighting are unavailable. Preserve any failed phase and stop without fallback or retry.

The batch has eight CPU checkpoint reads, including two hash-bound historical reads, five new owned training roundtrips and one new owned 100k restoration for held evaluation. Replay consumes 1,024 fitting observations and two shader calls. The suffix consumes 46,080,000 fitting observations, 90,840 shader calls, 71,424,491,520 shadow-ray slots, 225 component reverse sweeps and 163,840 light-map directions. The cumulative fitting stream remains 51.2M exposures. Use the existing A100 GPU 0, four CPUs, 128 GiB RAM with no swap, 25% CUDA allocator, 256 PIDs, 4 GiB shared memory, 16 GiB native phase output caps, 21,360-second total watchdog and 30-second kill grace. The prospective work and resource ceilings are unchanged.

The source closure, authorization, replay-gate schema, historical versus owned read windows, native generated boundaries, Adam/RNG restoration fixtures, absolute tape/index observers and launcher mount order passed focused CPU checks. The native gate remains necessary to establish trajectory equivalence in the pinned image. No historical checkpoint was loaded and no scientific shader ran for the material preparation. If full-state replay fails, preserve the evidence and review a separately authorized fresh 100k recipe from the original initialization.

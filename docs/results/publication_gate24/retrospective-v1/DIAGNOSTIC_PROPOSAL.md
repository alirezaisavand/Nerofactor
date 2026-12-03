# Proposed diagnostic · Native validation weights and background normals

Use one read-only paired native replay. Its sole objective is to identify which depths and weights explain the apparent off-surface normals. It requires separate explicit authorization. The Gate 25 freeze and implementation remain intact.

## Four immutable checkpoint inputs

Use the archived `train/checkpoints` directories and root paths in [the retrospective numerical record](analysis.json). The native JPEG filenames at 15k and 300k use loop indices 14,999 and 299,999. Admit only the following checkpoint hashes under the corresponding original trainer receipt and model binding.

| History | Completed updates | File | SHA-256 |
| --- | ---: | --- | --- |
| Gate 22 original G | 15,000 | `model-step15000.pth` | `46497610e50bbbf1b40fb3ecc5f29482bb5ef0751eec8d2f5706774dc611d13b` |
| Gate 22 original G | 300,000 | `model.pth` | `4da406dff11e1d3552c3a39c99032d6e3c88e2c79b732126fec4b016ba1c5086` |
| Gate 24 tensor G | 15,000 | `model-step15000.pth` | `324bcdcb7afe9bf24dc913d8dc03c9a1d91b103db58945f3ed01100136ff8132` |
| Gate 24 tensor G | 300,000 | `model.pth` | `d4c408a1507e30af7112ebf00bb71b2744607cfcc5099c972872287912f0c320` |

Use the same admitted camera 58 calibration scaled by .25, the checkpoint-specific mesh identity, the saved [FP64 ray witnesses](ray-witnesses.npz), and the stored `proposed_native_diagnostic_pixels` in the numerical record. It binds exact row-major indices in the 32² validation image. Use the same indices between methods at each checkpoint. Groups are far bright mesh misses, quiet background mesh misses in the sphere, exact silhouette-disagreement rays and common interior foreground. There are 124 rays per method at 15k and 96 at 300k. The frame at 5k is available as a JPEG, while a 5k checkpoint is absent from the retained lineage. This proposal addresses a later early state and the endpoint. It cannot isolate the onset update.

Use original G commit `79252178e65914ad1acbc14790b1514f276bfea0` and the exact Gate 24 correction. Use image `sha256:40024bfedce45251e359d6af63f26bf5a497136d2916d8b06046cc09b5f45331`. A future runnable adapter must preserve the original forward calculations and add only capture of existing intermediates. Bind that adapter, exact camera and inputs, work limits, authorization and a fresh output path before execution.

## Capture and interpretation

Replay native validation with perturbation set to zero and the original NeuS annealing at the specified loop index. Keep original division-free validation depth, gradient-normal display and storage of actual `fg_acc`. Write FP32 quantities before the visualization and JPEG conversion.

- Capture the calibrated ray, sample distances, midpoint, interval, inner/outer assignment, inner SDF and inverse variance, alpha, transmittance, full weights and independently accumulated inner and outer weights. Also capture total and foreground accumulation, and the original `fg_rgb`, `bg_rgb` and `ray_rgb`.
- Capture native depth, evaluation point, raw SDF, gradient norm and display condition at that point. Store native normal RGB before JPEG to identify the visible normal and opacity tiles directly. Compare native depth, normal and position to the corresponding geometrical first hit where defined.
- Reconstruct numerator contributions and normalize only in the analysis. Compare the saved depth with full normalized depth and inner-only normalized depth. Report undefined divisions explicitly when the corresponding accumulated mass is below .1, and retain individual alpha and weight sequences for peaks or spread. Compare each depth statistic, peak location, and opacity to the exact stored mesh/oracle support. The optical effect of outer alpha can include attenuation of later inner samples.
- For display-only far rays, quantify the fraction with `fg_acc` below .1, positive raw SDF and retained outer contribution. For rays with high foreground accumulation and a mesh miss, examine SDF crossings and the separation of peak depth and native depth. Well-matched interior rays supply a sanity check. Use the same cohort indices before observing model outputs.

A shared off-surface depth explanation would reduce the case for modifying the tensor head in response to these displays. A repeatable difference in actual foreground alpha, SDF crossings or weighting between methods would justify a more focused investigation. This replay cannot establish the gradient path that caused a difference.

## Prospective ceiling

At most four authorized CPU loads in four isolated native invocations, at most 440 selected primary rays and 70,400 final renderer sample slots. An absolute cap of 1M SDF point-forwards, 170,000 SDF-gradient points and 90,000 shaded point slots covers native importance sampling, curvature, the ≤2,048 training-style occlusion origins on each late render if reached, and the native validation visibility SDF calls. Require caps to be checked in the proposed instrumentation before approval. There are no new BVH visibility integrations or grids. The geometry reference is the already sampled 32² first-hit data from the retained meshes. Replay metadata stores native array sizes and compares them with the originally selected pixel inventory.

Use one existing A100 with four CPUs, 64 GiB host RAM, 25% CUDA allocation, at most 1,200 elapsed seconds and 256 MiB total outputs under a separate bounded launch. Preserve observed partial evidence on failure. The workload includes no optimization, extra model variants, material recovery, dense SDF extraction or Gate 25 execution.

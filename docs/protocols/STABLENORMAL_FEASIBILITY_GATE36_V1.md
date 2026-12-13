# Gate 36 · StableNormal geometry-prior feasibility

**Ready for one separately authorized inference and evaluation batch.** Use full StableNormal on frozen fitting-camera images to test whether monocular normals supply useful information about reflective interiors and whether those normals stay consistent across views and changes in lighting. Gate 35 remains completed single-seed evidence. Retain A and D as potential geometry controls. Neither is selected as the final geometry recipe. Defer the factorial cell, 300k continuations, stronger continuous stability and curvature redesign. [Gate 35 results](../results/publication_gate35/complete-v1/RESULTS.md)

## Official source, weights and runtime

| Component | Exact identity | Role |
| --- | --- | --- |
| StableNormal | `594b934630ab3bc71f35c77d14ec7feb98480cd0` | Official v0-series inference code |
| `Stable-X/yoso-normal-v0-3` | `2202fcb69960d94b437e06c19c556a12ceeb57c0` | One-pass initializer with the full model's default `t_start=401` |
| `Stable-X/stable-normal-v0-1` | `4362d11c636ef42ed117dd76984c7f2d83e6abd9` | Full refinement model |
| DINOv2 ViT-L/14 | Code `7764ea0f912e53c92e82eb78a2a1631e92725fc8`, weight SHA-256 `d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428` | Full-model guidance at 672² |

The StableNormal code license and both model-card licenses are Apache 2.0. The two repositories are public and ungated. The freeze gives the Git blob identities of their configs, text tokenizer and ControlNet code, and the size and SHA-256 of every FP16 safetensors file. The selected HF snapshots total 7,370,043,948 bytes including configs. DINOv2's 1,217,586,395-byte weight was separately downloaded and hashed. All are staged under `/home/isavand/paper/evidence/stablenormal-gate36-assets-v1`. Prediction will use only local files. The adapter preserves the official full pipeline, its heuristic DDIM scheduler and its two local ControlNet implementations. It binds the upstream DINO hub request to the pinned local source, with a CPU tensor-only load and strict state matching for that one public weight. [Official repository and license](https://github.com/Stable-X/StableNormal/tree/594b934630ab3bc71f35c77d14ec7feb98480cd0) · [Project and two-stage design](https://stable-x.github.io/StableNormal/) · [YOSO files](https://huggingface.co/Stable-X/yoso-normal-v0-3/tree/2202fcb69960d94b437e06c19c556a12ceeb57c0) · [Refinement files](https://huggingface.co/Stable-X/stable-normal-v0-1/tree/4362d11c636ef42ed117dd76984c7f2d83e6abd9) · [DINOv2 source and license](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8)

The separate Python 3.11.5 environment overlays reviewed Diffusers 0.28.0, Transformers 4.36.1, Hugging Face Hub 0.23.5, Accelerate 0.30.1, Safetensors 0.4.5 and Einops 0.7.0 packages on the existing modern host libraries. Torch reports 2.8.0+cu128 and Torchvision 0.23.0+cu126. Open3D 0.19.0 is used only by the CPU evaluator. The staged environment passed CPU imports of the official pipeline, DINO and both weight-repository classes. The G/A container and accepted sources are untouched. GPU load, CUDA operator compatibility, measured memory and replay still require the authorized execution. [CPU readiness](../results/publication_gate36/preparation-v1/cpu-readiness.json)

Use raw full-image sRGB, with embedded alpha ignored if present and no segmentation, image compositing, crops, intrinsics conditioning or reference input to the model. The official Hub convenience wrapper first resizes the longest side with a multiple-of-64 Lanczos step and exports uint8. The numeric adapter calls the pipeline directly at processing edge 768 with the official bilinear processor. The processor normalizes RGB to [−1,1], resizes and pads to the VAE scale, and the pipeline unpads, resizes to the original raster and normalizes vectors before exposing `prediction` as floating-point NHWC channels. The real processor test yields 768×576 for native 1024×768 Bear and 768×768 for native 128² Bell, with no padding in either case. Upsampling Bell supplies context at the model's preferred scale and leaves the acquisition detail limited to 128². Save float32 unit normals in model coordinates and an explicit validity mask. Zero/nonfinite vectors have invalid support. [Pinned preprocessing wrapper](https://github.com/Stable-X/StableNormal/blob/594b934630ab3bc71f35c77d14ec7feb98480cd0/hubconf.py) · [Pinned numeric pipeline](https://github.com/Stable-X/StableNormal/blob/594b934630ab3bc71f35c77d14ec7feb98480cd0/stablenormal/pipeline_stablenormal.py)

Turbo can use the same YOSO weight and local ControlNet with its official `t_start=0` and one step, omitting the refinement model and DINO. Its roughly 3.1 GiB weight footprint and single denoiser call make it the lower-cost candidate if full infeasibility is established. At 768, budget provisionally 12–24 GiB live GPU memory for full and 6–12 GiB for Turbo. These are engineering estimates from the component sizes and activation resolution. The 32 GiB allocator envelope and observed peak bytes govern the full batch. Turbo is outside this freeze. [Official full and Turbo entry points](https://github.com/Stable-X/StableNormal/blob/594b934630ab3bc71f35c77d14ec7feb98480cd0/hubconf.py)

## Frozen fitting panels

**Bear.** Use the admitted Gate 31 sRGB images, SAM 2.1 masks, numeric calibration and released aligned scan. The original 86 fitting views were sampled using image and camera coverage alone. The scan, Gate 34 A and Gate 35 D have their exact mesh identities bound. A/D are compared in the same rays as the scan. Regions use the existing conservative Gate 32–35 scan-frame floor, wall, rim, body and remaining masks. [Bear fitting-only image panel](../results/publication_gate36/preparation-v1/bear-rgb-panel.jpg)

| Camera and file | Prospective coverage |
| --- | --- |
| 4 · 1439.jpg | Lower oblique tray with strong specular reflection |
| 12 · 1447.jpg | Rear-side view and tray partly hidden by the body |
| 21 · 1456.jpg | Clear frontal rim, interior and body |
| 36 · 1471.jpg | Oblique floor ridges and side wall |
| 40 · 1475.jpg | High frontal interior with visible ridge pattern |
| 44 · 1479.jpg | Steep wall and difficult bright tray reflection |
| 60 · 1495.jpg | Oblique front view with floor and wall support |
| 68 · 1503.jpg | Opposite oblique rim and body overlap |
| 81 · 1516.jpg | Elevated interior, rim and body |
| 94 · 1529.jpg | Elevated rear body and tray self-occlusion |

**Bell.** Fit IDs **0, 13, 28, 42, 54, 66, 82, 94, 109, 123** cover both sides of the available orbit, upper and lower elevations and a range of foreground footprints. Their archived closest hits total 40,428 foreground pixels per illumination. Use the fully admitted Gate 22 L1 images and original Bell v3 L0 images, with a byte-for-byte numeric pose and intrinsic match by camera ID and identical saved geometry, material field, resolution and mask support. L0 uses the original broad environment and L1 the directional environment. Their contrast tests illumination sensitivity within an anisotropic scene. The Gate 15 partial fitting pool and later held-relighting products add no needed views. The archive review found no admitted fitting image pair at fixed geometry, camera and lighting that isolates anisotropy, orientation, roughness or reflectivity. [Bell pairing and mask admission](../results/publication_gate22/complete-v2/RESULTS.md) · [Bell fitting-only RGB pairs](../results/publication_gate36/preparation-v1/bell-rgb-panel.jpg)

If an anisotropy-specific contrast is needed, propose ten new images, one isotropized rendering for each already frozen L1 fitting view. Use the admitted oracle geometry, rays, reference integrator, L1 illumination, albedo and metallicity. Replace the two widths with their geometric mean, set the now-irrelevant orientation to a fixed representative, and retain exposure, convergence and visibility. Reuse the existing L1 anisotropic member. Width equalization alters directional reflectance, with no assumption of matched brightness. This would need its own rendering authorization.

## Coordinates and geometric tests

The pinned source emits decoder channels directly with unit normalization. The StableNormal author describes a left-handed frame with X pointing left and Y up. This fixes Z toward the viewer, converting model vectors to the calibrated right/down/away frame with three sign changes. The comment also compares its convention to DSINE, whose documentation describes its arrays as right-handed. The frozen conversion follows StableNormal's explicit axes and handedness. That documentation discrepancy is a prior uncertainty to report if results show systematic inversion. Sign choices must remain fixed throughout this screen. [StableNormal author convention](https://github.com/Stable-X/StableNormal/issues/18) · [DSINE's coordinate note](https://github.com/baegwangbin/DSINE#about-the-coordinate-system)

For row vectors, apply `n_world = (-n_model) @ R` with the accepted proper world-to-camera rotation `R`. Translation applies only when projecting points. A forward optical ray sees an outward normal with negative optical Z. Preserve reference scan winding and negate the raw inward winding of the accepted A/D meshes as in Gate 34/35. Analytic axes, signed opposite normals and a rotated plane fixture test this conversion. The saved Bell rays verify the pixel arithmetic on all ten cameras. Pixel centers are edge-origin `(col+.5,row+.5)`; direct in-pipeline output resizing returns to that exact original calibrated raster. No intrinsics are used in inference and no rescaled camera is used for scoring.

Per-camera report raster size, object mask, scan hits, mask/scan disagreement, reference-facing eligibility, invalid predictions and per-method and all-method valid counts. Use angles between signed unit vectors in world space and report medians, p90, p95, >45° and >90° counts with explicit denominators. Report Bear regions on own and all-method common support, and keep the same-pixel A/D error interpretation even where closest-hit surface locations differ. On Bell report each light's absolute error and pairwise prediction angle at identical pixels, using the existing material labels solely to define weak/strong normalized width-gap, metal and grazing evaluation cohorts.

For cross-view agreement, take up to 512 fixed row-major-strided eligible reference pixels in the first camera of each consecutive fitting pair in the listed order. Reproject the 3D reference points to the second camera, check its front-facing visibility with a new CPU closest-hit ray and an absolute/relative distance tolerance of 2e-5 in scene units, then require all four bilinear target support corners. Use the same geometric visibility witness for Bell's two lights. Report denominators at each step. Cross-view comparison uses predicted vectors transformed independently into world coordinates. Agreement can coexist with a shared bias. Reference-assisted correspondences are for diagnosis. The predictions and any future training confidence must remain free of these truth signals. Display per-camera RGB, predicted and reference normals, A/D on Bear and signed-angle error panels with a fixed 0–90° display scale. The numerical tables retain angles through 180°.

Evidence for a useful normal prior would include lower tray-floor and wall errors than both A/D on common support, useful coverage including difficult views, and consistency across views and illumination. Report where these criteria diverge. Monocular orientation does not resolve absolute tray depth by itself. Any shorter geometry-training study requires a subsequent matched design and authorization.

## Bounded execution proposal

| Item | Bound |
| --- | --- |
| Protocol | `stablenormal-feasibility-gate36-v1` |
| Source | Commit containing this exact freeze |
| Freeze | `docs/protocols/STABLENORMAL_FEASIBILITY_GATE36_V1.freeze.json` |
| Freeze SHA-256 | `4b99167606bb04b28cef76a3ef748992b454b87ad6f63293c0bcc4dd37b49959` |
| Fresh output | `/home/isavand/paper/evidence/stablenormal-feasibility-gate36-v1-9696d932836e4afe8003502f4aa5f783` |
| Inference | GPU 0 A100 80 GB, batch/ensemble 1, FP16, 10 refinement steps, 31 calls including one same-seed Bell-0 L0 exact replay |
| Randomness | Per-case CUDA seed `6033 + camera_id` shared across Bell L0/L1, deterministic Torch policy, TF32 and xFormers disabled |
| Geometry | 23,592,960 Bear CPU closest-hit slots, saved Bell primary hits, up to 9,216 additional reference visibility rays |
| Host | Four-thread policy, reserve 32 GiB host RAM, 1 GiB output cap checked during prediction and after evaluation |
| Time | 3,600 s prediction and 3,600 s CPU evaluation, each with 30 s kill grace |

One separately approved launch binds the exact clean source commit, freeze digest, model and data identities, complete work envelope and fresh output. Create the exact JSON with the helper below after approval, then run the tracked launcher in a persistent tmux pane. It records exit status and stops on error. The only new tensor deserialization is the pinned public DINOv2 load under the approved inference. Zero geometry or material training, historical checkpoint reads, independent reference rendering and retries.

```bash
export GATE36_COMMIT='<approved full commit>'
export GATE36_FREEZE_SHA256='4b99167606bb04b28cef76a3ef748992b454b87ad6f63293c0bcc4dd37b49959'
export GATE36_AUTH='/home/isavand/paper/evidence/stablenormal-feasibility-gate36-v1-9696d932836e4afe8003502f4aa5f783-authorization.json'
/home/isavand/paper/evidence/stablenormal-gate36-assets-v1/venv/bin/python3 -B - <<'PY'
import os
from benchmarks.bell_nero_gate29 import write
from experiments.stablenormal_gate36 import authorization, plan
sha = os.environ['GATE36_FREEZE_SHA256']
write(os.environ['GATE36_AUTH'], authorization(plan(sha), os.environ['GATE36_COMMIT'], sha))
PY
bash experiments/run_stablenormal_gate36.sh
```

Six focused CPU tests pass for orientation/handedness, signed angles and invalid vectors, calibrated projection and resize mapping, validity-aware interpolation, exact-point visibility handling, and saved-data Bell fitting-ray agreement. GPU prediction, geometry metrics and runtime measurements remain pending.

# Gate 31 revision readiness

**FIX AND PROCEED with segmentation only.** The prior SAM-derived Bear RGBA alpha admission is withdrawn. Preserve both mask inventories as historical outputs. The existing Gate 31 G→A freeze is unexecuted and superseded for launch. No held image, reference mesh or reconstruction outcome determined the new prompts or group ordering.

The previous audit establishes differences between the historical masks, not segmentation accuracy. The most obvious omission in the explicit masks is the reflective tray. Its complement would suppress observed tray geometry. Alpha adds most of the tray, but residual differences cluster around contact points, thin and highly reflective boundaries, frame truncation and potential background leakage. A larger connected region and agreement with a released scan cannot determine which disputed pixels are correct. Treat these as failure candidates and let independent fitting-image annotation resolve them. [Historical discrepancy overlays](../preparation-v1/mask-overlays.jpg) · [Independent panel](ANNOTATION.md)

## Pretrained model choice

| Candidate | Scientific fit | Deployment |
| --- | --- | --- |
| SAM 2.1 Hiera Large | Same pretrained family supports still images, box/click/mask prompts and propagation with distinct memory states. Natural first test for this sparse-prompt task. Tracking adjacent viewpoints is a hypothesis to verify. | Installed separate runtime, public checkpoint and upstream code available. Inference launches only with approval. |
| SAM 3 | Useful if visual prompts miss the tray or tracking plus additional keyframes remains inadequate. Text concepts could incorrectly split the bear from the tray or follow semantically related background. | Official code exists. Its newer Python/CUDA/Torch stack and released-weight access must be staged separately. No verified local model. |
| Original SAM | Historical comparison and possible isolated image fallback. No native temporal memory comparable with the selected SAM 2.1 control. | Existing Bear results can be scored without installing or running a model. |

Use SAM 2.1 first. Stop when one binary strategy passes the fixed review. Use an additional SAM 3 comparison only if the first method and limited targeted corrections fail in a scientifically important way. Raw logits are model scores, not calibrated probabilities. [Official SAM 2](https://github.com/facebookresearch/sam2) · [Official SAM 3](https://github.com/facebookresearch/sam3)

## Runtime and numerical readiness

The separate installed interpreter is Python 3.10.18 with Torch 2.6.0+cu124, Torchvision .21.0+cu124, Pillow 11.0.0 and NumPy 2.1.2. SAM 2.1 source is pinned to `2b90b9f5ceec907a1c18123530e92e794ad901a4`. Hiera Large weights match `2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318`. The host reports NVIDIA A100 80GB PCIe and driver 550.163.01. No model weights, CUDA model or native extension were loaded in preparation. CPU scoring uses the existing research host NumPy/SciPy and stays separate. Neither segmentation nor realistic mask precision has been demonstrated yet.

## Normal correction

Gate 22’s four accepted SDF orientation witnesses report zero signed failures using negative candidate face normals. Bear’s provisional raw-SDF witness uses the same sign. The earlier Bear scan check independently found raw archive face normals front-facing on .983–.9999 of closest hits on eight fixed fitting cameras. Keep raw scan winding and its original reference-front eligibility, and negate the candidate raw Open3D normals for metrics, severe counts, saved rasters and displays. Do not flip either using individual held rays or observed errors. A controlled Open3D CPU regression with deliberately reversed winding verifies the 0° and 180° cases. No coordinates or optimization changed. [Gate 22 evidence](../../publication_gate22/complete-v2/summary.json) · [Bear scan witness](../preparation-v1/alignment-witness.json)

Use archived Bell 22/23, NeRO 29/30, Cat and Donut evidence as previously defined. Keep Bear model training and scientific rendering unexecuted pending a new segmentation-bound freeze. [Evaluation and authorization](../../../protocols/MULTIVIEW_SEGMENTATION_GATE31_V1.md)

## File-only baseline

The archived Bell masks give mean IoU .981, precision .998 and recall .983 on six fitting views. Cat’s historical masks give IoU .684, precision .999 and recall .684 on six fitting views, consistent with systematic undercoverage. Sphere’s six masks give IoU .994, precision 1.000 to three decimals and recall .994 against corroborated depth support. The Sphere RGB/depth registration check based on independent red chromaticity scores .955–.982 IoU across these files. Donut’s four admissible fit views are too far apart for the frozen propagation groups, so they are singleton stress cases and cannot support a propagation claim. Bear has no independent labels yet. The new data boundary binds 2,917 measured fitting-image SfM tracks for scoring only. [Per-view historical metrics](historical-synthetic-scores.json)

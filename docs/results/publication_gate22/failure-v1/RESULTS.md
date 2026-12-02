# Gate 22 acquisition failure

**FIX AND PROCEED with acquisition and mask diagnosis.** The authorized batch stopped at the image-mask sufficiency gate. Geometry reconstruction and practical joint recovery remain blocked. The source, frozen protocol, original receipt and all generated files are preserved.

The single execution used commit aa5af8de86c2dadd8a5bd87b396d957aca1551d9 and freeze 0be4e1288e3a7bb4b36e07be4b8a91327ecc6d4a8fe634c5ecb5f40318cccba1. Authorization SHA-256 is 732f6b1e1d85f2031e77b536474c0cf2311a1a73ef747f4b42d8f0d154e68a07. Docker identity matched the frozen corrected image. The launcher returned exit 1, recorded container absence, and a subsequent Docker query found no owned container. The native receipt remains incomplete and contains no successful cleanup flag. The external inventory was captured after failure. It establishes present file identities rather than successful native finalization.

## Saved numerical evidence

Cameras 0–9 saved 754 newly integrated foreground observations, their coarse/fine patches, complete linear images and sRGB PNGs. All 30 full-foreground component gates passed, with no refinement. File-only replay reproduced saved linear values, PNGs, archived RGB reuse and image masks exactly. Recomputed convergence maxima and decisions matched. Relative-L2 reduction differences were limited to machine roundoff and are recorded in verification.json. The scientific .003/.002 bounds remain in force.

The work counters total 272,302,080 shadow directions and the same number of BRDF point-directions, exactly 831 observations at 256² plus 512². This comprises the 754 saved observations plus 77 from camera 10. The serial control flow reached camera 10's mask assertion after its integration and assembly/convergence checks. It then failed the exact equality between any-nonzero-channel uint8 sRGB support and oracle closest-hit support.

Camera 10's patch and assembled arrays were still in memory when the assertion failed. They were never serialized. The evidence therefore identifies camera 10 and the failed mask condition, but cannot identify the pixel IDs, linear values or mismatch count. The saved evidence cannot distinguish exact-zero radiance from a positive value quantized to black. The earlier preparation audit established mask sufficiency only for the archived observations. Its extension to newly generated foreground was an unverified assumption that this mandatory gate tested.

There were zero geometry or material updates, zero checkpoint loads, and no train/evaluate directories. No geometry-quality results, intermediate geometry comparisons or authenticated handoff exist for this acquisition. Consequently, this batch cannot support a comparison with broad-light O0/O1 geometry or a suitability decision for material recovery. Those accepted histories retain their existing provenance and quality results.

## Smallest next task

Prepare a separately versioned acquisition-only continuation that reuses the ten passing camera arrays byte-for-byte. Save every new coarse/fine patch and assembled linear image before checking segmentation, and persist the derived image mask and its ambiguity diagnostics on failure. Preserve the original image encoding, RGB targets, integration bounds and split. No further G budget is justified until the mask issue is resolved.

First test whether an image-derived mask formed from the delivered linear RGB distinguishes the problematic foreground before uint8 quantization. That computation can be performed only when the missing camera capture exists. If linear support is sufficient, prospectively freeze a linear-image mask adapter with explicit radiometric and precision semantics. If exact-black foreground remains ambiguous, preserve an uncertainty region and use only justified image-derived foreground/background supervision, or the existing limited SAM2 readiness protocol. Any such change requires a new reviewed mask definition. Oracle labels may measure mask error in an isolated generation/evaluation process; they must never repair fitting masks or select the mask parameters.

A subsequent approved batch can complete the remaining acquisition and then use the existing 300k G lifecycle after the revised mask gate passes. This execution consumed its one-launch approval. No retry or geometry/material optimization was performed after the failure. Keep the original Final-Ambient-Joint recipe and .01 diffuse-white for the later geometry-qualified fitting stage.

## Artifact access

The immutable failed batch is at /home/isavand/paper/evidence/bell-practical-gate22-v1-3e673cbcf1874b8f8e5c57d337dbc682. The acquisition-console.txt file contains the traceback. acquisition/receipt.json contains original work and per-camera convergence. The patches, linear rasters and PNGs are in acquisition/patches, acquisition/linear and acquisition/images. The adjacent artifact-manifest.json binds every present file. verification.json records the partial replay and coverage.

# Smoothcylinder intrinsic-normal V1 execution

The frozen GPU batch stopped during the tenth update of the active intrinsic-normal window. It completed 1,009 optimizer updates, including nine regularized updates. No 5k-or-later validation, geometry extraction, held evaluation or post-20k observations were produced. The experiment provides no evidence yet on cap improvement, persistence, or sidewall, rim, silhouette and RGB non-harm. The historical T-A control is preserved.

## Verified prefix and activity

The guided arm's initial full network and shared geometry fingerprints matched historical T-A. The owned 1k checkpoint roundtrip passed, with an exact match to the archived 1k numeric network fingerprint. Main-ray, CPU RNG, and CUDA RNG ledgers matched the historical arm for all 1,010 recorded batches, including the failed forward. File-only prefix verification authenticated the checkpoint bytes without loading it.

The nine completed regularized updates processed 576 scheduled ray slots, with 92 additional SDF and gradient points. The first probe at zero-based step 1000 selected four anchors and qualified eight tangent pairs. Two qualified pairs exceeded the .10 normal-chord scale. The unweighted loss was .319630 at the .001 peak coefficient. These are partial-activity observations.

## Mandatory stop

At zero-based step 1009 the detached near-surface filters yielded an empty anchor tensor. The pinned PyTorch 1.8.1 runtime raised `RuntimeError: cannot perform reduction function argmin on a tensor with no elements because the operation does not have an identity` in the tangent-basis builder. The existing zero-support return occurs after that call. The narrow correction is to return the same zero loss and zero-work ledger before constructing tangent pairs for an empty selection, with a pinned-runtime regression for the empty-anchor batch.

The training and host launchers both exited 1. The native completion flag was unset, the inner teardown recorded no cleanup errors, and host cleanup verified the container was absent. The worker receipt recorded 171.54 s, 517,120 primary training rays and 82,739,200 final renderer sample slots including the failed forward. No retry or protocol change was made. V1 is consumed, and any corrected execution requires a fresh freeze and approval.

[Native failure receipt](T-A-train-training.json) · [Partial prefix verification](partial-prefix-verification.json) · [Regularization probe](T-A-train-intrinsic.jsonl) · [Execution manifest](execution-manifest.json) · [Historical T-A geometry and figures](../smoothcylinder-native-transfer-complete/RESULTS.md)

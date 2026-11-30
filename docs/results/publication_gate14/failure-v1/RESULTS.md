# Gate 14 v1 stopped before capture

The launcher exited 1 at the first capture validation on Oracle camera 11.
The first 256² grid charged 282,263,552 shadow directions, the same number of
environment point-directions and 564,527,104 BRDF point-directions. This matches
4,307 observations and two material roles on one geometry. No camera passed
convergence, no raw arrays were serialized, and file-only scoring did not start.
The launcher recorded the container absent. The native success-path cleanup
flag remained false. [Receipt](native-receipt.json) · [Console](console.txt) ·
[Original artifact hashes](artifact-manifest.json).

The integrator returns `(role, pixel, component, channel)`. The v1 adapter
forwarded that result unchanged to a validator that expects
`(pixel, role, component, channel)`. For the 4,307-point capture, the result
necessarily failed the layout check. Our v1 CPU fixtures supplied point-first
arrays directly, so they missed this interface mismatch. No saved numeric
capture is available to verify further properties of the failed result.

**FIX AND PROCEED** to review of the versioned capture adapter. Its preparation
uses saved inputs and synthetic arrays. Both scientific conclusions and
unseen-light figures await a complete verified batch. The v1 execution approval
was used and the fresh v2 batch requires its own approval.
[V2 protocol](../../../protocols/BELL_UNSEEN_RELIGHT_GATE14_V2.md).

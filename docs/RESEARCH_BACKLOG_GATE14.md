# Research backlog from the verified Gate 13 endpoints

- Accurate original-light RGB on Oracle coexisted with substantial material
  error. Held linear RGB RMSE was .00106 and median relative Q error was .464.
  Diffuse and specular residuals partially canceled.
- O1 attenuated anisotropy. Held mean signed major width bias was −.1054 and
  minor width bias was +.0313. No held O1 predictions passed the frozen
  orientation eligibility threshold at 10k.
- Continued photometric optimization produced nonmonotonic material recovery.
  O1's held Q median was .477 at 8k and .529 at 10k, and eligible orientations
  went from 18,942 to zero. The fixed 10k endpoint governs the comparison.
- O1 improved RGB and worsened Q locally on 3,954 common held observations
  relative to recovered Oracle. Learned O1's aggregate RGB RMSE exceeded the
  Gate 12 O1 true-material discrepancy on that support. The local comparisons
  are compatible with compensation, with the native/independent estimator
  difference limiting attribution.
- Weak cues, material priors and representation may interact with the objective
  and optimizer. The completed matched pair measures the aggregate effect of
  geometry under its recipe. It cannot isolate the contribution of these factors.
  [Verified Gate 13 report](results/publication_gate13/complete-v3/RESULTS.md).

Gate 14 tests whether the observed errors carry to the preselected unseen
illumination. Subsequent studies retain the strongest D2 recipe for unknown-light
recovery, matched Chart/Ambient comparisons, observability-aware optimization
and anisotropy-aware geometry. Reliable segmentation remains a supporting
requirement. [Gate 14 protocol](protocols/BELL_UNSEEN_RELIGHT_GATE14_V1.md).

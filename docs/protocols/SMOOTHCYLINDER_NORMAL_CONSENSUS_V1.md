# Smoothcylinder leave-one-view-out normal consensus

This CPU feasibility test reuses the 89 sealed fitting predictions and the authenticated T-A shared-policy 50k mesh. Preserve the failed single-view StableNormal admission and original T-A geometry. No new inference, optimization, checkpoint access, or rendered references enter the test.

## Construction

Sample a fixed every-eighth-pixel lattice with offset four in both axes in every fitting view. Intersect its rays with the proxy mesh. Use the first-hit positions only. Project them into each of the other 88 fitting views, and retain a correspondence only if the donor's first-hit range agrees with the projected proxy point within .001 scene units. Obtain donor world normals via the accepted Gate 36–37 conversion and bilinear interpolation of four valid vectors. Reject normals with camera-facing dot product below .20. The receiving raw prediction has no role in target construction, screening, or confidence.

Initialize a spherical mean and run four redescending angular updates with a 30° support cutoff. Admit estimates with at least six inliers, inliers comprising at least 60% of valid donors, chordal RMS viewing spread ≥10°, and a camera-facing receiving target. Confidence multiplies inlier fraction, count and viewpoint-spread factors capped at 16 inliers and 25°, and angular agreement scaled from cos 30° to one. Confidence bins are descriptive, with no post-score threshold choice. The construction API receives only calibration, prediction evidence and triangle geometry. The stored targets contain no proxy normals and no depth, semantic region, camera-elevation, or historical checkpoint inputs.

## Offline evaluation and admission

Seal all numeric targets before opening fitting depth. Apply the original axial-depth conversion and reference-normal validity guard. Report raw and consensus on their own support and the same common valid subset, per-region and in fixed camera elevation and confidence bins. Use the accepted signed angular metric and report the reference denominator, projection support, available consensus and matched support. Include camera-normal comparison panels. Assess cap spatial coverage in the existing .0–.10, .10–.20 and .20–.283 scene-unit annuli offline. No reference quantity or offline bin enters construction.

The 8-pixel lattice makes 16 reference sites the analogue of the earlier 1,024-pixel view minimum. In each of the cap and sidewall, require at least 12 eligible views and 80% passing views. A passing view needs at least 80% consensus coverage and signed median/p90 at most 20°/40° for the cap and 25°/45° for the sidewall. The earlier raw screen used 90% usable coverage. This feasibility screen reserves 20% for proxy and donor dropout, with extra coverage safeguards. Require ≥70% coverage in each cap annulus and ≥65% passing cap views in each elevation bin with six or more eligible cameras. Elevation bins end at 30°, 45°, 60°, 75° and 90°. Additionally, the median paired cap p90 improvement across views must be ≥5°, with sidewall and rim median paired p90 worsening at most 3°. Each paired comparison needs at least 12 views with 16 matches. These thresholds and all input identities are frozen before target construction and scoring.

Only a passing result warrants preparing the bounded orientation-only T-A follow-up. A failure recommends intrinsic geometry regularization as the next direction. Approximate correspondence can contribute error even where all visible donors agree, so this screen cannot isolate prior bias from proxy effects or establish the performance of a different learned prior.

## Resource envelope

Use Python from the accepted farima CPU scoring environment, Open3D 0.19.0 and NumPy 2.2.6, CUDA hidden and four CPU threads. At most 1,622,025 receiver casts, 40 million donor casts, 512 MiB of target arrays, a 16 GiB address-space cap, and 1,800 s construction plus 900 s offline scoring. Work stops on a mandatory failure. Outputs live at `/home/isavand/paper/evidence/smoothcylinder-normal-consensus-v1-db7b56e04e214f0e88ac0918b37917a2`.

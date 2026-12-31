# B-K major-width saturation

This review uses the verified V3 B-K training ledger and camera-5 numeric validation exports. The scene, direct Beckmann model, known HDR and oracle geometry are matched in B-K. Sensor-model mismatch and learned light are therefore unnecessary to produce the observed upper-width saturation.

| Completed updates | Median logged batch mean major width | Median photometric loss | Median preclip gradient norm | Updates over the .7 clip threshold | Median learning rate |
|---|---:|---:|---:|---:|---:|
| 1,001–2,000 | .52016 | .06127 | .11084 | 9/1,000 | .00049997 |
| 2,001–3,000 | .34972 | .05686 | .23471 | 40/1,000 | .00049977 |
| 3,001–4,000 | .93762 | .04781 | .50918 | 286/1,000 | .00049937 |
| 4,001–5,000 | .99133 | .04524 | .25053 | 71/1,000 | .00049877 |

On the 32 fixed validation rays, median major width moved from .322067 at 2k to .999997 at 4k. The count at or above .995 rose from 0 to 32. The rate follows the warmup and smooth cosine schedule and was effectively flat during the transition. The higher gradient magnitudes and more frequent clipping warrant checking optimizer step sizes and signed physical gradients. The stored norms cannot identify the direction of the width updates, and Adam moments before 4k were not replayed.

## Supported mechanisms and open hypotheses

The Ambient network predicts a six-entry symmetric field. It is projected into the tangent plane and added to the D9 pre-bound anchor. For each eigenvalue (z) in that local matrix the physical covariance eigenvalue is (lambda=M+S z/sqrt{1+z^2}), with roughness (w=sqrt{lambda}), (M=(1+.04^2)/2) and (S=(1-.04^2)/2). The fixed-eigenbasis derivative is (d w/d z=S/[2w(1+z^2)^{3/2}]). Inverting this scalar relation from the archived validation widths gives a median derivative of .173 at 2k and (2.97\times10^{-8}) at 4k, roughly six million times smaller. The calculation uses the exported widths and describes local eigenvalue compression. It is informative about persistence at the boundary. It does not establish what pushed the field there or how the full parameter Jacobian behaved.

At the 2k/4k training probes, photometric gradient norms were .1307/.4065, versus .00230/.00143 for the combined material prior. The recorded energy hinge and diffuse-white gradients were zero. Recorded direct tensor-head gradients from the material and specular priors were also zero on these probes. The scalar perturbation acts through the shared features and scalar heads. The legacy specular prior uses a detached NDF and conditional normalization. These measurements point to the photometric path as the first place to investigate. Two probes do not establish that the energy hinge stayed inactive throughout the interval.

The native objective averages per-batch Charbonnier losses on finite stochastic radiance estimates, with material-dependent specular directions and discrete visibility. An objective formed from independently integrated radiance can therefore have a different physical roughness derivative. Joint scalar adaptation and sparse fitting support may also favor a broad lobe. The verified local sensitivity at the authored state establishes measurable responses to material changes and leaves the loss landscape near the learned widths open.

## One focused follow-up

After separate approval, perform a paired width-direction diagnostic on the saved 2k and 4k **numeric validation exports**. Keep per-point color, metallicity, director and minor width fixed. Vary the major width in physical coordinates toward and away from the upper bound. Use central secants at 2k and inward secants at the 4k boundary. On the same 32 rays compare the signed Charbonnier loss differences from independent converged radiance and from paired native proposal tapes. Also record nearby native AD in the physical coordinate and the analytic bound derivative. Report the sign agreement and its uncertainty per ray and pooled.

A native-only outward preference would motivate investigating finite-sample objective bias and direction/visibility derivatives. Agreement on an outward preference would motivate a subsequent matched test of scalar coupling or support. An inward physical loss slope alongside an attenuated chart derivative would motivate testing bounded-coordinate conditioning. This is a single fixed-field diagnostic with no optimizer updates or checkpoint deserialization under the present task.

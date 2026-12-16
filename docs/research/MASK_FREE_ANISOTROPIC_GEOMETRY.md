# Can an anisotropic appearance model recover shape without masks?

**Research proposal for review · 14 December 2026**

Evidence through [Gate 38][repo]. This draft proposes experiments. It does not authorize acquisition, surrogate fitting, training or evaluation.

## 1. Recommendation

**Test a compact, differentiable approximation to Gate 27 C on the strength of the controlled Sphere observation.** Replace the expensive directional integral with a frozen prediction of physically defined spherical harmonic moments and reflectance masses. Give the scene a spatial tensor, but no new view-conditioned residual network. Keep NeRO’s SDF, volume rendering, lighting decomposition and original geometry losses. Require that the directional tensor beat a nested scalar version of the same shader.

The immediate scientific question is whether a wrong reflectance model gives the SDF a **repeatable incentive to move the surface**. Better highlight fits, a plausible tangent map and even more accurate color Jacobians can coexist with worse geometry. The study should be able to end early with a useful negative result.

**Current execution priority.** Frozen V2 has the strongest learned transfer and now has a pinned-runtime CPU-validated NeRO binding. The combined protocol gates one matched I-A/T-A 50k screen on own-mass material/light profiling, actual native compositing and cost. Further moment fitting is closed. The 150k localized defect motivates retaining continuation states if early results support a later endpoint. [Frozen native pilot](../protocols/SPHERE_V2_NATIVE_PILOT_V1.md)

**Basis for method development.** Develop one physical harmonic-moment approximation now. Seed 6033 met the exploratory localized-deformation motivation with a lower-hemisphere dent on about 1.25% of the anisotropic reconstruction. Its original global screen remains inconclusive. Seed 6034 stopped during isotropic training before the anisotropic arm began. Defer another matched baseline until the approximation demonstrates useful accuracy and gradients. [Frozen fit proposal](../protocols/SPHERE_DUAL_MOMENT_FIT_V1.md) · [Seed-6034 partial evidence](../results/anisotropic_geometry/replication-6034-interrupted/RESULTS.md)

**First approximation result.** The bounded fit completed. Independent teacher convergence and CPU runtime passed, while held normal and tensor Jacobian P95 were .779 and .909 and 184 of 512 known-light normal-descents were wrong or flat. High-band errors also affect the scalar limit. Retain 144 features, prioritize one scalar-anchored residual proposal, and keep native I-A/T-A training deferred. [Frozen result](../results/anisotropic_geometry/dual-moment-fit-v1/RESULTS.md)

## 2. What the evidence actually establishes

| Evidence | Observation | Consequence for the design |
|---|---|---|
| Thesis §§3.3, 4.9, 4.11 and [historical source audit][history] | Tables 4.2–4.3 report Chamfer reductions on Sphere (.0152 to .0090) and the cylinder-labelled object (.0241 to .0113), deterioration on Bear (.0046 to .0085) and a small regression on Donut (.0113 to .0116). Historical Sphere and Smoothcylinder RGB preview tiles differ across methods by 47.27 and 43.31 code values RMSE. | Valuable failure reports. The shader, losses, schedules and potentially targets differ. Use the researcher’s corrected **Smoothcylinder** identity. Retain Cylinder records only as provenance. |
| [Gate 24][g24] and [Gate 25][g25] | Under masks the degree-two correction worsened common fixed-material rendering. Without masks, held IoU rose 94.953% to 95.339%, excess hits fell 1,038 to 963 and paired RGB RMSE fell .001997 to .001805. On the four-way geometry intersection, severe normal errors rose 40 to 46 and severe displacement errors 10 to 15. | Modest, mixed support for an appearance effect. The two mask-free arms retained the project’s other regularizers. Bell’s black background gives a strong RGB cue. A localized gain cannot establish mask-free generality. |
| [Volumetric replay][volume] | All 91 selected bright background mesh misses had low foreground opacity and outer-volume dominance at the native normal query. Some early mesh misses also carried genuine foreground opacity. | Score extracted surfaces and misses. Treat volume normals and opacity as separate diagnostics. The selected camera-58 panel does not estimate prevalence. |
| [Gate 26][g26] | On L1 the native radial proxy and degree-two correction each gave 72 wrong descent directions out of 130. The equal orthogonal antipodal light pairs cancel degree two for the linear decoder. Changing the scalar reflectance alone greatly improved radiance in the higher-band proxy. Full-light quadrature gave 0/130 wrong on both lights. | Represent more than degree two. Control the scalar energy model. The cancellation is specific to this light and linear decoder. Known illumination and materials overstate what joint recovery can identify. |
| [Gate 27][g27] | Integrated tensor moments C beat radial A and degree-two B on held RGB and total/specular descent for three lights and two seeds. For L1, C versus A gave 52 vs 110 and 85 vs 118 wrong total descents per 288. On L2 the learned full integral D had better median Jacobian alignment but 80/89 wrong specular directions vs 43/50 for C. | Strongest positive evidence for the feature, conditional on known transported materials and exact diffuse. The radial A here has two bandwidths. It is distinct from official NeRO. D’s nuisance-projected smallest singular value fell below A’s in most selected comparisons. |
| [Gate 28][g28] and [28.1][g281] | At 768 directions, nominal normal-Jacobian p95 .0436, stress p95 1.797 against a .35 limit, 10.8× CPU appearance time. Smoothing the gauge repaired the tested seam. The next rule worsened stress p95 to 5.277 while masses remained accurate. | Retain the integral as an offline teacher. Do not repeat compact online quadrature, select by mass error, or exclude grazing samples. |
| [Gate 29][g29] and [Gate 30][g30] | Official unmasked NeRO already reached 94.744% held Bell IoU. Its paired median normal error was .837° vs 1.196° for masked Gate 22, with 1,083 vs 14 excess hits. Unseen-light RMSE on 19,701 shared valid hits was .03592 for official Stage II at 100k vs .00397 for Gate 23. | Global support and local shape can move oppositely. The relighting advantage compares complete pipelines with different geometry, BRDF, budgets and fitting pools. It cannot establish a Stage I mechanism. |
| [Gates 32][g32]–[33][g33] | Foreground and background gradient cosines were negative on all 48 Bear probes. A rare mean-hinge denominator switch led to the first observed loss divergence at update index 724. | Preserve the original initialization loss in both arms and log activations. A large gradient spike is insufficient to infer a final geometry effect. |
| [Gates 34][g34]–[35][g35] | Changing normalization, increasing stability or removing curvature changed body/support metrics at 150k. None restored the tray. Realized late permutations could diverge under the same sampling algorithm. | Preserve the strong-stability observation as a hypothesis. Match actual ray streams. Stop using early shape or a better body score as a substitute for recess accuracy. |
| [Gate 36][g36], [37][g37] and [38][g38] | The normal prior supplied useful wall orientations, but joint orientation/opacity guidance at 50k left wall medians at 83.55° vs 83.57° and lowered IoU from 95.56% to 94.56%. Only 1/6/0 screened sparse floor/wall/rim anchors survived. | Orientation, depth and visibility are separate unknowns. Keep G0, the bounded stereo opportunity and reliability-aware orientation-only work separate. Bear is an ambiguity stress case with unknown material. |

### What would support the hypothesis?

At the correct surface, an isotropic model may fit the wrong highlight width, position or azimuth. A change in normal moves the reflected environment sample. If the residual correlates with that motion across several views and remains after allowing plausible changes in light and material, moving the SDF can reduce photometric loss. This predicts a larger error for scalar appearance specifically on anisotropic data and a larger gain from an oriented model there.

There are three important rivals. The illumination and inner-light networks might absorb the mismatch at the true surface. Incorrect cameras, background, clipping, sampling or an early SDF instability might explain the failure for either material. Finally the anisotropic head may give a wrong surface more ways to explain its observations. Test for all three. A reflective isotropic control rules out generic gloss as a complete explanation only under matched acquisition.

## 3. Source and data contracts

The pinned [official NeRO shader][nero-f] normalizes $n,v$, computes $r=2(n^\top v)n-v$, uses one 72-channel radial IDE and a bilinear two-channel FG table, and mixes direct and positional indirect light with a learned occlusion weight. The inputs to the occlusion-weight predictor are detached. Its output is still learned. The [renderer][nero-r] computes NeuS alpha from SDF values and gradients, applies sRGB and clipping per inner sample, and composites weights. Native color loss is $\sqrt{\|\hat C-C\|_2^2+.001}$. Changing to a linear surface-only loss would change the geometry experiment.

The [original project G][proj-g] at `79252178` concatenates two radial encodings at the same reflection and uses $\sqrt{\rho_x\rho_y+10^{-6}}$ for scalar FG. The two inputs can encode bandwidth differences but have no explicit tangent orientation. [Gate 24][g24-src] perturbs only degree two with a projected tensor. The original [A][proj-a] at `e1e85977` learns anisotropic material directions and widths on a surface. Its historical valid-sample normalization differs from the [corrected radiance estimator][corrected]. The proposed teacher uses the corrected additive Kurt exponent-zero convention. This law is not universally energy conserving. [Ambient][ambient] supplies safe tangent tensors. None of these Stage II assets should supervise Stage I.

**A critical Sphere compatibility issue.** The pinned [NeRF loader][loader] expects train and test images, composites alpha over white, scales translations by 1/2 and exposes alpha as a mask. Its depth accessor even creates placeholder random depths. The NeRF render branch sets outer alpha to zero and adds white residual transmittance. The [ball configuration][ball] selects mask loss. Dropping that loss alone leaves the wrong background model for the available full-frame capture. On Sphere frame 0001 the three sampled corner RGBs are (20,33,45), (50,52,53) and (117,119,124), all opaque. The restored [historical local renderer][restored] and pinned G already enable the learned outer field and omit white completion. That rules out assigning the old failure to the stock branch without its producing receipt.

Use the official [glossy-synthetic path][cat-cfg] with a geometry-independent camera adapter and learned outer NeRF for full-frame environment imagery. For Blender c2w $(R_b,t_b)$, use $R_{wc}=\mathrm{diag}(1,-1,-1)R_b^\top$ and $t_{wc}=-R_{wc}t_b/2$ under the archived scaling. Verify rays and support against the actual acquisition before freezing. The two paths use different pixel centers and bounds. Matching integer-center rays with a half-pixel grid requires shifting the principal point by +.5, only if the integer convention is authenticated. Do not infer the correct convention from a reconstruction win. Label this comparator **official NeRO Stage I arithmetic with a shared full-frame acquisition adapter**. Never route masks, depths, scan, alpha, truth materials, normal estimates or object-cropped samples into the optimizer.

**Available references.** [Sphere admission][sphere] identifies 100 delivered 1080² images, all-opaque alpha, 100 separate masks, and 100 depth PNGs. None of the 250 nominal test RGBs is present. Retain the proposed split of 89 fitting, ID 5 validation and 10,20,…,100 held. Depth is consistent with an axial scale of 7.5 after normalization, but the fit used inferred sphere support and cannot independently authenticate geometry. The RGB and depth headers name different Blender files. Smoothcylinder has 100 train images and depths and no delivered test image folder. Keep its reconstruction outcomes sealed for transfer. The 1920×1080 Icosphere is no matched counterpart.

I found no authenticated dense isotropic/anisotropic twin in the inspected acquisition roots and records. The supplied scene asset is Donut. [E.11E/F][pilot] has matched Bell isotropic probes, including 84 camera-58 samples, useful for checking sensitivity. Bell L0/L1 changes lighting. Historical and [Gate 18][g18] Cat differ in acquisition, with only 16 fitting views in the anisotropic material study and a pretrained mesh serving as its synthetic oracle. The original GlossySynthetic Cat and Horse each offer 128-view assets. Verify their geometry references, materials and alignment independently. A benchmark label alone gives limited evidence for physical isotropy.

## 4. Literature and candidate comparison

| Approach | Relevant mathematics and source behavior | Scientific and computational assessment |
|---|---|---|
| [Ref-NeRF][ref], [MultiNeRF code][ref-code], [NeRO][nero] | For reciprocal concentration $\rho$, radial IDE uses $e^{-\ell(\ell+1)\rho/2}Y_{\ell m}(r)$ as an approximate vMF average. NeRO predicts filtered illumination and multiplies by scalar preintegrated reflectance. [nvdiffrec][nvd] instead filters a learnable environment cubemap into roughness mip levels. | One directional encoding per specular route. Smooth in $r$ at normal incidence, invariant to lobe rotation about $r$. The derivative contains both reflection motion and bandwidth. An energy lookup alone cannot move a highlight azimuthally. |
| [Xu et al. ASGs][asg], [AniSDF §3.3][anisdf] | An ASG is $\xi[z\cdot r]_+\exp[-\lambda(x\cdot r)^2-\mu(y\cdot r)^2]$. [AniSDF’s shader][ani-tex] predicts parameters for an 8×16 bank, remaps reflected coordinates, combines the encoded bank and view cosine, and blends with a second color branch. Its [basis code][ani-asg] uses precomputed axes and positive sharpness. | Strong external SDF baseline. Directional responses can express lighting as well as material. With fixed axes no material eigenframe is necessary. The axial gate introduces a derivative kink. The fused geometry and [additional objectives][ani-cfg] make its full recipe a different intervention. ASG–SG product and convolution formulas are approximations for general bandwidths. |
| [ShinyNeRF §§3–4][shiny], [model][shiny-model] and [encoding][shiny-code] | A frozen mapper converts ASG sharpnesses into a central vMF and symmetric lateral pairs. Schematically $\sum_j w_j e^{-\ell(\ell+1)/(2\kappa_j)}Y_{\ell m}(r_j)$. The released code averages paired left/right encodings before the decoder. | Serious comparison. $O(KB)$ for $K$ components and $B$ channels, one decoder. Differentiate weights, concentrations and moving centers. Symmetry removes sign flips, but an unstable major axis near a tie, frame poles, asymmetric clipping and energy at grazing require separate treatment. A vMF mixture is prior art. ShinyNeRF’s predicted normals and density differ from the SDF-gradient setting. |
| [Major-axis environment sampling][major] and [released shader][major-code] | Estimates the footprint’s extrema, shifts samples near the horizon and selects cubemap LOD using the minor width and major-axis spacing. | Attractive where each fetch is a cheap texture operation. Multiple large per-sample light MLP calls would be expensive. Selecting extrema at equal widths, clamping and discrete LOD decisions can give unreliable shape derivatives. A bent normal alone changes the center without describing the spread. |
| Anisotropic energy table | A view-dependent lookup of the two Schlick masses needs $c$, two widths and relative azimuth modulo symmetries. Use invariant coordinates below to avoid sorting or dividing by vanishing azimuth. | Useful submodule and necessary control. A coarse interpolated table can fit values while producing poor derivative fields. It cannot represent a rotated response to directional illumination on its own. |
| Explicit joint lighting integration | In a real orthonormal harmonic basis, a band-limited environment gives a dot product between lighting coefficients and unnormalized kernel moments. [Reflection as convolution][conv] and [SH BRDF tables][shbrdf] already establish this principle. [Neural basis functions][basis] learn spherical operators. A positive SG light bank with approximate ASG products is another option. | A shared light improves interpretability but limits complex indirect transport. Sparse-band projection can yield negative channels and miss sharp lights. Cost scales with bands or light lobes. Gate 27 D shows the risks of fitted light and nuisance compensation even with accurate integration. |
| **Selected** | Predict the two physical moment blocks in a local, symmetry-constrained basis. Rotate compact coefficients once and call the existing light networks. Train the approximation offline on values and derivatives. | Preserves the best internal feature evidence, avoids online directional quadrature and has a precise scalar ablation. Biggest risks are derivative accuracy at grazing, per-point rotations and the flexibility of the downstream lighting MLP. |
| **Fallback** | Propagate slope covariance into an analytic perturbation of radial IDE in all existing bands. Keep NeRO’s FG. | Exact return to the scalar feature at zero perturbation. Low additional cost and weaker physical scope. It misses strong clipping, energy anisotropy and high-order lobe structure. |

Two alternative mechanisms deserve explicit controls. [Neural Directional Encoding][nde] uses roughness-dependent far-field mip features and near-field cone tracing. [SpecNeRF][spec] represents spatially varying reflections with Gaussian directional encoding. Either helps if a near-field environment is the problem. [Factored-NeuS][fact] addresses highlight-related geometry by combining surface and volume supervision, and [MicroSDF][micro] explores multiscale normals and consistency. These works limit novelty claims for better highlight handling or normal modeling alone. Adopting any of their geometry losses would weaken the intended first test.

## 5. Primary design — physical moments with controlled normal derivatives

### 5.1 Representation and matched scalar control

Let $v$ point toward the camera, $n=\nabla f/\|\nabla f\|$, $P=I-nn^\top$, and $U$ be any right-handed orthonormal tangent basis. Keep the original RGB base-color and scalar metallicity heads. Predict a symmetric matrix $S$ from the 256 SDF features with a zero-initialized six-output affine map. Limit dependence on the moving normal by separating a scalar $a=\mathrm{tr}(S)/3$ and the two observable tangent anisotropy components

$$
D=U^\top S U-\tfrac12\mathrm{tr}(U^\top S U)I_2,\qquad
X=(b+a)I_2+\eta D.
$$

For $l=.04^2$, $u=1$, use the existing bounded matrix function

$$
Q=\tfrac{u+l}{2}I_2+\tfrac{u-l}{2} X(I_2+X^2)^{-1/2},\qquad Q_w=UQU^\top .
$$

Choose $b$ by the inverse scalar map for initial width .5. $Q$ has squared-width eigenvalues. The separation of trace from tangent projection is a **proposed geometry-head change** relative to Gate 28. It prevents a nominally scalar bandwidth from encoding the orientation of $n$ through the trace of a projected arbitrary matrix. Use the same code and tensor storage in both arms. $\eta=0$ gives **I**, scalar material under the same physical shader. $\eta=1$ gives **T**, a free anisotropic material. The extra active degrees of freedom in T are part of the treatment. A learned director is unnecessary and undefined at a repeated eigenvalue. A globally continuous eigenframe on a sphere should never be required.

Both start with exactly the same function, including scalar gradients in the shared trace direction. An anisotropy derivative can be nonzero at that point. Verify this on an oblique directional cue. Use identical common initialization bytes and independent RNG accounting. Compare both with **N**, the official scalar baseline. I versus N includes the physical kernel, head, gain and decoder-input changes. T versus I tests the incremental freedom to learn anisotropy. The physical scalar model I can have a non-circular reflected footprint at oblique views even with isotropic material.

### 5.2 The integral to approximate

For $c=n^\top v>0$, draw a conceptual half-vector slope $s$ with

$$
p_Q(s)=\frac{\exp(-s^\top Q^{-1}s)}{\pi\sqrt{\det Q}},\quad
h=\frac{n+Us}{\sqrt{1+s^\top s}},\quad
\omega=2(v^\top h)h-v .
$$

The covariance is $Q/2$. For the [project’s physical specialization][physical], $D_{\rm B}(h)=p_Q(s)/(n^\top h)^4$ and the specular factor before Fresnel is $D_{\rm B}/(4v^\top h)$. The reflection Jacobian is $4(v^\top h)$ and the slope-to-solid-angle Jacobian is $(n^\top h)^3$. Consequently the unoccluded kernel in slope measure uses

$$
w_0=\frac{[n^\top\omega]_+}{n^\top h},\qquad
w_5=w_0(1-v^\top h)^5,\qquad
n^\top\omega=\frac{c+2(U^\top v)^\top s-c\|s\|^2}{1+\|s\|^2}.
$$

Positive incident support implies $v^\top h>0$. The expectation includes zero contributions outside support. For $j\in\{0,5\}$ and $\ell\in\{1,2,4,8,16\}$, define

$$
I_j=\mathbb E[w_j],\quad H_{j\ell m}=\mathbb E[w_jY_{\ell m}(\omega)],\quad
M_{j\ell m}=H_{j\ell m}/I_j,\quad
E=F_0 I_0+(1-F_0)I_5 .
$$

Use the [Gate 28][g28-src] tiny-mass convention, with zero blocks below $10^{-14}$ and recorded counts. $F_0=.04(1-\mathrm{metal})+\mathrm{metal}\,\mathrm{baseColor}$ acts per channel. Constant unit illumination gives $E$. This decomposition is exact for constant visibility-free light under this BRDF. For spatial or angular variation the true expression is $F_0\mathbb E[w_0 L]+(1-F_0)\mathbb E[w_5 L]$.

Keep the two [Gate 27 C][g27-src] 72-slot moment blocks as inputs to a common filtered-light predictor. Each block has 67 independent real coefficients and five zero imaginary slots. The specular estimate is

$$
\hat C_s=E\odot\big[(1-o)L_{\rm out}(M_0,M_5)+o L_{\rm in}(x,M_0,M_5)\big].
$$

Retain NeRO’s diffuse pathway and shared direct-light network by duplicating the diffuse IDE block for I and T. Use the same occlusion predictor, reflection direction, detach policy and existing inner light positional inputs. Initialize the duplicated first-layer inputs by splitting the corresponding effective weights in half and re-encoding the resulting row norms and directions for weight normalization. Leave unrelated positional columns unchanged. This preserves the diffuse response on duplicate inputs. It does not establish identical specular outputs with N. For a scalar-FG or pure angular ablation, retrain the corresponding model if making a causal claim.

A nonlinear decoder of moments need not reproduce the expectation of a decoder. A common predicted RGB light also omits the different Fresnel-weighted angular averages per color channel. The model has reflection-centered scalar occlusion, and its angular input can leak material information to the illumination predictor. Interpret $Q$ as a physically parameterized geometry-stage latent. Keep the independent surface recovery stage.

### 5.3 Remove the directional loop using rotational symmetry

The expensive object is a family of angular kernels, independent of the particular scene. Its intrinsic inputs are two widths, a polar view angle and a relative azimuth. Parameterize that family without choosing an eigenaxis. In the $U$ frame write

$$
z=(U^\top v)_1+i(U^\top v)_2,\quad q=\mathrm{tr}(Q)/2,\quad
d=(Q_{11}-Q_{22}+2iQ_{12})/\mathrm{tr}(Q).
$$

A passive tangent rotation by $\psi$ sends $z\mapsto e^{-i\psi}z$, $d\mapsto e^{-2i\psi}d$. Use the four scalar inputs

$$
\xi=(c,\log q,|d|^2,\operatorname{Re}(d\bar z^2)).
$$

These specify the kernel up to rotation and reflection for a nonchiral surface, since $|z|^2=1-c^2$. The signed information needed for oriented moments remains in $z,d$. Rotate $U$ to the reflection pole $r$ by the shortest rotation $R=I+[n\times r]_\times+[n\times r]_\times^2/(1+c)$, defining frame $B=[RU,r]$. No division by $\|Pv\|$ is needed.

With $Y_{\ell m}\propto e^{im\phi}$ and no conjugation in the moment definition, predict local complex moments for $m\ge0$ as

$$
\widehat M^{B}_{j\ell m}=
\sum_{k=0}^{\lfloor m/2\rfloor} A_{j\ell mk}(\xi)\,z^{m-2k}d^k
+\mathbf{1}_{m\,\mathrm{odd}} B_{j\ell m}(\xi)\,\bar z\,d^{(m+1)/2}.
$$

The last term is instantiated only for odd $m$. The coefficient functions are real. The extra odd term permits the reflected asymmetry along $(Q/q-I_2)U^\top v$. Every term acquires exactly $e^{-im\psi}$ under a basis change. In particular $m=1$ admits $z,\bar z d$, while $m=2$ admits $z^2,d$. Higher orders transmit orientation into the higher bands omitted by the degree-two correction. At polar incidence only even orders can survive, retaining genuine anisotropy. At simultaneous isotropy and normal incidence only order zero remains in the local frame. At isotropy and oblique incidence the plane of incidence remains physically relevant.

Complete the negative orders by conjugate symmetry $M_{\ell,-m}=(-1)^m\overline{M_{\ell m}}$. Convert to an orthonormal real SH basis, rotate back to world independently by band, then restore native phases, scaling and layout. Define the rotation convention by $Y_\ell(Bu)=\mathcal D_\ell(B)Y_\ell(u)$, so that $M^w_\ell=\mathcal D_\ell(B)M^B_\ell$. The two frame factors cancel identically under a tangent-gauge change. This property concerns the feature encoder. The learned world-light MLP need not be invariant under rotation of the object relative to fixed lighting. Avoid Euler-angle branches. Verify against directly rotated moments and their derivatives, including switches of the numerical basis. [Spin representations][spin] and SH rotation are existing tools.

Use a small smooth network shared across physical states as a **frozen numerical approximation**. It predicts the coefficients above and two masses via a positive $I_0$ and a ratio $0\le I_5/I_0\le1$. Fit the reconstructed moments and derivatives, never individual coefficients obtained by dividing by small powers of $z$ or $d$. The basis is a symmetry-adapted ansatz. It does not guarantee uniform accuracy near the horizon. No camera, position, image, illumination, scan, object identity or fitted scene feature enters this numerical approximation beyond $v,n,Q$.

For $c\le0$ retain Gate 28’s zero specular extension for I and T. This creates a potentially discontinuous one-sided branch at $c=0$. It does **not** follow that the limit from above vanishes. Measure crossing frequency, weight and color jumps in the actual volume. Do not certify a two-sided derivative at zero. If these transitions dominate or make training unstable, stop the physical variant. A change of horizon model would require its own attribution.

### 5.4 The quantity the approximation must get right

For a tangent normal perturbation $\delta n$ at fixed outgoing direction,

$$
\delta r=2[(v^\top\delta n)n+c\,\delta n],\qquad
\delta P=-\delta n\,n^\top-n\,\delta n^\top .
$$

Use two different tests. In a material-transport test, carry $U$ with the perturbed surface and hold $Q$ fixed in it. In the geometry-head test hold the ambient logits fixed and differentiate the projected $Q$, both incident and reflected frames, the masses and the features. For $X=V\,\mathrm{diag}(\lambda)V^\top$ the spectral differential of $f(X)$ uses the divided difference $(f(\lambda_i)-f(\lambda_j))/(\lambda_i-\lambda_j)$ multiplying $(V^\top\delta X V)_{ij}$ in that basis. Its repeated-eigenvalue limit is $(1+\lambda_i^2)^{-3/2}$. Use the existing eigenvector-free evaluation for training.

A useful independent derivative follows by differentiating the **density** at fixed physical slope, with $T$ denoting the integrand and $J=\mathbb E[T]$:

$$
\delta J=\mathbb E\left[\delta T+
T\left(s^\top Q^{-1}\delta Q\,Q^{-1}s-\tfrac12\mathrm{tr}(Q^{-1}\delta Q)\right)\right],
\qquad
\delta M_j=(\delta H_j-M_j\delta I_j)/I_j .
$$

At the incident horizon the boundary term vanishes because the integrand contains the positive incident cosine. This reasoning assumes $c>0$, nonzero mass, and integrable derivatives. It does not remove rapid variation near grazing or apply to a discontinuous visibility test. With fixed normalized Gaussian nodes, differentiate the reparameterized integrand instead. Adding both Jacobians double counts slope motion. Use agreement between the two routes and a converged finite difference as a check.

Train the small numerical model on scene-independent forward values **and derivatives** of the world-space moments and masses, including error on unnormalized $H$. [Derivative training][sob] itself is established. Use smooth activations, scale angular changes in radians and width changes in log units, and balance by fixed per-block error scales. Sample directions at random rotations and deliberately cover normal incidence, isotropy, narrow lobes, extreme width ratios, and the previously failed grazing range. Reserve disjoint physical cells and independent high-order quadrature for verification. No scene outcomes enter this fitting. The network is frozen during reconstruction, with gradients to its inputs.

### 5.5 From a derivative to a geometry update

For composited samples $\hat C=\sum_i w_i C_i$ including the background, let $e=\hat C-C_{\rm obs}$. The photometric differential is

$$
\delta\mathcal L=
\frac{e^\top}{\sqrt{e^\top e+.001}}
\sum_i\big[w_i\,\delta C_i+C_i\,\delta w_i\big],
\qquad
\delta n_i=\frac{P_i}{\|\nabla f_i\|}\delta\nabla f_i
$$

away from normalization guards. The first term includes sRGB, clipping, reflected lighting and shared SDF features. The second moves opacity and transmittance. Preserve NeRO’s stopped sampling operations and actual visibility detachments. Distinguish the local normal partial from the full parameter gradient. Do not silently block the shared-feature route. At a correct normal, a biased rendering produces $J_n^\top e\ne0$ even if $J_n$ is exact.

On a small common multiview patch, stack RGB residuals and Jacobians in frozen robust weights. Let $J_b$ include shared color, metallicity, log-width, allowable anisotropy and low-dimensional light gain/color perturbations. Use the same shared nuisance model on the common subspace and report T’s additional directions separately. With a predeclared scaling and damping $\lambda$, evaluate

$$
R=I-J_b(J_b^\top J_b+\lambda I)^{-1}J_b^\top,\quad
g_n=J_n^\top R e,\quad H_n=J_n^\top R J_n .
$$

Compute via a regularized solve. $R$ is a damped residual operator, not an exact orthogonal projector. Report the weak directions of $H_n$, the true-normal bias and the signed response $g_n^\top\Delta n$ at a displaced normal in common local coordinates. A positive value predicts descent toward zero displacement. Use actual profiled loss differences as a check. Allowing each ray a free lighting gain would destroy the test. These low-rank probes do not reproduce full network reoptimization.

For a small normal displacement, the predicted compensation in this local model is $\Delta n_* \simeq -(H_n+\tau I)^{-1}g_n$ with a diagnostic trust-region damping $\tau$. Map displacement into the same tangent plane as the nearest valid reconstructed normal, then test whether its direction agrees with the final error more often on anisotropic data than on the isotropic twin. Use a common evaluation-only correspondence, report scale sensitivity, and record zero or unresolved directions separately. A low predicted bias with large surface error shifts suspicion toward opacity or visibility. This is a testable association, not a causal mediation estimate.

For the strongest mechanistic evidence, also perturb a known surface patch in **position** and **tilt**, compare native composited loss derivatives and finite differences at fixed sample support, and separately score the extracted SDF. Test whether a fixed-geometry appearance refit still exerts an outward/inward force on known geometry. A one-view normal Jacobian alone cannot answer that question. Use reserved synthetic witnesses only, with zero gradient feedback into scene training.

### 5.6 One fallback if the primary misses its runtime or derivative target

Use a first-order anisotropic correction to the analytic **all-band radial IDE**. Retain the scalar NeRO head, energy lookup and 72 inputs. In the narrow, unclipped regime, $h\simeq n+Us$ and $\omega\simeq r+2AUs$, with $A=cP+n(Pv)^\top$. Here $r^\top A=0$, and the outgoing angular covariance is approximately $2A Q_w A^\top$. Separate an oriented perturbation $\Delta Q=Q_w-\mathrm{tr}(Q_w)P/2$. The extra second-order Taylor term for a spherical harmonic is

$$
\Delta\Phi_{\ell m}=
e^{-\ell(\ell+1)\rho/2}\,
\big(A\Delta Q A^\top\big):\nabla^2_{\mathbb S^2}Y_{\ell m}(r).
$$

Use the intrinsic Hessian, equivalently the ambient Hessian of a smooth extension projected to the tangent plane minus $(r^\top\nabla Y)P_r$. The factor of two in covariance cancels the Taylor half. The radial attenuation is a damping approximation. At normal incidence $2q$ is the local isotropic variance for $Q=qI$. For the fallback set $q=\rho/2$ as a bandwidth convention only and bound the relative traceless correction smoothly below unit spectral magnitude. There is no calibrated conversion from native GGX FG to a Beckmann width.

This is a centered angular-spread approximation. It omits the mean shift, masking, Fresnel reshaping and nonlinear horizon clipping. The correct behavior at isotropy is exactly NeRO’s original encoding. At normal incidence the anisotropic even-order term survives. At grazing $A$ loses rank and the physical approximation weakens. Evaluate analytic polynomial contractions rather than forming huge Hessians in autodiff. This is the only fallback because it retains scalar compatibility, has no learned preintegration and changes orientation across more than degree two. It must independently pass the **geometry signal** and runtime tests. It cannot be described as an accurate implementation of C without passing C’s numerical tests. If a well-approximated C loses to I on geometry, do not automatically try this weaker approximation.

## 6. Minimal decision-driven study

All numerical margins below that are not inherited are **proposed engineering and scientific effect sizes for review**, independent of future results. Settle them before looking at outcomes. Preserve failed or collapsed endpoints as outcomes. Do not tune to Smoothcylinder, Cat or held reconstruction.

### Step 0 — Secure the experimental contrast

1. **Historical Sphere.** Seek the original Blender file or independent evaluated mesh and camera/depth export. Check transform, radius, camera shift, actual pixel-center convention, near/far support, scene scale, displacement modifiers, mask semantics, color management and axial versus range depth. If a differently shaded scene agrees only in geometry it can validate geometry, but cannot serve as the missing matched RGB light condition. Verify background and geometry alignment before fitting. Keep unsupported references out of quantitative claims.
2. **Controlled Sphere.** If the source cannot supply both conditions exactly, generate both halves together in a future approved batch. Use one sphere of declared radius, the same calibrated pose file and scale, a fixed world environment visible on missed rays, identical exposure, samples, transfer function, background and split. Use one integrator, independently verified under both materials, with the same diffuse/specular allocation, color, metal, Fresnel, and visibility. Prefer the verified original BRDF if available. Otherwise choose a documented anisotropic GGX acquisition with independent analytic intersections to avoid an inverse crime with the Beckmann teacher. Report the BRDF mismatch. Do not mix a new synthetic half with a historical half.
3. **Change anisotropy alone as closely as physics allows.** In actual squared slope-scale parameters use $Q_I=w^2 I$, $Q_A=R\,\mathrm{diag}(w^2e^\gamma,w^2e^{-\gamma})R^\top$. This fixes determinant and the product of widths. It does not fix trace, total energy or peak image brightness. For GGX these are scale parameters, not a finite slope covariance. One proposed synthetic choice is $w=.30$, $\gamma=\log 3$, a 3:1 width ratio away from poles. Use a known smooth traceless line field, e.g. a normalized-strength meridional field with $\gamma$ tapered by the squared tangent projection of a fixed polar axis. The tensor becomes isotropic at the two unavoidable defects. Keep $w$ constant there. Use one asymmetric, unclipped environment and fixed radiometry. Do not choose the light by reconstruction performance.
4. **Check observability before any training.** Verify identical intersections and backgrounds, convergence, no material-dependent camera or alpha changes, and report clipping, highlight coverage, image differences by elevation and width of the visible highlight in pixels. Require differences above both 3× numerical uncertainty and two 8-bit codes in at least one channel on ≥10% of foreground hits in a majority of fitting cameras. On a reserved multiview patch sample also measure the distance to the best scalar width under shared gain/color. A scalar refit that erases almost all contrast makes the test weak. Report it as inconclusive. A mean shift in brightness alone is weak evidence of directional structure.

### Step 1 — Establish the phenomenon before paying for a new shader

Train N on both acquisitions using one matched seed, 6033. Define $E$ as symmetric area-weighted mean nearest-surface distance, half the sum of predicted-to-reference and reference-to-predicted means, divided by the reference bounding-box diagonal. Include **every** supported extracted component. Let $\epsilon_E$ be an absolute uncertainty bound from independent mesh sampling and reference discretization measured before scoring. For the initial mechanism screen require

$$
E_{N,A}-E_{N,I}>\max(0.20 E_{N,I},3\epsilon_E)
$$

with corroboration by a worse depth tail, surface completeness or silhouette, and no unresolved camera/background defect. If both fail globally, inspect shared support and image formation first. If both succeed and differ less than the margin, report no material-specific breakdown under this acquisition. Do not choose a harder light post hoc. Historical data alone can support a practical test but cannot estimate this causal contrast.

### Step 2 — One bounded method-feasibility test

Fit the scene-independent approximation once after exact approval. The localized seed-6033 evidence motivates this developmental expense. Use [Gate 28’s evaluator][num] for the same feature, mass, derivative, chart and stress quantities. Retain its norm floors. Require nominal feature p95 ≤.08, normal and tensor Jacobian p95 ≤.20, mass p95 ≤.02, mass-Jacobian p95 ≤.12 and stress Jacobian p95 ≤.35, with the inherited maxima and seam tests. Require both historical grazing cases individually ≤.35 relative normal error as an added safeguard. Include unseen stress cells. Expect roundoff-level gauge independence for exact rotations. A visible seam triggers investigation even if a pooled limit passes.

Gate 28 also had separate known-light quadrature checks. A feature encoder alone does not produce arbitrary full-light radiance. Keep those rows as oracle controls, mark absent tests unmeasured and never substitute a mass pass for radiance agreement. For the new path use exact band-limited test lights and actual decoded RGB. Compare the surrogate and exact moments through identical frozen numerical decoders where available, using numeric exports only. Then fit the small C-like decoder on the archived Gate 27 training cases, both original seeds. No need to rerun A–D. Require fewer wrong held total and specular descent directions than A under every light pooled over the two seeds, no light more than five percentage points worse than C on either sign rate, and consistently lower held RGB error than A. Use the corrected 144-observation pooled denominator and report undefined stencils. Include a small shared-nuisance and composited test from §5.5 before escalating to a full SDF. If the advantage disappears when material is free, stop before claiming that C transfers.

Retain the Gate 28 ceiling of 4× original G for CPU appearance time at 512 points. For native training propose limits of 1.30× N’s full step time and 1.35× its peak allocated memory on identical hardware. Include backward through projected normals, visible sample counts, scalar pathways, and actual validation overhead. The new approximation is a distinct candidate requiring separate authorization. Gate 28 remains blocked.

### Step 3 — Isolate the intervention

| Geometry appearance | Matched isotropic observations | Matched anisotropic observations | What this identifies |
|---|---|---|---|
| N · official scalar NeRO with shared input adapter | N,I | N,A | Baseline vulnerability |
| I · physical scalar shader | I,I | I,A | Stronger isotropic modeling, gain, capacity and implementation effects |
| T · same shader with learned tangent anisotropy | T,I | T,A | Value of the directional degrees of freedom |

Six unique 300k histories yield three distinct contrasts. Run **I,A and T,A next**. If T cannot beat both I and N on the target material, stop after four. If it can, finish the two isotropic cells. Here the first subscript denotes the fitted method and the second denotes the generating material (I for isotropic, A for anisotropic). The two-by-two interaction inside the physical model is

$$
\Delta=(E_{I,A}-E_{T,A})-(E_{I,I}-E_{T,I}).
$$

Positive $\Delta$ favors a material-specific benefit. Require on the anisotropic object at least 15% lower $E$ than **each** scalar model, $\Delta>3\epsilon_\Delta$ using propagated numerical uncertainty, and reduction of at least half the original N anisotropy penalty relative to N,A. Also require T,A within 20% of the N,I error plus the uncertainty allowance to use the stronger word “recovered”. For a near-zero reference error use an absolute uncertainty floor. An empty extraction is a failed reconstruction. If a baseline collapses, report failure incidence and absolute geometry separately rather than manufacturing a percentage from an undefined distance.

**Guardrails.** For claims of improvement, require no more than 0.5 percentage point loss in held silhouette IoU or F-score at 1% of reference diagonal, and no more than 10% worsening of depth and signed-normal p95 beyond numerical uncertainty. On the isotropic twin, Cat and Horse use the same guards and allow at most 5% deterioration of symmetric distance vs N, per object, with absolute numerical floors. A mixed result should remain mixed. Report whether T merely improves I’s scalar error under both materials. Predeclare the tolerances in absolute scene units as well where a physical reference permits.

**Reconstruction discipline.** Keep the [official objective][nero-loss] including RGB, .1 Eikonal, the native initial SDF term with unit-start cosine over the first 1k, inverse-scale freeze through the first 15k and occlusion starting at 20k. Keep the original 50k cosine annealing endpoint for NeuS, Adam, 300k learning-rate horizon, 512 rays/update and 64+64+32 sample slots. No mask loss, opacity entropy, curvature, extra stability, normal/depth supervision, geometry prior from a scan, foreground resampling, or additional appearance-loss term in scene optimization. Retain the geometric SDF initialization. Match first-layer inputs, common initial bytes where shapes agree, ray identities and sampling randomness. Log unavoidable divergence of SDF-dependent sample locations. Check a tape crossing the first reshuffle. Preserve standard behavior across methods. If instrumenting randomness changes native arithmetic, disclose that and keep the official control separately identified.

Record lightweight fixed milestones at 1k, 15k, 50k and 150k within the histories. Preserve the natural 20k objective transition. Use 300k as the only primary endpoint. Record stability pulses, learned anisotropy, opacity on mesh misses, true-normal bias in evaluation probes, exposure clipping, and gradient magnitudes on shared SDF parameters. Do not select checkpoints. Avoid restarting abbreviated histories.

**Evaluation.** Use the same sign, scale and camera conventions for all methods without outcome-dependent alignment. Extract the 512³ raw-SDF zero set on the fully supported cells with the accepted exact float32 degeneracy rule. Preserve the official masked extraction separately. Report missing, excess, nonpositive-facing, invalid and undefined counts, precision/recall, own and intersected support, signed depth bias, absolute depth and signed-normal median/p95/p99 and >30° errors. Report both surface-distance directions, F-scores at 0.5% and 1% of the reference diagonal, boundary/component counts, and visibility. On Sphere include radius bias and dispersion about the **known** center. On Smoothcylinder separate sidewall, caps and rim. Use an RGB-only fit even for fully labeled synthetic data. Mesh metrics outrank display RGB. Retain opacity-normalized and full-volume depth as diagnostics.

### Step 4 — Confirmation, ablations and material recovery

- Repeat the four I/T interaction cells at seed 6034 only if the first interaction is promising. Report individual differences. Two seeds are a robustness check, not a population estimate. If the N contrast underlies a causal publication claim, replicate both N cells too. Use each scene as a unit of transfer. Correlated pixels and cameras are not independent trainings.
- Freeze the winning method before opening **Smoothcylinder** results. Require a geometry reference with validated depth, scale and camera conventions. Compare N/T without tuning. If the historical data remain unauthenticated, a clearly labeled independent analytic smooth-cylinder acquisition can test transfer. It cannot retrospectively validate the archived case.
- Compare N/T on original **GlossySynthetic Cat** and then **Horse** for detail preservation. Use their official scene settings and common evaluation support. Confirm isotropic material provenance or qualify them as standard glossy-object transfer. Use Gate 29 N on Bell L1 unchanged if adding a single transfer run with compatible support, schedule and extraction. Gate 25 and Bear histories are contextual. Do not spend new histories replicating their controls.
- If T wins, one **energy-only** ablation on anisotropic Sphere keeps $E(Q)$ and feeds $M(\sqrt{\det Q}\,I_2)$ to the light networks. This tests whether directional moments add to azimuth-dependent gain. For a derivative-training claim compare a value-only surrogate with identical offline examples, capacity and cost on the derivative panel. For a claimed endpoint gain from derivative training, require the corresponding end-to-end control. A fixed-light diagnostic rotating the director by 90° at unchanged widths helps distinguish orientation from an altered scalar bandwidth. Keep all tests prospectively declared.
- Necessary external comparisons are the official NeRO recipe and **AniSDF** on the same image inventory. Audit actual mask access, samplers, regularizers and extraction before labelling any released recipe mask-free. Identify adaptations. Compare **ShinyNeRF** on compatible held RGB, normals and depth with coverage, ideally using the same synthetic pair. Label density depth separately from mesh intersections. For a claim against mixture encodings use a matched NeRO-backbone mixture control. External native scores alone cannot isolate the encoding.
- Only after geometry succeeds, fit the same accepted **Final-Ambient-Joint** with diffuse-white .01 on N and T meshes. Optimize on each reconstructed positive-facing inventory with observed RGB, including unmatched hits. No oracle correspondence filtering. Start Stage II fresh. Compare true-material fixed-geometry rendering where truth exists, fitted-light reconstruction, true-light substitution and common unseen-light relighting separately. Use defined correspondences and transported tensors for physical errors, and disclose BRDF mismatch. [Gate 23][g23] and [Gate 30][g30] provide the reporting structure. No new geometry supervision is needed.

## 7. Compute and feasibility

- A 300k history uses 153.6M primary training rays and 24.576B final sample slots. The actual shaded fraction is smaller and must be measured. Even a tenth of the slots shaded with 768 directions would imply about 1.89 trillion directional evaluations, before backward recomputation. Do not multiply a point-fixture CPU ratio by end-to-end GPU hours.
- With the proposed basis, the counts of real amplitude outputs per block at degrees 1, 2, 4, 8 and 16 are 3, 5, 11, 29 and 89. Predict 276 scalar outputs including both masses. A two-hidden-layer width-64 model costs about 22k multiply-accumulates per point before forming covariants and rotating. Two real harmonic matrix-vector rotations cost about 3k more, **excluding construction of the rotation matrices**. The 1,493 matrix entries per point alone could occupy 467 MiB in FP32 across all 81,920 slots of one batch. Stream bands or reuse recurrence intermediates. Rotation construction, backward memory and high-order conditioning are genuine feasibility risks.
- For planning, 32,768 intrinsic training states plus 4,096 reserved states at $4\times32^2$ nodes each imply about 151M base teacher directions, before derivative work or high-order convergence checks. A center plus eight finite-difference evaluations per state would cost about 1.36B directions. Prefer paired value/derivative evaluation at shared nodes and a smaller independent step-and-order panel. These are estimates for one numerical fit. No claim of sufficient training density is made. Cap the first attempt at one model and a separately approved resource budget. Do not silently scale it until it passes.
- The measured Bell runtimes were 7.29 A100-hours for official N and 10.87/11.17 for Gate 25 A/B. The following estimates assume 7.3–11.2 hours per baseline and allow 30% extra for I/T. At those rates, two N histories cost about 15–22 GPU-hours. Four histories total about 29–52 and six about 44–81. Four second-seed I/T cells add roughly 29–58. Three N/T transfer pairs add roughly 44–77. Replication of the N pair adds another 15–22. External baselines, target acquisition, offline approximation, endpoint scoring and downstream recovery are separate. Sphere’s native raster and first-shuffle timing differ substantially from Bell. Replace these estimates with measured per-step and validation costs before a full commitment.
- At 89 × 1080² there are 103,809,600 fitting rays. A full 512-ray/update traversal takes approximately 203k updates. A 50k prefix samples only about a quarter of this inventory. This is another reason to avoid early endpoint selection. Use split-safe full-frame sampling and preserve all absolute-step schedules.

## 8. What would be publishable?

| Proposed claim | Minimum evidence | Interpretation if it fails |
|---|---|---|
| Isotropic appearance can drive biased shape updates under anisotropic observations | Matched material pair, N failure contrast, directionally consistent force after nuisance profiling, and actual spatial shape bias | Reframe as a dataset, observability or optimization problem. |
| A compact preintegrated shader preserves useful geometry gradients | Accurate independent value/derivative tests through difficult cases, held descent after a learned decoder and practical native cost | A fast forward fit alone is insufficient. Keep exact moments as a reference. |
| Directional freedom improves shape without additional geometry constraints | T wins over both scalar controls, positive interaction across seeds, energy-only control and independent Smoothcylinder confirmation | An I win points to scalar modeling. An energy-only tie weakens the angular-feature claim. |
| The same method preserves ordinary glossy shape | No tuning after Sphere, per-object Cat and Horse guardrails, no hidden segmentation inputs, fair external baselines | Restrict claims to the verified material and geometry regime. |
| Shape improvements benefit inverse rendering | New Stage II comparison with identical recipe and fixed-light geometry controls, defined support and unseen-light results | Report geometry gains alone. Keep the accepted practical pipeline. |

The strongest paper would connect a falsifiable appearance-induced geometry bias to an efficient, rotation-consistent approximation that preserves useful derivatives after light fitting. A contribution could be the particular physical tensor-to-moment map and its validation under joint geometry optimization. SH rotation, ASGs, mixtures, split sums, Ambient tensors and derivative fitting are individually established. The literature reviewed here provides no basis for a “first anisotropic neural reconstruction” claim. An independent direct comparator and a final prior-art check remain necessary.

**Recommendation for review.** Prioritize the bounded physical moment fit and its derivative checks. Defer publication-level replication until the method shows a useful improvement. Reserve the projected tensor method and one analytic fallback as specified. Keep Gate 22/23 as the practical pipeline and Gate 37 G0 as the Bear control. Do not conflate the independent tray-depth question with this appearance study.

---

### Source notes

The local thesis is Alireza Isavand, *Beyond Isotropy: Extending Neural Inverse Rendering to Anisotropic Materials*, University of Alberta, 2026, file `evidence/thesis-docs/Isavand_Alireza_202601_masters.pdf`. The interpretation uses its equations, reported tables and ablations together with the available code. Historical numeric comparisons have their original provenance limits. Project links below point to the published Gate 38 tree. Upstream NeRO links use commit `89166a96ea81141dfeec5ba0fc541ccaec92aae4`. The external review covers primary papers and the relevant public source paths of NeRO, Ref-NeRF/MultiNeRF, AniSDF, ShinyNeRF, AnisotropyEditor and nvdiffrec. Source inspection did not execute external code or load model files.

[repo]: https://github.com/alirezaisavand/Nerofactor/tree/b5d8e81628ccbd907d94506616182906dece5f03
[history]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/docs/results/publication_gate31/historical-geometry-loss-audit/CROSS_OBJECT_REPORT.md
[volume]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/docs/results/publication_gate24/volume-diagnostic-v2/REPORT.md
[sphere]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/docs/results/publication_gate32/preparation-v1/READINESS.md
[pilot]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/docs/BELL_ANISOTROPY_E11F_RESULTS_V1.md
[proj-g]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/scientific_sources/geometry_g/network/field.py
[proj-a]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/scientific_sources/material_a/network/field.py
[g24-src]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/scientific_variants/geometry_tensor_ide_v1.py
[g27-src]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/scientific_variants/geometry_appearance_gate27.py
[g28-src]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/scientific_variants/geometry_spd_appearance_gate28.py
[corrected]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/docs/NATIVE_MATERIAL_A_CORRECTIONS_E10.md
[physical]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/benchmarks/beckmann_reflectance_v2.py
[ambient]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/scientific_variants/donut_tensor_d8.py
[num]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/experiments/bench_geometry_spd_gate28.py
[g18]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/docs/results/publication_gate18/complete-v6/RESULTS.md
[g23]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/docs/results/publication_gate23/complete-v2/RESULTS.md
[g24]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/docs/results/publication_gate24/complete-v1/RESULTS.md
[g25]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/docs/results/publication_gate25/complete-v1/RESULTS.md
[g26]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/docs/results/publication_gate26/complete-v1/RESULTS.md
[g27]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/docs/results/publication_gate27/complete-v1/RESULTS.md
[g28]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/docs/results/publication_gate28/preparation-v1/RESULTS.md
[g29]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/docs/results/publication_gate29/complete-v3/RESULTS.md
[g30]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/docs/results/publication_gate30/complete-v1/RESULTS.md
[g32]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/docs/results/publication_gate32/recovery-v3/RESULTS.md
[g33]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/docs/results/publication_gate33/complete-v1/RESULTS.md
[g34]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/docs/results/publication_gate34/complete-v3/RESULTS.md
[g35]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/docs/results/publication_gate35/complete-v1/RESULTS.md
[g36]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/docs/results/publication_gate36/complete-v2/RESULTS.md
[g37]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/docs/results/publication_gate37/complete-geometry-v4/RESULTS.md
[g38]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/docs/results/publication_gate38/depth-readiness-v1/RESULTS.md
[g281]: https://github.com/alirezaisavand/Nerofactor/blob/b5d8e81628ccbd907d94506616182906dece5f03/docs/results/publication_gate281/preparation-v1/RESULTS.md
[nero-f]: https://github.com/liuyuan-pal/NeRO/blob/89166a96ea81141dfeec5ba0fc541ccaec92aae4/network/field.py
[nero-r]: https://github.com/liuyuan-pal/NeRO/blob/89166a96ea81141dfeec5ba0fc541ccaec92aae4/network/renderer.py
[nero-loss]: https://github.com/liuyuan-pal/NeRO/blob/89166a96ea81141dfeec5ba0fc541ccaec92aae4/network/loss.py
[cat-cfg]: https://github.com/liuyuan-pal/NeRO/blob/89166a96ea81141dfeec5ba0fc541ccaec92aae4/configs/shape/syn/cat.yaml
[ball]: https://github.com/liuyuan-pal/NeRO/blob/89166a96ea81141dfeec5ba0fc541ccaec92aae4/configs/shape/nerf/ball.yaml
[loader]: https://github.com/liuyuan-pal/NeRO/blob/89166a96ea81141dfeec5ba0fc541ccaec92aae4/dataset/database.py
[restored]: https://github.com/alirezaisavand/Nerofactor/blob/15b6fee08911a6aa85c33a1e57e2edc220a8cb30/network/renderer.py
[ref]: https://dorverbin.github.io/refnerf/
[ref-code]: https://github.com/google-research/multinerf/blob/main/internal/ref_utils.py
[nero]: https://liuyuan-pal.github.io/NeRO/
[nvd]: https://github.com/NVlabs/nvdiffrec/blob/main/render/light.py
[asg]: https://cg.cs.tsinghua.edu.cn/people/~kun/asg/paper_asg.pdf
[anisdf]: https://arxiv.org/html/2410.01202v1
[shiny]: https://arxiv.org/html/2512.21692v1
[major]: https://xavierchermain.github.io/publications/aniso-ibl
[major-code]: https://github.com/iota97/AnisotropyEditor/blob/main/src/Render/Shaders/fast.frag
[conv]: https://graphics.stanford.edu/papers/convtheory/
[shbrdf]: https://www.microsoft.com/en-us/research/wp-content/uploads/2017/01/shbrdf.pdf
[basis]: https://research.nvidia.com/labs/rtr/publication/xu2022lightweight/
[nde]: https://arxiv.org/html/2405.14847v1
[spec]: https://limacv.github.io/SpecNeRF_web/
[fact]: https://openaccess.thecvf.com/content/CVPR2025/papers/Fan_Factored-NeuS_Reconstructing_Surfaces_Illumination_and_Materials_of_Possibly_Glossy_Objects_CVPR_2025_paper.pdf
[micro]: https://arxiv.org/html/2610.19681v1
[spin]: https://arxiv.org/abs/2006.10731
[sob]: https://papers.neurips.cc/paper_files/paper/2017/hash/758a06618c69880a6cee5314ee42d52f-Abstract.html
[ani-tex]: https://github.com/G-1nOnly/AniSDF/blob/daf40f842069111b0cc0f2f47cfe5a3a8df24013/models/texture.py
[ani-asg]: https://github.com/G-1nOnly/AniSDF/blob/daf40f842069111b0cc0f2f47cfe5a3a8df24013/models/ASG_encoder.py
[ani-cfg]: https://github.com/G-1nOnly/AniSDF/blob/daf40f842069111b0cc0f2f47cfe5a3a8df24013/configs/anisdf_shiny.yaml
[shiny-model]: https://github.com/multimedia-eurecat/ShinyNeRF/blob/15c74e98eff684dc0f650b9ecaf00d6bdc19d40e/src/model/shinynerf/model.py
[shiny-code]: https://github.com/multimedia-eurecat/ShinyNeRF/blob/15c74e98eff684dc0f650b9ecaf00d6bdc19d40e/src/model/shinynerf/shiny_utils.py

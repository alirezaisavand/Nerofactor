# V2 native Sphere pilot preparation

The implementation preserves the frozen width-64 weights, scalar anchor, gauge-covariant representation, physical reflectance and 144 channels. The pinned PyTorch 1.8.1+cu111 image rejected backward through the old complex indexed outputs on CPU. The replacement evaluates the same contractions in real pairs, gathers repeated terms into fixed slots, and evaluates the 2×2 bounded spectral map using even invariants at repeated eigenvalues. The host test reproduces original V2 values and first derivatives and checks finite curvature. The pinned-image tests exercise the replacement with finite differences, the same official shader and compositor source, and the generated dispatch. They run with GPUs hidden. Native CUDA replay, timing and profiler admission remain execution gates. [Protocol](../../../protocols/SPHERE_V2_NATIVE_PILOT_V1.md)

## Own-mass shared nuisance reference

Both arms used authenticated saved decoder weights, the same Gate 27 three-light development inventory and twelve authenticated surface/view configurations per light across the four group-center combinations. Each group has three eligible views. Two width perturbations at ±.02 log scale passed the original quadrature comparisons. The final preparation used 9,331,200 reference direction slots and took 1.73 seconds in the bounded four-core process. Original center targets, exact diffuse and the original 512 reserved cells remain intact.

| Development metric | Matched scalar I-A | Tensor T-A |
|---|---:|---:|
| Held linear-RGB RMSE using predicted masses | .0078964 | .0038515 |
| Wrong fixed directions | 0/12 | 0/12 |
| Wrong directions after shared gain/width projection | 2/12 | 1/12 |

Twelve of the 24 pooled group/seed/light entries have sufficient independent direction magnitude. The other twelve remain visible as low-signal entries. All 24 have rank two nuisance columns. This is a small matched transfer diagnostic with width/gain coupling. Full material and illumination identifiability remains open. No 50k history has run. [Reference identities](reference.json)

Two development attempts retained their numeric partial outputs. The first stopped at a residual broadcast error, and the second at a NumPy integer JSON encoding error. Their directories end in `937186c07b3b4c43a60f212141193224` and `b93c61ee05ab4c94ad55b0e41178c824` under `/home/isavand/paper/evidence/sphere-v2-native-pilot-reference-v1-*`. Both were CPU preparation. The proposed batch uses the separately identified complete capture.

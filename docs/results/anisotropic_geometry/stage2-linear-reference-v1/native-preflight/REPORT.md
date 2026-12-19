# Sphere Stage-II Python compatibility revision

**Decision: FIX AND PROCEED after exact execution approval.**

The researcher identified a genuine startup incompatibility. The exact frozen image `sha256:40024bfedce45251e359d6af63f26bf5a497136d2916d8b06046cc09b5f45331` uses Python 3.8.10, Torch 1.8.1+cu111, NumPy 1.24.4 and Open3D 0.16.0. The original generated trainer boundary raised `AttributeError` because `ast.unparse` is absent. [Original reproduction](original-failure.txt).

The correction compares the structural AST of the iterator with the parsed `range(10000)` expression and requires exactly one matching loop. It retains the entire optimizer body comparison with attributes excluded. The generated trainer text is identical to the original proposal, SHA-256 `a0a252b6714fb737366ecad3f647cbfef14598e960ce681bbb32855f5328adff`. The new focused test exercises missing `ast.unparse`, rejects duplicate or wrong-budget loops, and detects a changed optimizer body. All six host tests pass.

## Actual container preflight

The guarded generated trainer ran through the inherited runtime, acquisition and mesh loading boundary in the frozen image for each receiving geometry. Both runs used `/usr/bin/python3 -I -B`, four CPUs, 8 GiB RAM, no swap, network isolation, read-only source and actual fitting mounts, and hidden CUDA. The test-only fixture deliberately lacked execution approval and included two invalid scalar admission JSONs. It cannot pass the native CLI authorization. The guard stopped after authenticated CPU mesh loading, before output creation, model construction, renderer creation or optimization.

| Arm | Actual fitting observations | Validation | Mesh vertices | Mesh triangles |
|---|---:|---:|---:|---:|
| N-A | 1,885,970 | 21,191 | 225,094 | 450,184 |
| T-A | 1,887,694 | 21,199 | 225,309 | 450,614 |

The preflight additionally imported the actual native material, renderer, learning-rate, tensor, evaluation and integration dependencies, verified all 12 imported pinned scientific modules and loaded the accepted tracing extension (SHA-256 `800606e1544c42f3e750978d0cce747c5b69c15996391a8709fdc3669274f3e5`). The held Open3D API returned the expected distances, normals and miss for three synthetic rays per arm. The generated independent Oracle integration binding compiled without invoking quadrature, and the native Torch HDR lookup agreed with the NumPy definition. No additional immediate incompatibility was observed at these boundaries. The concise source inspection found Python 3.9-only operations in unrelated host-side historical analysis commands and tests, which have no dispatch in this native batch.

The [N-A log](N-A-actual-native.txt), [T-A log](T-A-actual-native.txt), [host tests](host-tests.txt) and [final native freeze verification](final-native-freeze.txt) preserve the results. The actual corrected plan was also reconstructed and verified on the host from the sealed files. The final native process verified all 207 source identities using Python 3.8. No GPU context, scientific renderer call, historical checkpoint read or optimizer update was authorized or performed. Scientific shader compatibility and precision remain mandatory execution-time checks.

## Exact revised proposal

- Protocol `sphere-stage2-ambient-joint-pair-v1`
- Previous reviewed freeze `0b33d9e817d8e4fba8abba92f54949531ee38dcde8d33dd29abc93a80bf4a6fb`
- Corrected freeze `e98f7ef9548a1357eaf46d14f13f7392985c6b07b17b973e91a9524a6410c958`
- Reference seal `0116286ee87bad619f9a5b1c48791f32a3d700437a49cce3b1d8a896ca55cff1`
- Fresh output `/home/isavand/paper/evidence/sphere-stage2-ambient-joint-pair-v1-619bd5b90bdb4df89fdfebd19a0bf441`

The [freeze comparison](freeze-difference.json) confirms equality of every non-source-manifest field and exactly two changed source identities. Both 10k histories, data inventories, initialization, optimizer, objectives, independent evaluation, checkpoint windows and resource limits retain their reviewed definitions. The CPU acquisition freeze and all corresponding evidence remain archived under their original identities. The new Stage-II output has never been created. Use the [current protocol](../../../../protocols/SPHERE_STAGE2_AMBIENT_JOINT_PAIR_V1.md) for subsequent exact approval.

# Smoothcylinder proxy normal integration

**The frozen CPU diagnostic stopped at mesh validity before held evaluation.** The single confidence-weighted sparse solve returned. Its direction failed the required face-area or face-normal checks at every permitted step, including all six halvings after the global displacement cap. Exit code 1 and the original traceback were preserved. No candidate mesh or vertex-displacement ledger was emitted. No held reference depth or reference normals entered the run, and no geometry metrics can be attributed to this attempt.

The freeze used only the authenticated T-A proxy and fitting-view consensus target seal. The pre-freeze analytic fixtures verified tilt correction, preservation when normals already agreed, and zero displacement with no supported targets. Those checks did not exercise the triangle quality of the actual proxy.

A file-only read of the unchanged proxy found 139,575 vertices and 279,146 faces. The shortest triangle altitude was 1.21e-7 scene units versus a median shortest altitude of .00277. There were 49 faces shorter than 1e-6 and 488 shorter than 1e-5 by that measure. Such triangles can make relative area and normal checks sensitive to very small vertex movements. The failed attempt saved neither the proposed displacement nor the per-face rejection counts, so the evidence cannot identify the rejecting condition or establish that slivers caused the stop.

The outcome establishes that the single frozen update could not produce an admissible mesh under its validity constraints. It leaves cap elevation, planarity, depth and normals, sidewall and rim preservation, and silhouette changes unresolved. There is no mesh to carry into Stage II. A future mesh-only attempt would first need a controlled input-mesh conditioning step or a geometry-constrained integration method, with explicit validity evidence and the same held comparison. Neither was tried here.

Preserve original T-A as the accepted baseline, the stereo feasibility failure, and the mixed consensus-guided result with its persistent cap benefit. There was no GPU work, training, retuning, or retry.

[Prospective protocol](../../../protocols/SMOOTHCYLINDER_PROXY_NORMAL_INTEGRATION_V1.md) · [Verification and immutable input identities](verification.json) · [Failure log](host-console.txt)

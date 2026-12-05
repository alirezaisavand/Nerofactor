# Gate 29 · Official NeRO Stage I execution failure

**BLOCKED at native nvdiffrast identity.** The one authorized launch reached the isolated worker on the frozen Docker image. It stopped before constructing the trainer, after 28.58 seconds in the worker. The detached tmux launcher recorded exit code 1 for training and for the overall batch and verified that the training container was absent. There were zero optimizer updates, validation calls and checkpoint loads. Endpoint evaluation and scientific verification never started. The original authorization, freeze, native receipt, consoles, copied source mounts, build artifacts and cleanup records are preserved. [Hash-bound failure evidence](failure-evidence.json)

## Diagnosis

The worker validated the archived cache bytes before copying them. Gate 29 used `shutil.copyfile`, which retained file contents and reset modification times. The original Ninja log records timestamps that still match all 16 archived build outputs. The failed cache contains that complete original log followed by another 16 compile/link entries with the same rule hashes. The two `build.ninja` files have identical bytes. The rebuilt cache differs in five CUDA object files, the linked plugin and the two Ninja metadata files. Both versions of the plugin have 5,454,392 bytes, so size-only validation would have missed the rebuild.

| Plugin | SHA-256 |
| --- | --- |
| Frozen and archived | `415d946526fc8e8a0f6180a4de009eaab123d2d7404bcca38ac61308af1f80b0` |
| Loaded by the failed worker | `64dd5c25f4ab2a7d851f2c39568a859a89595985a35c27efda1d3fea86111917` |

The evidence supports a cache-transport failure. A file-only copy check preserved all 19 hashes under both transfer methods. It preserved 0/19 original modification times with `copyfile` and 19/19 with the metadata-preserving `copy2` used by the accepted Gate 11 and Gate 22 geometry paths. The failure occurred before the foreground texture numerical witness, so the rebuilt plugin has no scientific qualification. There are no NeRO silhouettes, geometry, optimizer trajectories or rendering scores to compare. [Frozen worker](../../../../experiments/bell_nero_gate29.py) · [Accepted cache transport](../../../../experiments/bell_geometry_gate11.py)

## Research decision

Fix the cache transport in a fresh versioned preparation by reusing `copy2` and checking both byte identity and the copied timestamps. Keep the exact archived plugin hash and the mandatory native FG and 1k lifecycle gates. The file-only check establishes preservation of metadata. The plugin identity at native load remains to be verified under a separate execution approval. Leave the failed batch and its freeze intact.

The official NeRO geometry comparison remains the next publication-critical experiment. Gate 22/23 remains the practical pipeline, all Gate 25 controls remain valid, and Gate 27 C remains the leading future appearance candidate. The failure supplies no grounds for choosing among NeRO Stage II, independent synthetic confirmation and Bear real-object validation. Integrated SPD geometry remains blocked and direct quadrature development remains paused.

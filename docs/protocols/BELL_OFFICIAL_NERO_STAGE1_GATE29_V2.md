# Gate 29 V2 · Native cache transport

Reuse the [Gate 29 V1 scientific protocol](BELL_OFFICIAL_NERO_STAGE1_GATE29_V1.md). The V1 launcher exited before trainer construction when Ninja rebuilt the nvdiffrast plugin. Its execution, authorization, freeze and 89-artifact failure manifest remain the historical record. [V1 failure diagnosis](../results/publication_gate29/execution-failure-v1/EXECUTION.md)

Both native phases now use the metadata-preserving cache copy already used by Gate 11/22. Before phase dispatch, each copied file must match its frozen byte identity and nanosecond modification time. This includes the original Ninja log and dependency file. The accepted plugin SHA-256 remains `415d946526fc8e8a0f6180a4de009eaab123d2d7404bcca38ac61308af1f80b0`. The loaded-plugin and FG texture checks remain mandatory in training. Both phases retain final binary verification. [Worker](../../experiments/bell_nero_gate29.py)

The focused CPU regression uses the actual native transport function on the 19-file accepted cache. All byte identities and nanosecond timestamps match. Substituting the V1 copy operation triggers the timestamp guard. This test reads and copies files without loading the native plugin. Native qualification remains part of the future authorized batch. [Regression check](../../tests/scientific/test_bell_nero_gate29.py)

The V2 freeze changes the protocol and output identity, pins the cache modification times, and records the previous failure and the changed source/document identities. The V1 upstream commit, acquisition, seed, optimizer, 300k endpoint, 5k validation cadence, 1k lifecycle gate, all work/resource limits, extraction and evaluation definitions remain frozen verbatim. The existing launcher retains detached tmux ownership and cleanup. [V2 freeze](BELL_OFFICIAL_NERO_STAGE1_GATE29_V2.freeze.json)

## Execution authorization proposal

Authorize one launch at the reviewed V2 commit and its exact committed V2 freeze digest, with the source, image and fresh output in the freeze. Bind the full V2 work and resource dictionaries via `benchmarks.bell_nero_gate29.authorization(freeze, commit, freeze_sha256)`. The launch includes one 300k history, the two fresh owned CPU reads at 1k and 300k, the bounded endpoint evaluation and file-only verification. After explicit approval, supply the resulting authorization file through `BELL_NERO_GATE29_AUTH` to `experiments/run_bell_nero_gate29.sh`. A mandatory gate failure stops the batch.

Official NeRO Stage I remains the immediate publication priority. Gate 22/23 remains the practical pipeline and the four Gate 25 cells remain the comparison controls. Keep Gate 27 C as the leading future geometry-appearance candidate. Integrated SPD reconstruction remains blocked.

# Gate 32 V2 · metadata-staging execution proposal

Preserve the V1 failure. The only changes are the import metadata, versioned dispatch and fresh output identity. The proposed six arms, native kernels, optimizer, sample counts, checkpoint reads, plots and offline scoring are unchanged. Use the original protocol for the scientific definitions. [V1 failure](RESULTS.md) · [Protocol](../../../protocols/BEAR_INITIALIZATION_GATE32_V1.md)

| Binding | Value |
| --- | --- |
| Source commit | Clean published commit containing this proposal, identified in the delivery |
| Protocol | `bear-initialization-gate32-v2` |
| Freeze | `docs/protocols/BEAR_INITIALIZATION_GATE32_V2.freeze.json` |
| Freeze SHA-256 | `9d0f574b715f2b417b604c459163c62a900de7b79c697873048cc148301683d1` |
| Output | `/home/isavand/paper/evidence/bear-initialization-gate32-v2-ed19374b59ef4118889e30a7004ce011` |
| Runtime image | `sha256:40024bfedce45251e359d6af63f26bf5a497136d2916d8b06046cc09b5f45331` |
| Geometry source | `79252178e65914ad1acbc14790b1514f276bfea0` |
| Launcher | `experiments/run_bear_initialization_gate32_v2.sh` |

After exact approval, generate the authorization with `experiments.bear_initialization_gate32_v2.authorization` using its V2 `plan`. Supply it via `BEAR_GATE32_AUTH`. Use the same independently persistent tmux server, six frozen histories and output isolation. Preserve the first mandatory failure and all available work.

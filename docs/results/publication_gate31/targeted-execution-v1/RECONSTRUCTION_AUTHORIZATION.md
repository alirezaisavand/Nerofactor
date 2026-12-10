# Gate 31 reconstruction execution proposal

Approve one execution of the exact clean commit containing this proposal. The authorization uses the full commit SHA, with the verified published commit recorded in the delivery.

| Binding | Value |
| --- | --- |
| Protocol | `bear-practical-inverse-gate31-v2` |
| Freeze | `docs/protocols/BEAR_PRACTICAL_GATE31_V2.freeze.json` |
| Freeze SHA-256 | `3b2e00c69da613985201f4f7afb87546d91a506b1c154a5a8ccfc29116c2e2eb` |
| Fresh output | `/home/isavand/paper/evidence/bear-practical-inverse-gate31-v2-65cf79c4283f4cb6a710596368263ff5` |
| Launcher | `experiments/run_bear_gate31.sh` |
| Runtime image | `sha256:40024bfedce45251e359d6af63f26bf5a497136d2916d8b06046cc09b5f45331` |
| Acquisition manifest SHA-256 | `3d3775080d61cea9928c1def18a51ec93f6ac43040752d03167997553083cd20` |
| Practical binary admission SHA-256 | `9a34890bb1184ee519d04b7424062dd8b9d7b857b405ddb6d82d00e588af048b` |
| Scan SHA-256 | `72eb9b2f4806cd3619b51d2d71e6d8964c7fe36875d52ba2e3d5782d5fde0900` |
| Seed | `6033` |

Generate the execution JSON only after approval using `experiments.bear_gate31.authorization(f, commit, freeze_sha256)` and supply its absolute path through `BEAR_GATE31_AUTH`. Authorize one persistent tmux launch and the complete frozen work and resource dictionaries. The phase order is geometry training, geometry extraction, conditional compatibility, conditional material training, conditional held appearance and file-only verification. The approved lifecycle would continue past 1k after its check and automatically follow the frozen geometry handoff decision at 300k.

- Geometry uses exactly 300,000 updates and 512 rays per update. Authorize two fresh owned CPU reads at 1k and 300k. Preserve the train/validation cadence, original losses and schedule, one 512³ extraction, and the existing mesh and SDF gates.
- If the geometry and native compatibility gates pass, authorize exactly 10,000 Final-Ambient-Joint updates at 512 observations per update. Authorize five fresh owned CPU roundtrips at 2k/4k/6k/8k/10k and one separate fresh 10k held restoration. Keep diffuse-white .01 and the original learned-only dispatch. Use the frozen fitting-only mask gate of .90 pooled precision and .90 pooled recall and stage held images after fitting worker cleanup.
- Use the pinned A100 GPU 0, four CPUs, 128 GiB RAM without swap, 256 PIDs, 4 GiB shared memory, .75 G and .25 A allocators, 16 GiB per native phase, 201,600-second overall watchdog and a 30-second kill grace. Preserve the individual work ceilings and inner and outer watchdogs in the freeze.
- Preserve all partial outputs and stop on mandatory failure. The proposal allows zero retries, historical checkpoint reads, additional GPU experiments or segmentation predictions.

The earlier targeted mask approval was consumed by the two-frame execution. This proposal requests a new reconstruction approval. [Protocol](../../../protocols/BEAR_PRACTICAL_GATE31_V2.md) · [Work and resource dictionaries](../../../protocols/BEAR_PRACTICAL_GATE31_V2.freeze.json)

The eight focused CPU tests passed, including the fixed signed-normal check in the pinned file-only numerical environment. The launcher passed shell syntax validation. Both generated trainers match the previous frozen hashes. Host verification checked the staged input bytes and role inventory, scientific sources, numeric initialization records, native cache bytes and timestamps, and the file-only runtime versions.

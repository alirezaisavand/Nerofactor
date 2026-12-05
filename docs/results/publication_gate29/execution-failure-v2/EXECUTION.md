# Gate 29 V2 · First-forward failure

**BLOCKED before the first optimizer update.** The single authorized batch ran on the frozen image through the independently persistent tmux launcher. It stopped after 17.02 seconds in the worker. Training and the host launcher recorded exit code 1, and container removal was verified. The eight training workers started and emitted their startup receipts. The training wrapper recorded no cleanup exceptions. The success-path native cleanup gate and the natural 1k lifecycle gate were not reached.

There were zero optimizer updates, validation calls, checkpoint loads, rays reaching the native renderer, or endpoint evaluations. No scientific verification, comparative geometry metrics or figures exist. The 98-file V2 manifest and failure receipts are preserved, and all 89 V1 files still match their manifest. [Failure evidence and execution manifest](failure-evidence.json) · [V1 failure evidence](../execution-failure-v1/EXECUTION.md)

## Native compatibility and localization

- All 19 cache files passed byte and nanosecond timestamp verification before native dispatch. The loaded nvdiffrast binary matched the accepted SHA-256, and the foreground texture witness had zero maximum error over its three points. After failure every cache hash still matched, including the Ninja log and dependency file. Only `build.ninja` had a newer timestamp with identical contents. There is no evidence of recompilation.
- The single-camera CPU preflight passed for cameras 14, 93 and 58. The first training batch passes all 122 pose rows into upstream `get_human_coordinate_poses` through `_process_ray_batch`. At `network/renderer.py:325`, `Y[:, 2] = -1.0` writes into a column of the zero-stride tensor created by expanding a single row. Torch 1.8.1+cu111 rejected the overlapping write. With one pose there is only one destination row, which explains why the existing witness missed the failure.
- A file-only CPU fixture used the saved calibration with the extracted, model-free camera method. The pristine method reproduced the error at 122 poses. A temporary source-equivalent variant filled the single axis row before expanding it. Its output matched the concatenated original per-camera outputs exactly on all 122 fitting poses, with exact agreement on the single validation pose. This CPU arithmetic check used Torch 2.4.0. It supplies no native qualification for a future adapter.

## Research decision

Keep official NeRO Stage I as the immediate publication priority. The smallest proposed compatibility change is an explicitly versioned adapter that initializes the axis row before broadcasting and extends the camera witness to the complete fitting pose batch. Authenticate the upstream source as before and keep camera arithmetic, sampling, losses and endpoint fixed. Bind a fresh source, freeze and output if the researcher approves that preparation. The V2 launch has ended and its approval was consumed.

Gate 22/23 remains the practical pipeline, the four Gate 25 cells remain valid, and Gate 27 C remains the leading future appearance candidate. Integrated SPD geometry remains blocked. V2 yielded no evidence for ranking Stage II, Bear or additional synthetic validation.

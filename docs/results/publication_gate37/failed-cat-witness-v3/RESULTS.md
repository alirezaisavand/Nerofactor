# Gate 37 V3 · Cat convention witness stopped at admission

**FIX AND PROCEED with the Cat RGB encoding correction under a fresh approval.** The approved V3 prediction-only launcher passed CPU preflight and completed both Cat forwards. Both view medians and the −X and −Y sign cohorts failed the frozen admission criteria. The saved Cat inputs contain only a white silhouette on black because the encoding quantized the archived RGB twice. The run therefore leaves the fixed full-model coordinate convention unadmitted. [Cat witness panels](cat-convention-witness.pdf) · [Frozen witness receipt](convention.json) · [Execution and analysis manifest](execution-manifest.json)

## Execution and work

| Item | Verified outcome |
| --- | --- |
| Execution source | `022f00d7956a8dcead568331cccc8866e00e5d2a` |
| V3 freeze SHA-256 | `5d0a3401d49db5ec9ffbea7ca613c7b008e30993a9700a2d0f221bf28f1c6ab0` |
| Authorization SHA-256 | `66214c03d7479675671a814552e12ff991b2b28a750c5100cbbd73d14b1d9d76` |
| Worker | A100 80 GB PCIe GPU 0. Persistent tmux session `gate37-target-v3-c9d0330c`. Worker and launcher each exited 1 at the convention gate |
| Time | 12.47 s prediction-phase wall time. Model load 7.896 s. Cat 0 and Cat 58 forwards 1.268 s and 0.880 s |
| Memory | Peak PyTorch allocation 8.919 GiB and peak reservation 10.180 GiB. GNU time peak host RSS 5,026,132 KiB |
| Work | Two Cat forwards, zero Bear forwards, zero geometry/material updates, zero historical checkpoint reads, zero independent reference renders and zero retries |
| Evidence | 320,616 bytes in the original output. The tmux session exited and GPU 0 returned to 1 MiB with no compute process |

The original output remains at `/home/isavand/paper/evidence/bear-normal-gate37-targets-v3-c9d0330ce3ca4dfe903fe5c00b53621d`. The file-only audit checked the authorization, freeze, raw arrays, PNG bytes, call order and frozen per-view and cohort numbers. It also reauthenticated the ten Gate 36 reuse inputs. No 86-view pack or target-seal SHA-256 exists. The figure for Bear cameras 21 and 44 shows archived Gate 36 predictions for context. [Targeted telemetry](inference-timings.jsonl) · [Wall and host memory receipt](predict-time.txt) · [Archived Bear context](bear-gate36-context.jpg)

## Frozen convention observations

| Cat camera | Eligible and scored | Signed median | p90 | p95 | >45° | >90° | Median gate ≤35° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 4,140 / 4,140 | 51.43° | 79.48° | 80.33° | 2,684 | 9 | Fail |
| 58 | 4,004 / 4,004 | 36.44° | 57.70° | 59.12° | 1,451 | 1 | Fail |

| Frozen optical axis cohort | Count | Sign agreements | Fraction | Gate ≥65% |
| --- | ---: | ---: | ---: | --- |
| +X | 412 | 412 | 1.000 | Pass |
| −X | 1,064 | 0 | 0.000 | Fail |
| +Y | 1,073 | 1,073 | 1.000 | Pass |
| −Y | 2,354 | 0 | 0.000 | Fail |
| −Z | 7,093 | 7,093 | 1.000 | Pass |

The counts refer to the two-pixel-eroded reference support and the frozen absolute axis component threshold of .5. Every eligible pixel had a valid model vector. The saved vectors and maps use the original prediction channels and the original fixed conversion, respectively. The per-axis pattern reflects nearly uniform positive optical X and Y and negative optical Z predictions over both silhouettes. The run did not test alternate signs. [Raw Cat 0](convention-cat-0.npz) · [Raw Cat 58](convention-cat-58.npz) · [Reference normals, score masks and signed error maps](cat-signed-witness-maps.npz)

## File-only cause and next step

The archived Cat reference has nonzero linear RGB at all 5,033 foreground pixels in camera 0 and all 4,861 in camera 58. Its maximum linear channels are .12640 and .12806, within the original unit domain. The pinned `linear_to_srgb` helper already applies the transfer, rounds and returns `uint8`. Applying it once yields 1,341 and 1,281 distinct foreground RGB triplets, respectively. The V3 caller then clipped those bytes to [0,1] and multiplied again by 255. That exact operation reproduces every saved RGB pixel. Each submitted foreground became [255,255,255] and each background became [0,0,0]. The clipping count in the receipt measures the original linear range and misses this second operation in the byte domain. [Cat witness encoding](../../../../experiments/bear_normal_gate37_targets.py) · [Quantized encoder](../../../../benchmarks/bell_e11.py) · [RGB reproduction and quantiles](execution-manifest.json)

The frozen gate correctly rejected these outputs. The loss of within-object shading makes the incorrect normal fields inconclusive as a coordinate-convention witness. Preserve both V3 predictions and the exact input PNGs. The smallest next correction is to pass the existing encoder's bytes directly to the model and add a CPU path test that verifies the Cat input bytes retain the archived RGB variation. A new authorization and fresh output would be required to run the same two Cat cases after that correction. Keep the fixed signs, thresholds and conditional Bear sequence, with geometry behind an admitted target seal. No further execution was started.

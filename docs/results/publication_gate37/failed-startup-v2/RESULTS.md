# Gate 37 V2 · Prediction batch stopped during model import

**FIX AND PROCEED with a phase-specific import-path correction and a fresh approval.** The CPU raster and input preflight passed. The one authorized GPU worker exited before weight loading or either Cat witness. The frozen convention remains unevaluated. No Bear guides or target seal were created, so geometry authorization remains blocked. [Execution manifest](execution-manifest.json) · [Native traceback](predict-console.txt.gz)

## Execution and work

| Item | Verified outcome |
| --- | --- |
| Source | `8140559c7feeebbaf134c159894f4d97282cebe0` |
| Freeze SHA-256 | `ed7147a9caff6ab44dba6c22facd45561ac68ef531fb0ff5870f342723b69b30` |
| Authorization SHA-256 | `90f00006b04235eec64609c6a53a44f39ae251544bc8a34210cdaf20a383d2fb` |
| Launcher | Persistent tmux session `gate37-target-v2-3e7458e1`. Both exit records are 1. The session exited and GPU 0 returned to 1 MiB with no compute process |
| Time | 2.30 s prediction-worker wall time, including 0.368 s in the failed model setup |
| Memory | PyTorch peak allocated and reserved memory both 0 bytes. GNU time reported peak host RSS of 839,752 KiB |
| Work | 0 Cat forwards, 0 Bear forwards, 0 new weight reads, 0 historical checkpoint reads, 0 geometry or material updates and 0 independent renders |
| Evidence | Original output and authorization preserved under the approved V2 paths. There was one launch and zero retries |

The tracked launcher reached the GPU worker only after checking the frozen inputs and all Bear fitting raster headers. The failure happened before the loop saved a Cat input image or loaded either model checkpoint. Cat per-view signed errors and axis-cohort agreement are unavailable. The 86-camera target inventory, per-image inference latency, packed-array identity and target-seal SHA-256 are likewise unavailable. The ten existing Gate 36 exports remain authenticated reuse inputs. This run provides no new Cat or Bear panels. [Frozen raster validation](../raster-v2-validation/validation.json) · [Host timing](predict-time.txt) · [Setup timing](inference-timings.jsonl)

## Cause and remaining boundary

Gate 37 filters `/usr/local/anaconda3/lib/python3.11/site-packages` from every process importing its entry point. The filter was derived from Gate 36's CPU Open3D recovery. In the staged StableNormal inference environment, Transformers 4.36.1 obtains required `regex` 2022.7.9 metadata from that inherited path. The global filter hid that metadata and the import of `StableNormalPipeline` ended with `PackageNotFoundError`. The setup stopped at the import boundary before model construction. [Gate 37 import boundary](../../../../experiments/bear_normal_gate37.py) · [StableNormal factory](../../../../experiments/stablenormal_gate36_native.py)

A CPU-only diagnosis used the pinned staged interpreter with the GPU hidden. The original Gate 36 package path located `regex` and imported Transformers' `CLIPImageProcessor` successfully. Importing the approved Gate 37 entry removed that path and made the same dependency metadata unavailable. The diagnosis loaded no model and executed no scientific workload. [CPU import diagnosis](cpu-import-diagnosis.txt)

The smallest next correction is to scope the Anaconda-path exclusion to the host Open3D verifier and preserve the already validated Gate 36 dependency path for the prediction worker. Verify both actual import boundaries on CPU before freezing a new output and execution identity. Keep the V2 raster correction, fixed axis signs and thresholds, two Cat calls and conditional 76 Bear calls. The present failure carries no evidence about the Cat convention or the scientific merit of normal guidance. No repair or further execution was initiated under this authorization.

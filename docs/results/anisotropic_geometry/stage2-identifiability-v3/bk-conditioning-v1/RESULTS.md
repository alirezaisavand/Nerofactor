# Sphere B-K conditioning V1 results

The fixed-field escape diagnostic passed. The B-P worker stopped before trainer construction. The startup failure consumed the V1 authorization. There were zero optimizer updates, checkpoint reads, held evaluations and retries.

## Fixed-field escape

Both proposals used the same signed physical-width slope on the archived 4k field, across 32 camera-5 observations. The pre-bound scalar Adam step had a maximum physical displacement of 3.85e-11. The signed physical step moved inward by the frozen .01 cap.

| Proposal | Pooled independent Charbonnier | Independent change | Native paired change, 95% interval |
|---|---:|---:|---:|
| Archived baseline | .035414592 | — | — |
| Pre-bound step | .035414592 | −9.23e-14 | 0 [0, 0] |
| Physical step | .035194410 | −.000220182 | −.000070572 [−.000198525, +.000057380] |

The physical step reduced independent loss relative to both comparators under all four coarse/fine scramble witnesses. Its smallest pooled improvement over the pre-bound step was .000208388. The native upper interval bound of +.000057380 was below the frozen +.000632456 nonharm margin. The native interval includes zero, so the experiment resolves independent improvement and passes the native nonharm gate. The measured native RGB loss is unchanged for the pre-bound step.

The escape worker took 13.58 s on A100 GPU 0. It used 48,234,496 independent visibility and illumination direction slots and 1,024 native shader calls with 50,331,648 native shadow slots. File-only replay authenticated the captured integration and tape comparisons. The new integral passed every component convergence gate, with maximum absolute difference .00025927 and maximum component relative L2 .00056928.

The result supports the local conditioning mechanism: a useful inward displacement is available on the saturated field and the tested pre-bound update cannot reach it. The field intervention leaves the usefulness of the proposed spectral penalty during training unresolved.

## B-P startup stop

The escape reference and admission stages exited 0. The B-P worker exited 1 with `TypeError: execute() missing 1 required keyword-only argument: 'replay'`. Creating the rebound entry point with `FunctionType` preserved its code and globals but omitted its keyword-only defaults. The exception occurred at invocation, before the inherited training body ran. The B-P output directory is empty, and cleanup recorded that both containers were absent. The overall launcher exited 1.

A continuation can reuse the verified escape result under its original provenance. The narrow repair is to supply `replay=False` explicitly at the rebound entry point and exercise that actual call with a focused CPU fixture. A fresh training-and-held freeze and authorization are required. The B-K baseline and V1 evidence remain intact.

[Escape figure](escape-step.png) · [Per-point and pooled verification](escape-verification.json) · [Execution manifest](execution-manifest.json) · [Native startup traceback](B-P-console.txt)

# Sphere scalar NeRO baseline V1 preparation checks

CPU-only preparation, conducted with CUDA hidden. No checkpoint was deserialized. The read-window test used an in-memory stand-in loader and a small byte fixture.

| Check | Evidence |
|---|---|
| Owned reads | The launcher's actual guard admitted the one-read training window and the three-read extraction windows and rejected extra reads. |
| Actual NeRO call sites | Ran the original shuffle and slice methods with the installed observation hooks and a CPU stand-in for rendering. The captured permutation and ray/RNG records had the expected order and size. The official initial stability loss ran under its observer. |
| Geometry scoring | One analytic triangle pair checked closest hits, a miss, a .125-unit depth displacement and an opposite winding. Empty candidate support and F-score arithmetic were checked. |
| Source binding | Generated Gate 29-derived trainer and native entry compiled. The final 196-ray validation chunk passed the accounting fixture. |
| Sealed inputs and host admission | Recomputed both sealed RGB/calibration inventories, original NeRO source and cache identities and cache modification times, and checked output freshness. |
| Staging | Ran Gate 29's actual copy routine in a temporary directory. The restricted worker inventory exactly matched the frozen program files, freeze and marker. |
| Launcher | Bash syntax passed. The launcher stages two isolated RGB roots and gates extraction on the file-only paired training check. |

Validation command on the admitted host was `CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /home/isavand/farima/bin/python3 tests/test_sphere_nero_baseline.py`. Native GPU compatibility, the natural 1k lifecycle and end-to-end geometry results are pending approved execution.

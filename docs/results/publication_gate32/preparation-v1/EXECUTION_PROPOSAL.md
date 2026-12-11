# Gate 32 · Bear-only execution proposal

**Ready for exact authorization.** One ordered six-history Bear run using the admitted Gate 31 acquisition. Sphere is conditional on a separately authenticated quantitative reference and reliable mask semantics. [Readiness and evidence](READINESS.md) · [Protocol](../../../protocols/BEAR_INITIALIZATION_GATE32_V1.md)

| Binding | Proposed value |
| --- | --- |
| Source commit | Exact clean commit containing the freeze, identified in the delivery |
| Protocol | `bear-initialization-gate32-v1` |
| Freeze | `docs/protocols/BEAR_INITIALIZATION_GATE32_V1.freeze.json` |
| Freeze SHA-256 | `6fc070c9bccf4a1a31166d23b348852a47e306f57d5a1fa331165f7ddbb9db8a` |
| Image | `sha256:40024bfedce45251e359d6af63f26bf5a497136d2916d8b06046cc09b5f45331` |
| Geometry source | `79252178e65914ad1acbc14790b1514f276bfea0` |
| Output | `/home/isavand/paper/evidence/bear-initialization-gate32-v1-d2d9fee7135641bba3b0d8da222cc7ef` |
| Ordered arms | `m03-s3`, `m03-s1`, `m01-s3`, `m01-s1`, `m10-s3`, `m10-s1` |
| Launcher | `experiments/run_bear_initialization_gate32.sh` |

The frozen workload totals 6,000 updates, 3,072,000 fitting rays, 491,520,000 final fitting sample slots, 294,912 native validation rays and 47,185,920 final validation sample slots. It includes six own-file CPU checkpoint roundtrips at 1k, at most 384 diagnostic term reverse sweeps, 9,437,184 coarse-grid point evaluations, 4,608 fitting panel rays, 737,280 fitting panel slots and 36 coarse extraction slots. File-only scoring then covers the frozen scan masks and calibrated raster positions. Keep the full work and resource dictionaries unchanged. The total host watchdog is 19,000 seconds with the frozen 30-second kill grace.

Upon explicit approval, create the exact JSON with `experiments.bear_initialization_gate32.authorization(f, commit, freeze_sha256)`. Supply it via `BEAR_GATE32_AUTH` to the tracked launcher in the independently persistent tmux lifecycle. Require six fresh arm directories plus the frozen file-only analysis and cleanup receipts. Preserve partial evidence and stop on any mandatory failure. The continuation state is archived for reproducibility, and the proposed workload has zero historical checkpoint loads, material updates, independent rendering, retries or training beyond 1k.

The five focused CPU tests passed. The tests exercised the real legacy stability reduction, exact schedule boundary, an observer-on/observer-off Adam fixture, undefined gradients, no-surface handling, scan region partition and mount inspection. The file-only admission also passed against the sealed Bear inputs, native source staging and frozen CPU runtime. The host closest-intersection and trajectory plotting checks used synthetic fixtures. Native performance, parity and resource compliance remain execution gates.

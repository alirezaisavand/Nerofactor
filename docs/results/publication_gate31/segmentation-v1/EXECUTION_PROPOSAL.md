# Gate 31 segmentation authorization proposal

Approve one inference batch at the exact committed source and [freeze digest](../../../protocols/MULTIVIEW_SEGMENTATION_GATE31_V1.freeze.json), against its fresh `output` directory. The frozen case order is Bear, Bell, Donut, Cat and Sphere. The model source and weight identities are recorded in the freeze. The two public weights-only reads use the same SAM 2.1 Hiera Large file.

The envelope is 108 still predictions, 27 independent video states, 211 input frames and 211 returned frame masks across directed traversals, and 49 anchor prompt calls. The 27 unique prompted frames are fixed before scoring. Four CPUs, A100 GPU 0 with a .35 CUDA allocator fraction, 32 GiB peak RSS ceiling, 4 GiB owned output cap and a 5,400-second watchdog with 30-second kill grace apply. The inference branch receives 108 frozen fitting RGB and five ordered case files, independently from scoring-only references. There are no corrections, optimizer updates or historical research checkpoint reads.

After approval, serialize `tools.gate31_segmentation_batch.authorization(freeze, commit, freeze_sha256)` to a fresh JSON file. Set `GATE31_SEGMENTATION_AUTH` to its absolute path and run `tools/run_gate31_segmentation.sh` from an independently persistent tmux shell. Preserve the exit code, console and sealed file identities. Run file-only scoring in the existing Python environment with SciPy, supplying a fresh result path and the separately completed Bear annotation folder if available.

The research decision remains independent mask admission. Even successful inference leaves Bear geometry blocked until the fixed per-view accuracy criteria and full-inventory review support the selected policy.

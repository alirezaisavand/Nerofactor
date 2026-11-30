# Research backlog after the interrupted Gate 13 Oracle history

The saved 0/2k/4k/6k states show what happened during part of one Oracle
history. Convergence, the fixed 10k comparison and geometry-induced material
compensation remain open. [Gate 13 v2 report](results/publication_gate13/timeout-v2/RESULTS.md).

- Held-out linear RGB RMSE reached .00110 at 6k while median relative Q error
  was .471. A close original-light image fit can coexist with substantial
  physical material error on oracle geometry.
- Joint width recovery was nonmonotonic. Held major-width MAE moved from
  .030 at 2k to .103 at 4k and .091 at 6k. Minor-width MAE fell over these
  states, and the major-width signed bias switched from positive to negative.
  The held Q tail also worsened from 4k to 6k as its median improved.
- Predictions crossed the weak-anisotropy eligibility boundary during training.
  At 0 and 4k no observations were angle-eligible. At 2k and 6k, 18,968 of
  19,516 held observations were eligible. All-state angle comparisons therefore
  have empty common support.
- Diffuse and specular residuals partially canceled at 6k. The implied residual
  cosine was −.698 on fitting observations and −.585 on held observations.
  Keep component errors alongside total RGB in the final comparison.
- Weak photometric cues and the interaction with material priors are candidates
  for the remaining ambiguity. The sampled photo–material gradient cosine
  changed sign, and the material gradient norm was about 9–14% of the photo
  norm at the 2k, 4k and 6k probes. Those local measurements do not identify a
  causal effect of the prior or establish irreducible ambiguity.
- The original Charbonnier floor is `sqrt(.001)`. Plot loss above this floor
  and independently scored linear RGB RMSE alongside the raw training loss.
  A shallow raw loss trajectory can reflect the floor while physical estimates
  still evolve.

Complete the fresh fixed 10k Oracle and O1 pair and verify both arms before
freezing the planned four-condition unseen-light comparison. Keep the same
two geometry conditions with true and recovered material on each under the
preselected light. [Prospective relighting protocol](protocols/BELL_GATE13_RELIGHTING_PROSPECTIVE.md).

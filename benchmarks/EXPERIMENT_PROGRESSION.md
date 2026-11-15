# Experiment progression for review

This branch is a retrospective, dependency-ordered split of `e2b7adb`
(`latest`). It is intended to make the existing course-project work easier
to review and assess. It does not represent the original development
chronology, introduce new measurements, or claim grades were awarded.
The original published branch is preserved. Commit dates are the actual
split dates; none are backdated.

| Stage | Commit | Scope |
|---|---|---|
| 1 | `ac3586f` | setup: make pretrained Wall assets and models portable |
| 2 | `7526826` | experiment: expose feedback cadence and add a CPU control demo |
| 3 | `f125da4` | perf: cache observation features with an equivalence experiment |
| 4 | `f4b03b3` | experiment: add structured planners and analytic diagnostics |
| 5 | `1269bd6` | experiment: define the pretrained Wall runner and held-out protocol |
| 6 | `e2a6276` | results: retain negative optimizer findings and measured cache savings |
| 7 | `cc61584` | results: separate the fresh paired feedback experiment |
| 8 | This commit | Review guide and top-level documentation |

## Suggested assessment sequence

1. Inspect portability and asset verification before loading the checkpoint.
2. Run the analytic feedback example at gains 1.0 and 0.7. Explain why
   frequent feedback can still fail with a terminal-only cost.
3. Run `python -m examples.cache_observation` and check rollout, gradient,
   tensor, and action equivalence. Distinguish encoder work from total runtime.
4. Inspect move blocking, the quadratic prox, and the analytic diagnostic.
   Explain changed sampling priors and local optimization limits.
5. Read the Wall protocol before the saved outcomes. Identify pilot goals,
   held-out seeds, equal physical-action caps, and unequal compute budgets.
6. Review all optimizer cases, including regressions, and the paired caching
   measurements. An illustrative rescued episode is not an aggregate result.
7. Review the fresh feedback set separately. Compare success, distance,
   executed chunks, and total planning time; check the matched stopping metric.
8. Use the main benchmark README for commands and limitations.

## Provenance and validation

Stages 1-7 reconstruct the tracked experiment files from `e2b7adb`; the final
tracked tree is identical apart from this guide. Temporary README snapshots
make intermediate commits understandable and are replaced by the original
final documentation. Stage 6 omits feedback cases until stage 7.

Every staged Python file is parsed and staged JSON is decoded before its
commit; staged patches are checked for whitespace errors. A final validation
checks protocol seeds and recomputes summary counts, distances, timings, and
paired wins/losses from versioned per-case records. The final tree is compared
with the source commit. Runtime/GPU experiments are not rerun during this
history reorganization. The previous temporary benchmark environment no
longer exists; the available environment lacks several required dependencies.
Install the documented dependencies before running the assessment commands.

Large raw action trajectories and videos under `demo_outputs/` are ignored;
versioned metrics support aggregate checks but cannot independently repeat
the original all-action/path equivalence assertion. Equal-total-compute,
multiple checkpoints, and broader tasks remain unreported experiments.

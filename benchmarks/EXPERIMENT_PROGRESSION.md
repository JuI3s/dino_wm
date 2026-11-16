# Experiment progression and assessment guide

This branch presents the course project in dependency order, with separate
commits for implementation, protocols, measurements, and reporting. Each
checkpoint below gives a reviewer concrete evidence to assess.

## Commit sequence

| Stage | Commit | Contribution | Review focus |
| --- | --- | --- | --- |
| 1 | `ac3586f` | Portable pretrained Wall setup and verified assets | Load the released checkpoint without changing its weights |
| 2 | `7526826` | Feedback cadence and CPU control demonstration | Separate observation frequency from optimization work |
| 3 | `f125da4` | Observation-feature caching | Preserve predictions, gradients, and selected actions |
| 4 | `f4b03b3` | Move blocking, proximal refinement, analytic diagnostics | Explain the changed action space and optimization objective |
| 5 | `1269bd6` | Pretrained Wall runner and fixed evaluation protocol | Check seeds, action limits, and timing boundaries |
| 6 | `e2a6276` | Optimizer and caching measurements | Retain failures and regressions alongside improvements |
| 7 | `cc61584` | Separate fresh-goal feedback evaluation | Compare paired outcomes and total planning time |
| 8 | `a9fd22e` | Original review guide | Document the retrospective split and original evidence |
| 9 | `d272edd` | Numerical report figures | Derive figures from versioned measurements |
| 10 | `6cc58c2` | Column-sized figures | Make results readable in the academic report |
| 11 | `9e94ac8` | Lookahead sweep and saved protocol | Hold feedback fixed while changing prediction horizon |
| 12 | `ec40bee` | Complete 80-run lookahead results | Relate success to measured planning time on 20 paired goals |
| 13 | `37b627f` | Portable audits, dependency pins, isolated plot output | Recompute evidence without overwriting recorded results |
| 14 | `0bfb61d` | PDF, LaTeX source, assets, and report build | Rebuild the report from this checkout |
| 15 | `891fdc4` | Updated overview and assessment checkpoints | Connect each claim to its experiment and reproduction command |
| 16 | `efdc8eb` | Fixed decision-time experiment and CEM deadline tests | Separate the time allowance from horizon length and verify stopping behavior |
| 17 | `5ea087e` | Budget audits and optimization diagnostics | Check actual time usage, every CEM round, and paired first-decision costs |
| 18 | `0370cd4` | Complete 180-episode equal-budget results | Recover success counts, model-cost improvement, unused time, and all overruns |
| 19 | `9479620` | Equal-budget Results section and updated reproduction guide | Rebuild the seven-page report and connect every new figure to measured records |
| 20 | `95d61e6` | Fixed prediction/search protocol, simulator backend, and alignment tests | Verify original CEM updates, simulator transitions, and refreshed prediction indexing |
| 21 | `c05abdd` | Returned-plan audits and diagnostic plots | Distinguish predicted goal cost, realized goal cost, and prediction error |
| 22 | `36a7191` | All 240 primary diagnostic outcomes and three measured figures | Recover paired effects, retained failures, and exploratory uncertainty intervals |
| 23 | Current report commit | Diagnostic Results sections and updated reproducibility guide | Rebuild the nine-page report and distinguish single-plan evidence from MPC conclusions |

Inspect any stage with `git show --stat <commit>` and `git show <commit>`.
The commands below run from the current branch, which contains all dependencies.
The [reproduction guide](REPRODUCING.md) gives environment setup and full runs.

## Assessment checkpoints

| Checkpoint | Evidence to reproduce | What the reviewer should be able to establish |
| --- | --- | --- |
| A. Controller basics | `python -m examples.feedback --gain 1.0` and `--gain 0.7` | Explain why frequent replanning can behave poorly with a terminal-only objective, even on analytic dynamics |
| B. Caching correctness | `python -m examples.cache_observation` | Obtain PASS in both concatenation modes; explain why reducing encoded frames from 2,002 to four does not imply the same total-runtime speedup |
| C. Experimental controls | Read `results/wall_protocol.json`, `wall_feedback_protocol.json`, and `lookahead_protocol.json` before outcomes | Identify separate goal sets, fixed checkpoint, common 75-action limit, and which compute costs differ |
| D. Optimizer comparison | Audit `wall_runs.json` and `wall_summary.json` | Recover 14/20, 12/20, and 11/20 successes for CEM, move blocking, and CEM + proximal; include paired regressions |
| E. Feedback and efficiency | Audit feedback and caching summaries | Recover 11/20 versus 16/20 successes and the 17.0% caching time reduction; distinguish total episode time from per-plan time |
| F. Lookahead and compute | Audit all 80 records in `lookahead_runs.json` | Recover 7/20, 14/20, 19/20, and 17/20 successes; explain the 25-to-40-action tradeoff without claiming a proven failure mechanism |
| G. Equal planning-time allowances | Audit all 180 budgeted episodes and run the CEM budget tests | Recover the 10/20, 13/20, 13/20 plateau for 25-action lookahead; distinguish nominal allowance, actual usage, and total episode time |
| H. Prediction and search | Audit `planning_diagnostics_runs.json` and run the diagnostic tests | Recover accumulated error and search gains while preserving uncertainty about the closed-loop downturn |
| I. Reproducibility and presentation | Run the audit, regenerate figures into a separate directory, and build the PDF | Obtain matching summary values and a readable report with figures in the corresponding Results subsections |

A short review session can run:

```bash
python3 -m benchmarks.validate_results
python -m examples.cache_observation
python -m benchmarks.plot_report --column --output-dir demo_outputs/review/figures
python -m benchmarks.plot_lookahead --output-dir demo_outputs/review/figures
python -m benchmarks.plot_compute_budget --output-dir demo_outputs/review/figures
python -m benchmarks.plot_planning_diagnostics --output-dir demo_outputs/review/figures
make -C report
```

The validator uses only Python. Plotting, CPU examples, and LaTeX have separate
requirements explained in [REPRODUCING.md](REPRODUCING.md) and
[the report build guide](../report/README.md). Results of the checks actually
performed are recorded in [VALIDATION.md](VALIDATION.md).

## Provenance

Stages 1–7 are a retrospective split of the original `e2b7adb` project snapshot.
They reconstruct its experiment code and saved measurements in review order;
they do not claim that those experiments were originally developed in this
commit sequence. README snapshots changed as the staged explanation evolved.
Commit dates are the actual commit dates, and the original branch is preserved.

The later lookahead and equal-budget studies contain new measured episodes.
Each protocol was saved at launch, before evaluation, and each completed
episode was saved immediately. Setup, analysis, and results are separate
commits with no backdating. The lookahead sweep pairs four horizons on 20
goals. The equal-budget sweep pairs three horizons and three time allowances
on a separate 20-goal set. Both receive feedback every five physical actions
and rotate setting order by goal.

## Scope of the evidence

- The earlier pretrained comparisons retain per-case metrics but omit large
  raw paths and videos. Their summary values can be audited from this checkout.
  Rechecking the historical all-action cache equivalence and intermediate
  feedback stopping metric requires the original raw runs or a new run.
- The lookahead and equal-budget comparisons include every action and position,
  per-call times, protocols, summaries, and software manifests. These records support
  the full trajectory consistency audit in `benchmarks.validate_results`.
- The report rebuilds from its versioned vector figures. Nine numerical figures
  can also be regenerated from the saved JSON. The two-example proximal
  trajectory figure is an archived asset from the original simulator videos.
- Timing varies across hardware and runtime conditions. Earlier measurements
  and the new lookahead sweep used different software environments; compare
  timings within each experiment.
- Model error, fixed candidate count, and the terminal-only objective are
  possible explanations for the long-horizon downturn. The 20-goal sweep does
  not isolate their contributions. More optimizer seeds and targeted ablations
  would be needed to establish the cause.

The equal-budget protocol was committed before its evaluation began. It uses
20 new goals and rotates nine horizon/budget settings. Its source hashes and
per-round traces make the stopping policy auditable. A hardware-dependent
time allowance can produce different round counts on a new run, even with
the same random seeds.

The prediction/search setup was committed before the full 20-goal evaluation.
All 240 primary outcomes completed with matching source hashes. Complete
records include 320 returned CEM plans (including additional restarts) and 20
random sequences. The analyzer checks saved-data consistency; replaying feature
predictions requires the checkpoint. No settings were chosen from intermediate
evaluation outcomes. The setup, analysis, results, and final report are separate
commits. This study executes complete plans without feedback, so its success
counts cannot be interpreted as closed-loop MPC performance.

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
| 15 | This documentation commit | Updated overview and assessment checkpoints | Connect each claim to its experiment and reproduction command |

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
| G. Reproducibility and presentation | Run the audit, regenerate figures into a separate directory, and build the PDF | Obtain matching summary values and a readable report with figures in the corresponding Results subsections |

A short review session can run:

```bash
python3 -m benchmarks.validate_results
python -m examples.cache_observation
python -m benchmarks.plot_report --column --output-dir demo_outputs/review/figures
python -m benchmarks.plot_lookahead --output-dir demo_outputs/review/figures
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

The later lookahead study contains new measured episodes. Its protocol file
was written when the sweep launched, before evaluation. Each completed episode
was saved immediately. The setup and completed results were committed
separately, with no backdating. All four horizons use the same 20 goals and
feedback every five physical actions; their execution order rotates by goal.

## Scope of the evidence

- The earlier pretrained comparisons retain per-case metrics but omit large
  raw paths and videos. Their summary values can be audited from this checkout.
  Rechecking the historical all-action cache equivalence and intermediate
  feedback stopping metric requires the original raw runs or a new run.
- The lookahead comparison includes every action and position, per-call times,
  protocol, summary, and software manifest. It supports the full trajectory
  consistency audit in `benchmarks.validate_results`.
- The report rebuilds from its versioned vector figures. Four numerical figures
  can also be regenerated from the saved JSON. The two-example proximal
  trajectory figure is an archived asset from the original simulator videos.
- Timing varies across hardware and runtime conditions. Earlier measurements
  and the new lookahead sweep used different software environments; compare
  timings within each experiment.
- Model error, fixed candidate count, and the terminal-only objective are
  possible explanations for the long-horizon downturn. The 20-goal sweep does
  not isolate their contributions. More optimizer seeds and targeted ablations
  would be needed to establish the cause.

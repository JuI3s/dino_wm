# Pretrained Wall control experiments

[Reproduction commands](REPRODUCING.md) · [Assessment stages](EXPERIMENT_PROGRESSION.md) ·
[Validation record](VALIDATION.md) · [Course report](../report/dino_wm_course_project.pdf)

The runnable experiment is `wall_control.py`. It uses the authors' **epoch-65
Wall checkpoint**, frozen DINOv2 ViT-S/14, original Wall simulator, original
data normalization, and original success threshold (state distance < 4.5).
There is no training. `planner_smoke.py` is the earlier analytic toy benchmark.

## What this adds to the paper

DINO-WM already uses MPC. Section 3.2 and Appendix A.5.1 describe optimizing
an action sequence with CEM, executing its first k actions, and replanning from
the next observation. Appendix A.5.3 already compares open-loop planning with
MPC. Our execution-interval experiment is a parameter ablation within their MPC
framework, not the introduction of MPC or a new control algorithm.

In the local base revision `0a9492fa`, `conf/plan_wall.yaml` sets both horizon
and execution interval to 5 model chunks. The original `plan.py` also overwrites
the execution interval with `goal_H`; this branch removes that override. The
planner itself already supports shorter execution intervals and shifted warm
starts. The paper describes k generically; the local configuration alone does
not establish which k was used for every reported paper experiment.

Labels such as CEM, move-blocked CEM, and CEM + proximal below name the inner
optimizer: all three use an outer MPC loop. The measured 55% to 80% change
compares two MPC execution intervals at our smaller inference budget and is
not an improvement over the paper's reported 96% Wall success rate.

## Demonstrated gains

**More frequent MPC feedback:** on 20 fresh paired goals (seeds 20001–21882),
executing one model chunk before replanning improves success by 25 percentage
points, at about 3.2x the total planning time:

| Execution interval | Success | Mean final distance | Mean total planning time | Mean executed chunks |
|---|---:|---:|---:|---:|
| 5 chunks | 11/20 (55%) | 9.52 | 5.58 s | 12.75 |
| 1 chunk | 16/20 (80%) | 6.38 | 17.83 s | 8.15 |

Five failures are recovered, with no lost successes in these 20 cases. Both
controllers have the same 75-physical-action limit and 32x4 CEM budget per solve.
The improvement also holds when success is checked at every model-chunk boundary
for **both** trajectories, so it is not just more frequent stopping checks.
These are observed small-sample results, not proof of a general advantage or
an equal-compute comparison. Settings were fixed after the five-case pilot,
which improved from 4/5 to 5/5; the fresh goals were selected before evaluation.
See `results/wall_feedback_protocol.json`, `results/wall_feedback_summary.json`,
and `results/wall_feedback.png`.

**Observation caching:** **2.618 s to 2.172 s per plan (17.0% less time)** on
8 paired goals, with both execution orders tested. Every recorded action and
simulator path is identical between the two implementations. Both controllers
in the feedback comparison already use caching.

## Other classical control results

On a separate set of 20 held-out goals (seeds 1001–2882), with the fixed small
inference budget below and feedback every five chunks:

| Controller | Success | Mean final distance | Mean total planning time per episode |
|---|---:|---:|---:|
| CEM | 14/20 | 7.31 | 4.68 s |
| Move-blocked CEM | 12/20 | 7.16 | 5.39 s |
| CEM + proximal | 11/20 | 10.06 | 4.59 s |

There is **no overall success-rate improvement** from the classical variants
in this experiment. Move blocking rescues 2 CEM failures but loses 4 CEM successes;
the hybrid rescues 1 and loses 4. The slightly smaller mean error from move
blocking is not evidence of general superiority. Plain gradient shooting failed
all 5 pilot cases; proximal shooting from zero failed both initial pilot cases.

Exact paired caching results, all per-case metrics, and the optimizer comparison
figure are in
[`results/wall_summary.json`](results/wall_summary.json),
[`results/wall_runs.json`](results/wall_runs.json), and
[`results/wall_results.png`](results/wall_results.png).

## Run it

```bash
python -m pip install -r benchmarks/lookahead_requirements.txt
export PYTORCH_ENABLE_MPS_FALLBACK=1
python -m benchmarks.fetch_wall
# One real failure recovered by frequent feedback, suitable for a live demo:
python -m benchmarks.wall_control --methods cem mpc1 --episodes 1 \
  --offset 20792 --output demo_outputs/wall_live_demo
# Reproduce the full feedback experiment:
python -m benchmarks.wall_control --methods cem mpc1 --episodes 20 \
  --offset 20000 --grad-steps 10 --max-chunks 15 \
  --output demo_outputs/wall_feedback
# Reproduce the separate optimizer comparison:
python -m benchmarks.wall_control --methods cem blocked_cem hybrid \
  --episodes 20 --offset 1000 --grad-steps 10 --max-chunks 15 \
  --output demo_outputs/wall_holdout
```

The pinned setup above uses the runtime of the new lookahead experiment.
Earlier saved measurements used a different environment, recorded in
`results/wall_environment.txt`. Use `--device mps` on Apple Silicon macOS,
or `--device cpu` for a CPU run. Hardware and software changes can affect
outcomes and timings. Assets (about 2.7 GB of downloads) are cached under
ignored `demo_outputs/assets`; downloads are checked with SHA-256. The
[reproduction guide](REPRODUCING.md) explains reusing assets, saving new runs,
and regenerating figures without overwriting the committed evidence.

## What changes between controllers

- **CEM:** repository optimizer, terminal visual + proprioceptive latent MSE,
  32 candidates x 4 updates, 8 elites. Observation caching is enabled.
- **MPC1:** the same CEM plan, but execute one chunk and replan with new
  observations and the shifted previous plan as the initial mean. Each solve
  has the same budget; total planning work per episode increases.
- **Move-blocked CEM:** same optimizer and cost; one physical command is repeated
  across each 5-action chunk. This reduces the search from 50 to 10 variables.
  Each physical action keeps marginal sampling standard deviation 1; correlation
  changes the distribution of total displacement. It is a different search prior.
- **Gradient:** differentiable shooting from zero (then shifted warm starts),
  with backtracking and no action regularizer. Explored in the pilot.
- **Proximal:** the gradient controller with quadratic action effort and
  first-difference smoothness penalties. Explored in the initial pilot.
- **Hybrid:** 32 candidates x 2 CEM updates, then 10 proximal-gradient iterations.
  CEM finds an initial route; local optimization refines its controls. The exact
  quadratic prox solves `(I + eta*(effort*I + smooth*D.T*D))*u_next = u-eta*grad`.
  Backtracking rejects increases in the combined objective. Effort=.001,
  smooth=.01, initial step size=10. No convexity/global-optimality claim for
  the learned goal cost.

The original comparisons use horizon 5; the first executes 5 model chunks before feedback,
while MPC1 executes 1. All allow at most 15 chunks (75 physical actions).
They see the same image/proprioceptive inputs;
there is no privileged collision geometry in their costs. The runner steps the
real simulator incrementally, without inner-loop simulator queries or replay.
Goal sampling and collision handling use the original environment code.

## How comparisons are controlled

Pilot seeds are 1, 100, 199, 298, 397. The 20 held-out seeds and fixed settings
are recorded in `results/wall_protocol.json`. No parameters are changed using
the held-out outcomes. Each method receives identical start/goal pairs and
execution caps. Sampling controllers have matched candidate counts; the hybrid
trades sampling for gradients, so report measured time as well as success.

GPU timing is synchronized and initial kernels are warmed up. Caching is tested
separately with identical seeds and an explicit comparison of **all actions and
simulator trajectories**. Reproduce the two orders with:

```bash
python -m benchmarks.wall_control --methods uncached cem --episodes 3 \
  --max-chunks 5 --output demo_outputs/wall_cache
python -m benchmarks.wall_control --methods cem uncached --episodes 5 \
  --offset 10000 --max-chunks 5 --output demo_outputs/wall_cache_reverse
python -m benchmarks.summarize_wall
```

This is a small-budget experiment on the paper's task, not a reproduction of
its published 50-case, higher-budget/unbounded-MPC success rate. The results
support conclusions about these settings. Raw trajectories and videos live in
`demo_outputs`; versionable per-case metrics and the figure live in `results`.
The illustrative GIF selects the first held-out CEM failure recovered by an
alternative; aggregate metrics include every case, including regressions.
The feedback GIF uses the same selection rule on the fresh feedback set.
GIF frames advance by physical actions; GPU planning pauses are omitted.

## Easiest next experiment

Try adaptive feedback: observe every chunk, but replan only when the predicted
next observation disagrees with the observed one beyond a fixed threshold.
Use frozen DINO/proprioceptive prediction residuals; no new training is needed.
Choose the threshold on pilot goals, then compare against both fixed intervals
on new paired goals. Report success, physical steps, **total inference time**
(including the extra encodings), and replan count. The current results motivate
this experiment but do not yet show that such a trigger preserves the gain.

## Research connection

The control changes are established ideas applied to this checkpoint, not new
algorithms. [Move blocking](https://doi.org/10.1016/j.automatica.2010.04.010)
reduces control variables; [iCEM](https://proceedings.mlr.press/v155/pinneri21a.html)
motivates structured sampling but its full algorithm is not implemented here.
[Proximal gradient](https://web.stanford.edu/~boyd/papers/prox_algs.html) handles
the quadratic action penalties. The experiment asks whether these choices help
the visual planning setup in [DINO-WM](https://arxiv.org/abs/2411.04983).

## Figures for the course report

Run `python -m benchmarks.plot_report` to regenerate three figure pairs in
`results/report_figures/` from the versioned JSON metrics. Only NumPy and
Matplotlib are required; no checkpoint, simulator, GPU, or ignored raw
trajectories are needed. Each figure is saved as a vector PDF and a 250-dpi PNG.

- `feedback_tradeoff`: success and total inference time on 20 fresh paired goals.
- `caching_pairs`: all eight paired timings and their means.
- `optimizer_comparison`: held-out success and every per-goal distance change
  relative to CEM, including regressions. Black marks indicate mean changes.

The two original 20-goal evaluation sets are kept separate. The later lookahead
sweep uses a third set. The plot generator checks
saved sample sizes, success counts, and timing means before plotting. These
figures visualize existing measurements; they do not add experimental runs.

For figures placed inside individual subsections of a two-column paper, run
`python -m benchmarks.plot_report --column`. This stacks each pair of panels
and writes separate `*_column.pdf` and `*_column.png` files with readable labels.

## Lookahead and planning time

The lookahead sweep measures 5, 15, 25, and 40 physical actions of lookahead
on the same 20 fresh goals. All settings execute five actions before
replanning, use the same CEM settings, and allow at most 75 executed actions.
The protocol is saved before evaluation, and the order of horizons rotates
across goals. No parameters are changed based on the outcomes.

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python -m benchmarks.lookahead_sweep \
  --assets /path/to/released/assets \
  --output demo_outputs/lookahead --episodes 20 --device mps
```

Completed episodes are saved immediately in `runs.json`. Rerunning with the
same output folder and protocol resumes the unfinished seed/horizon pairs.
The released assets are the same as those used by `wall_control`.

Timing includes observation encoding and CEM optimization, with GPU
synchronization and warmup. Simulator stepping and GIF generation are
excluded. This sweep uses PyTorch 2.6 on an Apple M2 Pro, with CPU fallback
enabled. Compare timings within this sweep, since earlier
experiments used a different software environment.

Analyze a new completed sweep without replacing the saved evidence:

```bash
python -m benchmarks.plot_lookahead \
  --protocol demo_outputs/lookahead/protocol.json \
  --runs demo_outputs/lookahead/runs.json \
  --output-dir demo_outputs/lookahead/analysis
```

For the committed dataset, use `python -m benchmarks.plot_lookahead --output-dir demo_outputs/reproduced/figures`. The plot compares success with both
lookahead length and mean total planning time per episode. Lines connect
measured settings in horizon order. Candidate count stays fixed, while
longer model rollouts require more work per candidate.

### Completed lookahead results

All 80 episodes completed on the 20 prespecified paired goals. The versioned
`lookahead_runs.json` includes trajectories, actions, per-call times, and final
outcomes. `lookahead_summary.json` contains the aggregate metrics.

| Lookahead (physical actions) | Goals reached | Mean seconds per plan | Mean seconds per episode |
| --- | ---: | ---: | ---: |
| 5 | 7/20 | 2.7 | 30.6 |
| 15 | 14/20 | 8.2 | 62.1 |
| 25 | 19/20 | 12.4 | 85.6 |
| 40 | 17/20 | 18.7 | 210.3 |

Success increases from 35% to 95% between 5 and 25 actions of lookahead.
Extending lookahead to 40 actions reaches fewer goals and takes about 2.5
times as much total planning time as 25 actions. The 40-action controller
reaches one goal missed by the 25-action controller, but misses three goals
that the 25-action controller reaches. It makes 11.25 planning calls per
episode on average, compared with 6.9 for the 25-action controller.

Per-plan time pools all calls. Episode time averages the total time across
all 20 goals, including failures. Wall-clock timings varied during the
desktop run; the software environment and complete records are retained.

The generator validates all 80 records, paired start and goal positions,
action and trajectory lengths, final distances, success flags, and timing
totals before plotting. The course report places this figure in Results,
alongside the corresponding numerical comparison.

## Equal decision-time allowances

The new [equal-budget experiment](COMPUTE_BUDGET.md) compares 5-, 25-, and
40-action lookahead under 1-, 2-, and 4-second allowances per decision. It
contains 180 measured episodes on 20 fresh paired goals. At 25-action
lookahead, success rises from 10/20 to 13/20 between one and two seconds, then
stays at 13/20 with four seconds. The predicted cost continues to decrease.

Actual time, optimization rounds, and every deadline overrun are included.
The experiment uses shared time targets; strict deadlines were not enforced.
See the linked protocol for the complete results, timing limits, diagnostics,
and reproduction commands. Regenerate its plots with:

```bash
python -m benchmarks.plot_compute_budget --output-dir demo_outputs/reproduced/figures
```


## Prediction error and search effort

The [diagnostic study](PLANNING_DIAGNOSTICS.md) tests 20 fresh paired goals at
25- and 40-action horizons. It compares fixed-sequence prediction errors,
wider/deeper CEM, four restarts, and simulator predictions with the same
feature-based objective. Each returned plan is executed completely, without
replanning. All 240 primary outcomes and the extra restart plans are retained.

At 40 actions, increasing CEM from four to 16 rounds raises single-plan success
from 3/20 to 10/20. Simulator scoring with 16 rounds reaches 15/20. Prediction
MSE along baseline CEM plans is 0.326 for uninterrupted rollout and 0.0216
with actual observations supplied before each chunk. The report includes
paired uncertainty intervals and three plots in Results Sections 5.4–5.6.
These diagnostics show accumulated error and limited search effort, but do
not establish the cause of the earlier closed-loop horizon downturn.

```bash
python -m benchmarks.plot_planning_diagnostics --output-dir demo_outputs/reproduced/figures
```

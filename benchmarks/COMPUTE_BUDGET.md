# Planning under a fixed time allowance

This experiment asks how to allocate the same time at each decision: predict
farther ahead, or refine a shorter plan through more CEM updates?

The earlier lookahead sweep used 32 candidates and four CEM rounds at every
horizon. It measured a useful tradeoff, but gave longer horizons more compute.
This experiment instead fixes a **time allowance per planning call**. It does
not equalize total episode time: controllers can reach the goal after different
numbers of decisions.

## Protocol fixed before the evaluation

- One released, frozen Wall checkpoint; same observation caching and terminal
  visual-plus-proprioceptive feature error as the other experiments.
- Lookahead of 1, 5, or 8 model chunks, corresponding to 5, 25, or 40 physical
  actions. Execute one chunk, observe, then replan. At most 75 executed actions.
- Time allowances of 1, 2, or 4 seconds per planning call.
- 16 candidates and four elites per CEM round for every setting. The time
  allowance determines how many rounds run. The returned plan is the final
  elite mean, matching the existing planner. This is a new comparison, not a
  replacement for the earlier 32-candidate experiment.
- 20 fresh paired goals, seeds `40001 + 99*i`, for 180 episodes. Reset the random
  generators for every episode. Shift the previous plan as the initial mean,
  append zeros, and reset the sampling standard deviation at each decision.
- Rotate the nine settings by goal index. Keep every outcome. No selection or
  retuning based on evaluation success. One optimizer seed per goal and setting.

## What the clock includes

Synchronize the device before timing and after each optimization round. Count
observation preprocessing, current/goal feature encoding, sampling, model
prediction, ranking, and distribution updates. Exclude simulation and video
writing. Warm up all horizon/batch shapes before evaluation.

GPU batches cannot stop midway. Finish at least one round, then admit another
only when 1.1 times the longest of the last three round durations fits in the
remaining allowance. Stop without padding the run with idle time. Record every
round duration, used time, and overrun. An unexpected slow batch can exceed its
allowance. Report actual usage alongside nominal allowances rather than
claiming exactly equal elapsed times.

A synthetic timing check with 16 candidates measured approximately 0.07, 0.34,
and 0.53 seconds per warmed rollout round for horizons 1, 5, and 8. It informed
the time allowances, not the choice of horizons or evaluation outcomes. A
separate smoke-test goal uses seed 99001 and is excluded from evaluation.

## Measurements and interpretation

Report successes out of 20, mean final distance, mean and distribution of time
per call, total time per episode, rounds per call, and deadline overruns. Show
success curves against the nominal allowance and actual mean time. Paired
wins/losses compare horizons at the same allowance and allowances at the same
horizon. Wilson intervals describe uncertainty across the 20 goals; they do
not capture additional optimizer-seed or timing variability.

For optimization diagnostics, compare the **first decision** at each goal:
its observation and initialization are identical across allowances. Log the
best sampled terminal cost at every round. The minimum seen divided by the
first-round minimum describes search improvement within a horizon. It is a
model prediction, not a success metric, and is not the cost of the returned
elite mean. Raw costs from different horizons should not be interpreted as
equivalent physical outcomes.

This comparison tests horizon choice under a shared decision-time allowance.
It does not isolate model error from optimizer difficulty, prove a universal
optimal horizon, or establish the best allocation between feedback and search.
Timings and number of rounds depend on the local hardware and load.

## Reproduce

Use the environment and verified assets described in [REPRODUCING.md](REPRODUCING.md).
Run from the repository root:

```bash
python -m unittest discover -s tests -p 'test_cem_budget.py' -v
PYTORCH_ENABLE_MPS_FALLBACK=1 python -m benchmarks.compute_budget_sweep \
  --assets "$WALL_ASSETS" --output demo_outputs/compute_budget
```

The runner saves its immutable protocol and source hashes before evaluation,
then saves each completed episode atomically. Repeat the same command to
resume. Changing source, settings, or runtime requires a new output directory.
The complete sweep can take an hour or longer. Episodes include action and
position traces, per-plan timing, round counts, and optimization traces.

Audit a completed run and regenerate the plots:

```bash
python -m benchmarks.analyze_compute_budget \
  --protocol demo_outputs/compute_budget/protocol.json \
  --runs demo_outputs/compute_budget/runs.json \
  --output demo_outputs/compute_budget/summary.json
python -m benchmarks.plot_compute_budget \
  --protocol demo_outputs/compute_budget/protocol.json \
  --runs demo_outputs/compute_budget/runs.json \
  --output-dir demo_outputs/compute_budget/figures
```

The analyzer rejects incomplete comparisons. It checks all paired goals,
actions and positions, intermediate stopping checks, timing totals, round
admission, work counts, and repeated first-round costs. It also saves 95%
Wilson intervals for the success proportions. The main figure shows measured
points and connecting lines without a fitted curve. The additional diagnostic
figure shows budget usage, completed rounds, and first-decision cost reduction.

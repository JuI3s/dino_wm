# Diagnosing long-horizon planning

The question is whether long-horizon failure reflects inaccurate predictions,
difficult optimization, or a goal objective that does not reliably produce
useful movement. The earlier compute-budget curves alone cannot distinguish
these explanations. They recorded the best sampled cost, which is different
from the cost of the returned CEM mean.

This study uses **single planning decisions**, followed by execution of the
entire proposed action sequence. It does not measure closed-loop MPC episode
success. All settings use the same frozen Wall checkpoint and normalization.

## Protocol fixed before evaluation

Use 20 fresh paired goals, seeds `50001 + 99*i`, and horizons of five and eight
chunks (25 and 40 physical actions). Each search starts from zero mean and unit
standard deviation. CEM includes the current mean as candidate zero, keeps the
best quarter of its population, and returns the final elite mean. There is no
feedback during execution and no early stopping when a trajectory passes near
the goal. Terminal success uses the existing 4.5-unit position threshold.

| Setting | Candidates per round | Rounds | Independent starts | Rollout source |
| --- | --- | --- | --- | --- |
| Baseline | 32 | 4 | 1 | Learned model |
| Wider search | 128 | 4 | 1 | Learned model |
| Deeper search | 32 | 16 | 1 | Learned model |
| Four restarts | 32 | 4 | 4 | Learned model |
| Simulator baseline | 32 | 4 | 1 | Actual simulator |
| Simulator deeper search | 32 | 16 | 1 | Actual simulator |

Baseline is the round-four snapshot of the deeper search, ensuring identical
initial samples. The restart condition includes baseline and three additional
seeds `goal_seed + 1000003*r`, `r=1,2,3`. Select the returned plan with the lowest
**predicted** cost, without using its simulator outcome. The wider, deeper,
and four-start conditions each use 512 candidate evaluations. Choosing among
four returned means requires four extra model scores. Simulator scoring uses
the same terminal visual-plus-proprioceptive feature MSE as learned scoring.
It does not substitute physical position distance for the planning objective.

Horizon order rotates by goal. Search-group order rotates by goal and horizon
index. Candidate evaluation uses batches of at most 32, including in the wider
search, to keep memory use bounded. These are fixed evaluation counts, not
matched wall-clock budgets. Record synchronized per-round times separately
from final plan scoring and diagnostic calculations.

## Returned-plan measurements

For every returned mean, save all normalized and physical actions, the full
simulator position trace, terminal predicted and realized feature costs,
terminal prediction error, distance to the goal, terminal success, first-chunk
distance, and best distance at a chunk boundary. Record visual and
proprioceptive cost components separately. The primary six settings give
240 paired setting/goal/horizon outcomes. Additional baseline restarts are
retained individually to audit the selection and its variability.

The simulator backend calls the original collision-aware transition function.
It defers rendering until the terminal observation is needed for scoring.
Exact equality with normal `step_multiple` was tested on ordinary and large
random actions, including collisions. This is an evaluation-only oracle that
uses known simulator dynamics, not a deployable learned planner.

## Prediction-error experiment

At every goal, use two fixed eight-chunk action sequences:

1. The baseline CEM plan at the 40-action horizon.
2. An independent normalized Gaussian sequence with seed `goal_seed + 7000003`.

Execute the complete sequence in the simulator. Compare its encoded actual
observations with (a) uninterrupted model rollout and (b) one-chunk predictions
refreshed from the actual observation before each chunk. The released
checkpoint uses one observation of history, so both predictions have the same
history length. Save visual, proprioceptive, and combined MSE by prediction
depth for each action family. Plot the combined MSE for both families. The first chunk should agree between the two
prediction modes within numerical tolerance.

Random sequences measure one specified action distribution. Planner-selected
sequences measure another and can expose errors that search exploits. Their
results are reported separately. Refreshing removes accumulated latent-state
error but also returns the model to actual observation inputs; this diagnostic
alone does not establish the cause of closed-loop failures.

## Interpretation

- Growth in uninterrupted error relative to refreshed error supports error
  accumulation along the evaluated action sequences.
- Better predicted and realized returned-plan costs with larger search support
  an optimization limitation at the tested budget. Deeper search remains a
  local stochastic heuristic, not a global optimum.
- Lower predicted cost without lower realized feature cost points toward model
  mismatch or search exploiting prediction errors. Comparing actual feature
  cost with physical distance also tests whether the objective is useful.
- Better simulator-based plans under the same CEM settings provide a controlled
  indication that learned predictions harm these decisions. Failure with the
  simulator can still reflect CEM difficulty or the objective.
- Full-plan execution does not test whether receding-horizon control postpones
  progress. The first-chunk measurement is descriptive; causal attribution of
  MPC failure would require a separate closed-loop intervention.

## Reproduce

Use the runtime and assets in [REPRODUCING.md](REPRODUCING.md). From the repo root:

```bash
python -m unittest discover -s tests -p 'test_planning_diagnostics.py' -v
PYTORCH_ENABLE_MPS_FALLBACK=1 python -m benchmarks.planning_diagnostics \
  --assets "$WALL_ASSETS" --output demo_outputs/planning_diagnostics
```

A separate smoke test uses seed 99002 and is excluded from evaluation. The
runner writes a protocol with source hashes before evaluation and saves each
complete paired goal atomically. Repeat the same command to resume. Changes
to source, settings, or runtime require a different output directory. The
oracle and larger searches can take substantial time; no training is needed.

Audit and plot a completed run:

```bash
python -m benchmarks.analyze_planning_diagnostics \
  --protocol demo_outputs/planning_diagnostics/protocol.json \
  --runs demo_outputs/planning_diagnostics/runs.json \
  --normalization demo_outputs/planning_diagnostics/normalization.json \
  --output demo_outputs/planning_diagnostics/summary.json
python -m benchmarks.plot_planning_diagnostics \
  --protocol demo_outputs/planning_diagnostics/protocol.json \
  --runs demo_outputs/planning_diagnostics/runs.json \
  --normalization demo_outputs/planning_diagnostics/normalization.json \
  --output-dir demo_outputs/planning_diagnostics/figures
```

The versioned normalization file records the released data statistics used by
this checkpoint. The analyzer accepts `--normalization` to verify every saved
physical action against its normalized action. The stored full paths allow
terminal distance and success to be checked without a model. Recomputing the
feature costs and prediction errors requires the checkpoint and replay of the
saved action sequences.

Reported uncertainty uses 2,000 paired-goal bootstrap resamples with seed 60501.
Intervals are exploratory percentile intervals without multiplicity adjustment.
The 20-goal sample and limited optimizer seeds do not establish a universal
failure mechanism or a globally optimal search configuration.

The analysis also computes a paired horizon interaction at four and 16 rounds:
`(learned H40 - learned H25) - (simulator H40 - simulator H25)`. For realized
cost or distance, a positive value means extending the horizon is more harmful
with learned predictions than with simulator predictions. Its interval uses
the same paired-goal bootstrap. This describes a backend/horizon interaction
within the diagnostic and does not identify a unique mechanism in MPC.


## Completed 20-goal results

All 240 primary outcomes completed, with 320 returned CEM plans retained
(including the extra restarts) and 20 independent random action sequences.
The saved source hashes match the setup committed before the evaluation.

| Search | 25-action successes | 40-action successes | 25-action realized cost | 40-action realized cost |
| --- | --- | --- | --- | --- |
| Learned, 32 candidates × 4 rounds | 2/20 | 3/20 | 0.852 | 0.659 |
| Learned, 128 candidates × 4 rounds | 3/20 | 7/20 | 0.834 | 0.606 |
| Learned, 32 candidates × 16 rounds | 9/20 | 10/20 | 0.537 | 0.407 |
| Learned, four baseline starts | 3/20 | 7/20 | 0.723 | 0.565 |
| Simulator, 32 candidates × 4 rounds | 3/20 | 4/20 | 0.742 | 0.624 |
| Simulator, 32 candidates × 16 rounds | 11/20 | 15/20 | 0.372 | 0.243 |

Costs are means of the terminal visual-plus-proprioceptive feature MSE.
Success is measured at the end of the full plan, with no replanning.
In every record, `predicted_cost` means the learned model's estimate, including
when the plan was chosen using the simulator. For simulator-selected plans,
`realized_cost` is the simulator objective evaluated on the returned mean.
The plotting comparison of predicted and realized costs uses learned-search
settings only.

At 40 actions, uninterrupted versus refreshed prediction MSE is 0.166 versus
0.0249 for random actions and 0.326 versus 0.0216 for CEM-selected actions.
The paired mean differences have exploratory 95% bootstrap intervals
[0.082, 0.224] and [0.191, 0.420], respectively. This supports accumulated
prediction error along both action families.

Sixteen CEM rounds reduce mean realized cost relative to four rounds by
0.315 at 25 actions (95% interval [0.116, 0.543]) and 0.251 at 40 actions
[0.062, 0.451]. At 40 actions, this gains eight successes and loses one.
The average predicted cost also falls, from 0.895 to 0.330. Some individual
plans regress despite lower predicted cost: three at 25 actions and four
at 40 actions. More search helps overall without removing model mismatch.

At 16 rounds and 40 actions, simulator scoring reaches 15/20 goals versus
10/20 with learned scoring, with six paired wins and one loss. Mean realized
cost is lower by 0.164, but its paired interval [-0.019, 0.334] includes zero.
The simulator advantage is suggestive with this sample. Even simulator scoring
benefits substantially from more CEM rounds (4/20 to 15/20 at 40 actions),
showing that prediction accuracy alone does not remove the search limitation.

Every setting reaches at least as many goals at 40 actions as at 25 actions.
The learned-versus-simulator horizon interactions also have intervals spanning
zero. These single-plan tests therefore do not establish the cause of the
previous closed-loop 19/20-to-17/20 downturn. They provide evidence of error
accumulation and limited optimization in a controlled setting, while the
closed-loop causal question remains open.

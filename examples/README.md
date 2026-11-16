# Two small MPC experiments

Run from the repository root. No training, checkpoints, simulator, or GPU is
needed for these two examples:

```bash
python -m pip install -r examples/requirements.txt
python -m examples.feedback --gain 1.0
python -m examples.feedback --gain 0.7
python -m examples.cache_observation
```

For the pinned runtime used by the course project, follow the
[portable environment setup](../benchmarks/REPRODUCING.md#2-run-the-cpu-demonstrations).

## 1. More frequent feedback can still fail

Read `feedback.py`, especially `run_episode()`. It uses the repository's CEM
optimizer with a 2D integrator in place of the learned dynamics. The model
predicts `next = current + action`; execution uses `next = current + gain*action`.

Four controllers share 20 goals, horizon 5, 100 candidates, and 10 CEM iterations:
open-loop; MPC executing 5 actions; MPC executing 1 action; and MPC executing 1
action with the existing trajectory cost. MPC gets at most 25 executed actions;
open-loop gets one 5-action plan. Success is distance < 0.1 after any executed
action. The table includes total optimization time and replan count: compute
budgets differ. The toy actions are unbounded, and there are no walls or contacts.

Results and a fixed-seed-0 animation go into `demo_outputs/gain_<gain>/`.
Blue is actual motion, orange is the predicted position after that action,
and green is the goal. The animation is an illustration, not a success-rate plot.

**Try changing:** the execution interval, `mode="last"` versus `"all"`, the
trajectory weighting `base=2`, or the warm start (`memo=None`). Terminal cost
leaves many equally good action sequences; their early actions need not make
progress. A trajectory cost can help here but may punish necessary detours in Wall.
These results concern the planner on analytic dynamics, not DINO-WM task success.

## 2. CEM encodes the same image repeatedly

Read `cache_observation.py` and the small changes in
`models/visual_world_model.py` and `planning/cem.py`.
`cache_obs=True` encodes initial observations once per plan call, then combines
those features with each candidate action sequence. New feedback gets a fresh
cache. Use `wm.eval()`; action-dependent computation is never cached.

The example exercises the actual VWorldModel rollout code using a tiny untrained
patch encoder and predictor. Two episodes x 100 samples x 10 iterations encode
2,002 frames including goals; caching reduces this to 4. It checks equivalent
rollouts, action gradients, CEM plans, and unchanged cached features for both
token and feature concatenation. Times are for these tiny CPU modules, not DINOv2.
Reducing encoder work by 500x does **not** imply a 500x planner speedup: dynamics
prediction still runs for every candidate and time step.

## Apply the switches to pretrained Wall

The [pretrained benchmark](../benchmarks/README.md) runs this experiment with
the released Wall model. The legacy `plan.py` command below additionally requires the original
repository environment; the reported measurements use the standalone runner.
Checkpoints must be under
`<checkpoint-root>/outputs/wall_single/{hydra.yaml,checkpoints/model_latest.pth}`.

```bash
export DATASET_DIR=/absolute/path/to/data
WANDB_MODE=disabled python plan.py --config-name plan_wall \
  model_name=wall_single ckpt_base_path=/absolute/path/to/checkpoint-root \
  seed=99 n_evals=5 n_plot_samples=5 \
  planner.n_taken_actions=1 planner.max_iter=25 \
  planner.sub_planner.num_samples=100 planner.sub_planner.topk=10 \
  +planner.sub_planner.cache_obs=true +planner.eval_subplans=false \
  objective.mode=all +env_overrides.action_gain=0.7
```

Compare `action_gain=1.0` / `0.7`, `objective.mode=last` / `all`, and
`n_taken_actions=1,max_iter=25` / `n_taken_actions=5,max_iter=5`. Keep seed and
sampling settings fixed. These are **model action chunks**: a chunk contains
`frameskip` physical actions. Wall applies the gain after denormalization and
before collision handling, leaving model predictions unchanged.

This branch removes the assignment in `plan.py` that silently replaced the
requested execution interval with `goal_H`. `eval_subplans=false` avoids executing
candidate plans in the simulator inside CEM; the outer MPC still gets feedback.
That switch is intended for CEM (GD's `sample_type=zero` needs its evaluator).

The original MPC evaluator still replays the growing action history from the
initial state. It is a simulator experiment, not an incremental hardware control
loop. Replacing replay with `env.step()` is another useful extension; the tiny
feedback example shows that loop directly.

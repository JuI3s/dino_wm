# Reproducing the course-project experiments

Run commands from the repository root. Start with the saved-data audit, then
the CPU examples, and finally new pretrained runs if needed. The first two
levels do not download a checkpoint or run the Wall model.

## 1. Audit saved results and regenerate plots

The audit needs only Python 3.11 or newer:

```bash
python3 -m benchmarks.validate_results
```

It checks the recorded optimizer, feedback, caching, lookahead, equal-budget, and prediction/search comparisons.
The lookahead check includes all 80 complete trajectories and their timings.
The older optimizer and feedback records omit raw paths. Their aggregate
metrics can be recomputed, but historical cache path equality and intermediate
feedback stopping checks require the original raw runs or a new experiment.

To regenerate plots without changing the committed evidence:

```bash
python3 -m venv .venv-analysis
source .venv-analysis/bin/activate
python -m pip install -r benchmarks/analysis_requirements.txt
python -m benchmarks.plot_report --column --output-dir demo_outputs/reproduced/figures
python -m benchmarks.plot_lookahead --output-dir demo_outputs/reproduced/figures
python -m benchmarks.plot_compute_budget --output-dir demo_outputs/reproduced/figures
python -m benchmarks.plot_planning_diagnostics --output-dir demo_outputs/reproduced/figures
```

The lookahead, compute-budget, and diagnostic plotters also write their recomputed summary
JSON files into the output directory. Its values should match the versioned summary exactly.
PNG/PDF rendering can vary with fonts and plotting-library versions.

## 2. Run the CPU demonstrations

The recorded lookahead runtime used Python 3.12 and the direct dependency
versions in `lookahead_requirements.txt`. The full installed-package manifest
is `results/lookahead_environment.txt`; hardware, runtime flags, and the
benchmark revision are in `results/lookahead_environment.json`.

```bash
python3.12 -m venv .venv-wall
source .venv-wall/bin/activate
python -m pip install -r benchmarks/lookahead_requirements.txt
python -m examples.feedback --gain 1.0
python -m examples.feedback --gain 0.7
python -m examples.cache_observation
```

The feedback examples write an animation and results under `demo_outputs/`.
They use analytic dynamics, not DINO-WM. The caching example checks both latent
concatenation modes and prints a PASS for matching rollouts, action gradients,
CEM plans, and unchanged cached features. Encoded frames fall from 2,002 to four
in that example. Its CPU timings are not the measured 17% Wall speedup.

The existing environment passed these commands on 15 November 2026. Installing
the pinned requirements into a new environment has not been separately tested.

## 3. Run new pretrained Wall episodes

Fetch and verify the public checkpoint and dataset assets once (about 2.7 GB):

```bash
python -m benchmarks.fetch_wall
export WALL_ASSETS="$PWD/demo_outputs/assets"
```

If the assets already exist elsewhere, set `WALL_ASSETS` to that directory.
The fetcher verifies SHA-256 checksums and pins the DINOv2 source revision.
The benchmark loads the released serialized model, so use these verified
assets. The Wall runner does not require MuJoCo or PyFlex.

Use `PYTORCH_ENABLE_MPS_FALLBACK=1` with the recorded PyTorch 2.6/MPS runtime:

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
# One paired goal for a demonstration.
python -m benchmarks.wall_control --assets "$WALL_ASSETS" \
  --methods cem mpc1 --episodes 1 --offset 20792 \
  --output demo_outputs/wall_live_demo

# Feedback comparison: 20 paired goals, seeds 20001 + 99*i.
python -m benchmarks.wall_control --assets "$WALL_ASSETS" \
  --methods cem mpc1 --episodes 20 --offset 20000 --grad-steps 10 \
  --max-chunks 15 --output demo_outputs/wall_feedback

# Optimizer comparison: separate 20 goals, seeds 1001 + 99*i.
python -m benchmarks.wall_control --assets "$WALL_ASSETS" \
  --methods cem blocked_cem hybrid --episodes 20 --offset 1000 \
  --grad-steps 10 --max-chunks 15 --output demo_outputs/wall_holdout

# Caching: both execution orders, eight paired goals in total.
python -m benchmarks.wall_control --assets "$WALL_ASSETS" \
  --methods uncached cem --episodes 3 --max-chunks 5 \
  --output demo_outputs/wall_cache
python -m benchmarks.wall_control --assets "$WALL_ASSETS" \
  --methods cem uncached --episodes 5 --offset 10000 --max-chunks 5 \
  --output demo_outputs/wall_cache_reverse

# Lookahead: four horizons on 20 new goals, 80 episodes in total.
python -m benchmarks.lookahead_sweep --assets "$WALL_ASSETS" \
  --output demo_outputs/lookahead_rerun --episodes 20 --device mps
python -m benchmarks.plot_lookahead \
  --protocol demo_outputs/lookahead_rerun/protocol.json \
  --runs demo_outputs/lookahead_rerun/runs.json \
  --output-dir demo_outputs/lookahead_rerun/analysis
```

The lookahead runner records its protocol before evaluation, rotates horizon
order across goals, and saves each completed episode. Rerunning the identical
command resumes missing seed/horizon pairs; a changed protocol is rejected.
Allow hours for the full sweep on a desktop Mac. `--device cpu` is available
for both runners, but produces a different timing experiment.

The historical feedback, optimizer, and cache runs used a different software
environment, recorded in `results/wall_environment.txt`. Fixed seeds preserve
the experimental setup; outcomes and timings can change across runtimes or
hardware. Compare timing within a run. New measurements belong in their own
output directories and should not silently replace the committed evidence.

`benchmarks.summarize_wall` is the original raw-run aggregation script. It
requires the named `wall_holdout`, `wall_cache`, and `wall_feedback` folders,
including their GIFs, and writes into tracked `benchmarks/results`. Use it only
when intentionally publishing a new complete comparison. Plot regeneration
and the saved-data audit above do not require those ignored raw folders.

## 4. Compare equal decision-time allowances

[The equal-budget protocol](COMPUTE_BUDGET.md) fixes the experiment before
evaluation. It uses 180 episodes: 20 paired goals, three horizons, and three
time allowances. The time allowance applies at each decision, while total
episode time also depends on how many decisions the controller needs.

```bash
python -m unittest discover -s tests -p 'test_cem_budget.py' -v
PYTORCH_ENABLE_MPS_FALLBACK=1 python -m benchmarks.compute_budget_sweep \
  --assets "$WALL_ASSETS" --output demo_outputs/compute_budget
python -m benchmarks.plot_compute_budget \
  --protocol demo_outputs/compute_budget/protocol.json \
  --runs demo_outputs/compute_budget/runs.json \
  --output-dir demo_outputs/compute_budget/figures
```

Repeat the exact sweep command to resume. The protocol includes hashes of the
runner, controller, and CEM source; changes require a new output directory.
Fixed time allowances do not guarantee identical round counts across reruns
on the same hardware. Device load can change the trajectories as well as the
timing. For auditing the recorded findings, use the versioned run records.

## 5. Diagnose prediction error and search difficulty

The [diagnostic protocol](PLANNING_DIAGNOSTICS.md) compares two horizons on
20 fresh goals. It evaluates complete returned plans, wider and deeper CEM,
four restarts, and CEM using simulator predictions. A separate error test
compares uninterrupted and observation-refreshed predictions. These are
single-plan outcomes, not closed-loop MPC success rates.

```bash
python -m unittest discover -s tests -p 'test_planning_diagnostics.py' -v
PYTORCH_ENABLE_MPS_FALLBACK=1 python -m benchmarks.planning_diagnostics \
  --assets "$WALL_ASSETS" --output demo_outputs/planning_diagnostics
python -m benchmarks.plot_planning_diagnostics \
  --protocol demo_outputs/planning_diagnostics/protocol.json \
  --runs demo_outputs/planning_diagnostics/runs.json \
  --normalization demo_outputs/planning_diagnostics/normalization.json \
  --output-dir demo_outputs/planning_diagnostics/figures
```

The default plotting normalization file contains the released checkpoint's
dataset statistics. All settings use those same assets. Repeating the sweep
command resumes at the first incomplete paired goal. The protocol saves
source hashes and rejects a changed configuration on resume.

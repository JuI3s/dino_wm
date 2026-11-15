# Pretrained Wall experiment setup

This stage adds `wall_control.py` for the released epoch-65 Wall checkpoint.
There is no training. Use `python -m benchmarks.fetch_wall` to fetch verified
assets, then install `benchmarks/wall_requirements.txt` in your environment.

Run the optimizer comparison with:

```bash
python -m benchmarks.wall_control --methods cem blocked_cem hybrid \
  --episodes 20 --offset 1000 --grad-steps 10 --max-chunks 15 \
  --output demo_outputs/wall_holdout
```

The recorded protocol in `results/wall_protocol.json` specifies pilot and
held-out selection, horizon 5, feedback every 5 chunks, 75 physical actions,
32 CEM samples, 4 updates, 8 elites, and a 4.5-unit success threshold.
All methods use identical start/goal pairs and the same learned cost.
Candidate counts do not imply equal total compute for gradient variants.
The runner advances the simulator incrementally, without inner-loop simulator
queries. CPU is supported; MPS timing depends on the hardware.

This runner also exposes feedback and uncached modes for later comparisons.
Pretrained measurements are introduced in subsequent review commits.

## Saved optimizer and caching outcomes

On 20 held-out goals, CEM succeeds on 14, move-blocked CEM on 12, and
CEM + proximal refinement on 11. Neither variant improves overall success.
Mean total planning times are 4.68, 5.39, and 4.59 seconds respectively.

On 8 paired goals, caching reduces mean per-plan time from 2.618 to 2.172
seconds (17.0%). Recorded actions and simulator paths match in the original
paired comparison. Per-case metrics, summary statistics, the environment
manifest, aggregate figure, and an explicitly selected illustrative GIF are
saved under `results/`. Large raw trajectories remain in ignored demo outputs.
`python -m benchmarks.summarize_wall` requires those original raw outputs.

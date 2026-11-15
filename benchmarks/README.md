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

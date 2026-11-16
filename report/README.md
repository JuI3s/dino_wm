# Course-project report

[Read the PDF](dino_wm_course_project.pdf). Its editable source is
`dino_wm_course_project.tex`. The lookahead experiment is in Section 5.2, followed by the equal-budget comparison in Section 5.3.

## Build from this checkout

With `pdflatex` and the LaTeX packages imported by the source installed:

```bash
make -C report
```

The build runs LaTeX twice, keeps temporary files in `report/build/`, and writes
`report/dino_wm_course_project.pdf`. The committed figure PDFs make this build
independent of the checkpoint, simulator, Python, and ignored raw runs.

To regenerate the numerical figures first, activate the analysis environment
described in [the reproduction guide](../benchmarks/REPRODUCING.md), then run:

```bash
make -C report figures PYTHON=python
make -C report
```

This regenerates the feedback, caching, optimizer, lookahead, and equal-budget figures from
versioned experimental records. The controller diagram is drawn by LaTeX.
The proximal trajectory figure is an archived vector figure derived from the
original saved simulator episodes for seeds 1100 and 1199. Those original raw
videos are not versioned, so that figure is included as a fixed build asset.
The complete new lookahead actions and trajectories are versioned separately
in `benchmarks/results/lookahead_runs.json`. The equal-budget run records also
include complete paths and optimization traces in
`benchmarks/results/compute_budget_runs.json`.

## Evidence and interpretation

The report uses separate paired goal sets for feedback, optimizer,
lookahead, and equal-budget comparisons. In the 20-goal lookahead sweep, 25 physical actions of
lookahead reaches 19 goals; 40 actions reaches 17 and uses about 2.5 times the
mean total planning time. These are observed results from this configuration.
The sweep does not identify the cause of the downturn. Model prediction
errors, the larger search space with fixed candidate count, and the
terminal-only objective are hypotheses for follow-up experiments.

See [the assessment stages](../benchmarks/EXPERIMENT_PROGRESSION.md) for commit
provenance and [the validation record](../benchmarks/VALIDATION.md) for checks.

The equal-budget study defines compute as the time allowance for one planning
decision. All settings receive feedback every five actions. The report shows
actual usage because complete CEM rounds leave some time unused and unexpected
slow batches can overrun. Its optimization diagnostic measures the best
sampled cost on the first decision; this is a model objective, not physical
success or the cost of the returned elite mean.

All 180 budgeted episodes completed. For 25-action lookahead, success is
10/20, 13/20, and 13/20 under one-, two-, and four-second allowances. Further
optimization reduces sampled model cost without improving the last success
count. There are 154 timing overruns across 2,100 calls; the report includes
actual time and the concentration of overruns at the smallest long-horizon
setting.

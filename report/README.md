# Course-project report

[Read the PDF](dino_wm_course_project.pdf). Its editable source is
`dino_wm_course_project.tex`. The lookahead experiment is in Section 5.2.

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

This regenerates the feedback, caching, optimizer, and lookahead figures from
versioned experimental records. The controller diagram is drawn by LaTeX.
The proximal trajectory figure is an archived vector figure derived from the
original saved simulator episodes for seeds 1100 and 1199. Those original raw
videos are not versioned, so that figure is included as a fixed build asset.
The complete new lookahead actions and trajectories are versioned separately
in `benchmarks/results/lookahead_runs.json`.

## Evidence and interpretation

The report uses separate paired goal sets for feedback, optimizer, and
lookahead comparisons. In the 20-goal lookahead sweep, 25 physical actions of
lookahead reaches 19 goals; 40 actions reaches 17 and uses about 2.5 times the
mean total planning time. These are observed results from this configuration.
The sweep does not identify the cause of the downturn. Model prediction
errors, the larger search space with fixed candidate count, and the
terminal-only objective are hypotheses for follow-up experiments.

See [the assessment stages](../benchmarks/EXPERIMENT_PROGRESSION.md) for commit
provenance and [the validation record](../benchmarks/VALIDATION.md) for checks.

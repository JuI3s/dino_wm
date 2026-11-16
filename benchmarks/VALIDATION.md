# Validation record

Checked on 15 November 2026 using the existing Python 3.12 / PyTorch 2.6
environment recorded for the lookahead experiment.

| Check | Outcome |
| --- | --- |
| Stage commits from `ac3586f` through `0bfb61d` | Changed Python files parse, JSON files decode, and all 14 patches pass whitespace checks |
| Documentation links and assessment commit references | Local targets and referenced commits exist |
| `python3 -m benchmarks.validate_results` | All saved comparisons pass; 80 lookahead records audited |
| Validator with one episode removed from a temporary copy | Rejected the incomplete dataset |
| Validator with a success flag flipped in a temporary copy | Rejected the inconsistent outcome |
| `benchmarks.plot_report --column --output-dir ...` | Three PDF/PNG pairs regenerated outside the evidence directory |
| `benchmarks.plot_lookahead --output-dir ...` | Figure regenerated; derived summary matches saved values exactly |
| `examples.cache_observation` | Rollout, gradient, selected-action, and cache-immutability checks pass in both concatenation modes |
| `examples.feedback --gain 1.0` | Full 20-goal analytic demonstration completed |
| `examples.feedback --gain 0.7` | Full 20-goal analytic demonstration completed |
| `make -C report figures` followed by `make -C report` | Regenerated figures and rebuilt the five-page report without LaTeX overflow or undefined-reference warnings |
| Render rebuilt PDF and compare all five pages | Every rendered page matches the previously reviewed report |

These checks reran the CPU examples and audited the saved pretrained results.
They did not rerun the 80-episode GPU sweep. That complete sweep and its
environment were committed separately in `ec40bee`.

The historical raw cache trajectories are not versioned, so the saved-data
audit cannot independently repeat their all-action/path equality assertion.
The CPU cache example verifies the implementation's equivalence properties.
The lookahead dataset does contain complete actions and trajectories.

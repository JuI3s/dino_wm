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

## Equal-budget experiment setup

- Six deterministic CPU tests passed: the deadline admits the expected number
  of rounds, output matches fixed-round CEM for that count, mandatory first-round
  overruns are reported, per-call statistics reset, preprocessing consumes the allowance, unexpected slow
  rounds report overruns, and invalid budgets fail.
- The existing observation-cache demonstration still passes in both
  concatenation modes, including predictions, gradients, and selected actions.
- A separate pretrained smoke test (seed 99001, horizon eight chunks, one-second
  allowance) completed 15 decisions. It used 8.934 seconds of total planning,
  recorded every round, and did not reach the goal. It is excluded from the
  fresh 20-goal evaluation.
- The new analyzer accepted that smoke run and rejected temporary copies with
  an omitted episode, incorrect success flag, corrupted final position,
  altered round count, or hidden overrun. These checks do not assert a favorable
  task outcome.
- Existing saved-data audits still pass. No earlier measured record was changed.

## Completed equal-budget evaluation

- All 180 episodes completed with the source hashes recorded in the protocol.
- Audited all 2,100 planning calls, every action and position, intermediate
  success checks, round admission, work counts, and timing totals. The audit
  also confirms identical first-round costs across allowances at each goal
  and horizon. All checks passed.
- The plotter recomputed the summary exactly from the full records. Both
  figures use all 20 goals per setting, with no fitted or fabricated points.
- Retained all 154 observed timing overruns, including 134 in the one-second,
  40-action setting. Actual mean time appears beside nominal allowances.
- Existing feedback, caching, optimizer, and lookahead evidence still passes
  its saved-data audit. Earlier experiment records are unchanged.

- Rebuilt the updated seven-page PDF with LaTeX twice. No overfull boxes or
  unresolved references were reported. Inspected all rendered pages, including
  the two new figures, nine-setting table, and balanced last page. The shared
  headers and footers are present on every page.

## Planning-diagnostic setup

- Three CPU tests passed: diagnostic CEM snapshots match the original planner;
  deferred-rendering simulator replay matches every state and terminal pixel
  from normal execution, including collisions; and a controlled biased model
  produces quadratic accumulated MSE with constant refreshed one-step MSE.
- The separate smoke-test goal (seed 99002) completed both horizons and all
  search groups, including the simulator oracle. It is excluded from the
  20-goal evaluation.
- The diagnostic analyzer accepted the smoke test and checked action
  denormalization from the released dataset statistics. It rejected temporary
  corrupted copies with a missing goal, changed trajectory, incorrect restart
  selection, shifted prediction depth, or changed shared CEM prefix.


## Completed prediction/search evaluation — 16 November 2026

- All 20 paired goals completed, giving 240 primary outcomes, 320 recorded CEM
  plans including extra restarts, and 20 independent random sequences. Every
  runner/model/simulator source hash matches the protocol saved before the run.
- The saved-data audit passed for all returned action shapes, normalization,
  path lengths, initial states, distances, success flags, cost-component sums,
  search settings, shared CEM prefixes, prediction depths, and restart choices.
  This checks internal record consistency. Recomputing feature costs requires
  checkpoint replay; the audit does not claim to rerun every prediction.
- Regenerated three PDF/PNG figure pairs from the full dataset. The plotter's
  recomputed summary equals the versioned summary exactly. All plots use the
  complete 20-goal evaluation; smoke and partial-preview results are excluded.
- All earlier saved-data audits still pass. No earlier measured record changed.
- Built the nine-page report with LaTeX twice, with no warnings, overfull boxes,
  or unresolved references. Inspected every rendered page and revised the last
  page so the conclusion remains together. The three new plots are in Results
  Sections 5.4–5.6, with clear single-plan labels and uncertainty in the text.
- The report preserves the unresolved causal question: these single-plan
  comparisons do not reproduce the earlier closed-loop horizon downturn.

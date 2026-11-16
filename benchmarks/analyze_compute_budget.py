"""Audit and summarize the equal-time-allowance experiment using only Python."""
import argparse
import json
import math
import statistics
from pathlib import Path

from benchmarks.validate_results import require, close, paired, compare_goals, wins_losses

ROOT = Path(__file__).resolve().parent / 'results'


def wilson(successes, n):
    z = 1.959963984540054
    p = successes / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [center - half, center + half]


def analyze(protocol, rows):
    hs, bs, seeds = (protocol[k] for k in ('horizons_chunks', 'budgets_s', 'seeds'))
    expected = {(s, h, b) for s in seeds for h in hs for b in bs}
    keys = [(r['seed'], r['horizon'], r['budget_s']) for r in rows]
    require(len(keys) == len(expected) and set(keys) == expected,
            'compute budget: missing, duplicate, or unexpected runs')
    groups, summary = {}, []
    for b in bs:
        for h in hs:
            rs = [r for r in rows if r['horizon'] == h and r['budget_s'] == b]
            groups[h, b] = paired(rs, seeds, f'budget/{b}/horizon/{h}')
            plans = []
            ratios = []
            for r in rs:
                require(r['execute_chunks'] == protocol['execute_chunks'] == 1,
                        'budget: feedback interval')
                require(len(r['history']) == r['chunks'] == r['replans'], 'budget: plan count')
                require(len(r['actions']) == protocol['physical_actions_per_chunk'] * r['chunks'],
                        'budget: action count')
                require(len(r['path']) == len(r['actions']) + 1 and r['path'][0] == r['start'],
                        'budget: path length or start')
                require(all(math.isfinite(v) for k in ('path', 'actions') for step in r[k] for v in step),
                        'budget: nonfinite trajectory')
                close(math.dist(r['path'][-1], r['goal']), r['distance'], 'budget: distance', 1e-5)
                require(r['success'] or r['chunks'] == protocol['max_chunks'],
                        'budget: failed episode stopped early')
                close(sum(t['planning_s'] for t in r['history']), r['planning_s'], 'budget: total time')
                for i, call in enumerate(r['history']):
                    require(call['chunks'] == i + 1, 'budget: chunk index')
                    close(math.dist(r['path'][(i + 1) * 5], r['goal']), call['distance'],
                          'budget: intermediate distance', 1e-5)
                    require(i == len(r['history']) - 1 or call['distance'] >= 4.5,
                            'budget: continued after success')
                    s = call['budget']
                    trace = s['trace']
                    require(s['budget_s'] == b and len(trace) == s['rounds'] > 0,
                            'budget: allowance or round count')
                    require(s['candidates'] == s['rounds'] * protocol['samples'] and
                            s['predicted_chunks'] == s['candidates'] * h, 'budget: work count')
                    require(not s['hit_round_cap'] and s['rounds'] < protocol['max_rounds'],
                            'budget: unexpected round cap')
                    close(max(0., s['elapsed_s'] - b), s['overrun_s'], 'budget: overrun')
                    require(0 <= s['preparation_s'] <= s['elapsed_s'] <= call['planning_s'] + .001,
                            'budget: timing boundaries')
                    previous = s['preparation_s']
                    for j, t in enumerate(trace):
                        require(t['round'] == j + 1 and t['round_s'] > 0,
                                'budget: round sequence')
                        require(all(math.isfinite(t[k]) for k in ('elapsed_s', 'round_s', 'best_sample_cost')),
                                'budget: nonfinite trace')
                        require(t['best_sample_cost'] >= 0 and previous <= t['elapsed_s'] <= s['elapsed_s'],
                                'budget: trace order or negative MSE')
                        require(t['elapsed_s'] - previous + .001 >= t['round_s'],
                                'budget: round timing')
                        if j:
                            estimate = 1.1 * max(x['round_s'] for x in trace[max(0, j - 3):j])
                            require(previous + estimate <= b + .001, 'budget: round admitted beyond allowance')
                        previous = t['elapsed_s']
                    plans.append(call)
                first = r['history'][0]['budget']['trace']
                initial = first[0]['best_sample_cost']
                best = min(t['best_sample_cost'] for t in first)
                require(initial > 0, 'budget: undefined cost ratio')
                ratios.append(best / initial)
            times = [t['planning_s'] for t in plans]
            rounds = [t['budget']['rounds'] for t in plans]
            successes = sum(r['success'] for r in rs)
            summary.append(dict(horizon_chunks=h, lookahead_actions=h * 5, budget_s=b,
                n=len(rs), successes=successes, success_wilson95=wilson(successes, len(rs)),
                mean_distance=statistics.mean(r['distance'] for r in rs),
                mean_episode_planning_s=statistics.mean(r['planning_s'] for r in rs),
                mean_replans=statistics.mean(r['replans'] for r in rs), calls=len(plans),
                mean_call_s=statistics.mean(times), median_call_s=statistics.median(times),
                min_call_s=min(times), max_call_s=max(times),
                mean_utilization=statistics.mean(times) / b,
                calls_over_budget=sum(t > b for t in times),
                max_overrun_s=max(max(0., t - b) for t in times),
                mean_rounds=statistics.mean(rounds), min_rounds=min(rounds), max_rounds=max(rounds),
                mean_first_plan_best_cost_ratio=statistics.mean(ratios)))
    base_h = 5 if 5 in hs else hs[0]
    base_b = min(bs)
    for stat in summary:
        h, b = stat['horizon_chunks'], stat['budget_s']
        compare_goals(groups[h, b], groups[base_h, base_b], 'budget: paired goals')
        stat['wins_vs_reference_horizon'], stat['losses_vs_reference_horizon'] = wins_losses(
            groups[h, b], groups[base_h, b])
        stat['reference_horizon_chunks'] = base_h
        stat['wins_vs_smallest_budget'], stat['losses_vs_smallest_budget'] = wins_losses(
            groups[h, b], groups[h, base_b])
        for seed in seeds:
            first = groups[h, b][seed]['history'][0]['budget']['trace'][0]['best_sample_cost']
            baseline = groups[h, base_b][seed]['history'][0]['budget']['trace'][0]['best_sample_cost']
            close(first, baseline, 'budget: first-round cost pairing', 1e-5)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol', type=Path, default=ROOT / 'compute_budget_protocol.json')
    p.add_argument('--runs', type=Path, default=ROOT / 'compute_budget_runs.json')
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    result = analyze(json.loads(a.protocol.read_text()), json.loads(a.runs.read_text()))
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

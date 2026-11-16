"""Audit saved experimental evidence without a checkpoint, GPU, or third-party packages."""
import argparse
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'results'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, label, tolerance=1e-10):
    require(math.isfinite(actual) and math.isclose(actual, expected,
            rel_tol=tolerance, abs_tol=tolerance),
            f'{label}: computed {actual}, saved {expected}')


def paired(rows, seeds, label):
    require(len(rows) == len(seeds), f'{label}: wrong record count')
    require(sorted(r['seed'] for r in rows) == sorted(seeds),
            f'{label}: missing, duplicate, or unexpected seeds')
    for r in rows:
        require(r['success'] == (r['distance'] < 4.5), f'{label}: success flag')
        require(0 < r['chunks'] <= 15, f'{label}: execution limit')
        require(math.isfinite(r['planning_s']) and r['planning_s'] >= 0,
                f'{label}: invalid time')
    return {r['seed']: r for r in rows}


def compare_goals(a, b, label):
    for seed in a:
        for field in ('start', 'goal'):
            require(a[seed][field] == b[seed][field], f'{label}: unpaired {field}')


def wins_losses(a, baseline):
    return (sum(r['success'] and not baseline[s]['success'] for s, r in a.items()),
            sum(not r['success'] and baseline[s]['success'] for s, r in a.items()))


def validate(root):
    def load(name):
        return json.loads((root / name).read_text())

    runs = load('wall_runs.json')
    for group, protocol_name, summary_name, methods in (
        ('holdout', 'wall_protocol.json', 'wall_summary.json',
         ('cem', 'blocked_cem', 'hybrid')),
        ('feedback', 'wall_feedback_protocol.json', 'wall_feedback_summary.json',
         ('cem', 'mpc1')),
    ):
        protocol, summary = load(protocol_name), load(summary_name)
        require(len(runs[group]) == len(methods) * len(protocol['seeds']),
                f'{group}: unexpected records')
        groups = {}
        for method in methods:
            rows = [r for r in runs[group] if r['method'] == method]
            groups[method] = paired(rows, protocol['seeds'], f'{group}/{method}')
            stat = summary[method]
            require(stat['n'] == len(rows), f'{group}/{method}: summary size')
            require(stat['successes'] == sum(r['success'] for r in rows),
                    f'{group}/{method}: summary successes')
            for field, source in (('mean_distance', 'distance'),
                                  ('mean_planning_s', 'planning_s'),
                                  ('mean_chunks', 'chunks')):
                close(statistics.mean(r[source] for r in rows), stat[field], field)
        for method in methods[1:]:
            compare_goals(groups[method], groups['cem'], f'{group}/{method}')
            wins, losses = wins_losses(groups[method], groups['cem'])
            saved = summary['paired'] if group == 'feedback' else summary[method]
            fields = ('wins', 'losses') if group == 'feedback' else (
                'success_wins_vs_cem', 'success_losses_vs_cem')
            require((wins, losses) == tuple(saved[f] for f in fields),
                    f'{group}/{method}: paired outcomes')
        print(f'PASS {group}: paired seeds, outcomes, means, and wins/losses')

    cache = load('wall_summary.json')['cache']
    groups = {m: [r for r in runs['cache'] if r['method'] == m]
              for m in ('cem', 'uncached')}
    require(len(runs['cache']) == 2 * cache['n'] == 16, 'cache: record count')
    seeds = [r['seed'] for r in groups['cem']]
    require(len(set(seeds)) == len(seeds), 'cache: duplicate seeds')
    a = paired(groups['cem'], seeds, 'cache/cem')
    b = paired(groups['uncached'], seeds, 'cache/uncached')
    compare_goals(a, b, 'cache')
    means = {m: statistics.mean(r['planning_s'] for r in rows)
             for m, rows in groups.items()}
    close(means['cem'], cache['cached_mean_s'], 'cache mean')
    close(means['uncached'], cache['uncached_mean_s'], 'uncached mean')
    close(100 * (1 - means['cem'] / means['uncached']),
          cache['time_reduction_percent'], 'cache reduction')
    print('PASS caching: eight paired goals and timing reduction')

    protocol = load('lookahead_protocol.json')
    rows = load('lookahead_runs.json')
    saved = load('lookahead_summary.json')
    horizons, seeds = protocol['horizons_chunks'], protocol['seeds']
    require(len(rows) == len(horizons) * len(seeds) == 80, 'lookahead: record count')
    require(len(saved) == len(horizons), 'lookahead: summary count')
    require(sorted(s['horizon_chunks'] for s in saved) == sorted(horizons),
            'lookahead: summary horizons')
    groups = {}
    for h in horizons:
        rs = [r for r in rows if r['horizon'] == h]
        groups[h] = paired(rs, seeds, f'lookahead/{h}')
        for r in rs:
            require(r['execute_chunks'] == protocol['execute_chunks'] == 1,
                    'lookahead: feedback interval')
            require(len(r['history']) == r['chunks'] == r['replans'],
                    'lookahead: plan count')
            require(len(r['actions']) == protocol['physical_actions_per_chunk'] * r['chunks'],
                    'lookahead: action count')
            require(len(r['path']) == len(r['actions']) + 1, 'lookahead: path length')
            require(r['path'][0] == r['start'], 'lookahead: initial position')
            require(all(math.isfinite(v) for key in ('path', 'actions')
                        for step in r[key] for v in step), 'lookahead: nonfinite trajectory')
            close(math.dist(r['path'][-1], r['goal']), r['distance'],
                  'lookahead: final distance', tolerance=1e-5)
            require(all(t['chunks'] == i + 1 and math.isfinite(t['planning_s'])
                        and t['planning_s'] >= 0 for i, t in enumerate(r['history'])),
                    'lookahead: invalid planning history')
            close(sum(t['planning_s'] for t in r['history']), r['planning_s'],
                  'lookahead: total time')
        stat = next(s for s in saved if s['horizon_chunks'] == h)
        expected = dict(n=len(rs), successes=sum(r['success'] for r in rs),
            lookahead_actions=h * protocol['physical_actions_per_chunk'],
            mean_planning_s=statistics.mean(r['planning_s'] for r in rs),
            mean_distance=statistics.mean(r['distance'] for r in rs),
            mean_replans=statistics.mean(r['replans'] for r in rs),
            pooled_seconds_per_plan=sum(r['planning_s'] for r in rs) / sum(r['replans'] for r in rs))
        for field, value in expected.items():
            close(value, stat[field], f'lookahead/{h}/{field}')
    for h in horizons:
        compare_goals(groups[h], groups[5], f'lookahead/{h}')
        stat = next(s for s in saved if s['horizon_chunks'] == h)
        require(wins_losses(groups[h], groups[5]) ==
                (stat['success_wins_vs_h5'], stat['success_losses_vs_h5']),
                f'lookahead/{h}: paired outcomes')
    print('PASS lookahead: all 80 trajectories, timing totals, summaries, and paired outcomes')
    if (root / 'compute_budget_protocol.json').exists():
        from benchmarks.analyze_compute_budget import analyze
        computed = analyze(load('compute_budget_protocol.json'), load('compute_budget_runs.json'))
        saved_budget = load('compute_budget_summary.json')
        require(len(computed) == len(saved_budget), 'compute budget: summary count')
        for actual, saved_stat in zip(computed, saved_budget):
            require(actual.keys() == saved_stat.keys(), 'compute budget: summary fields')
            for field, value in actual.items():
                if isinstance(value, (float, int)):
                    close(value, saved_stat[field], f'compute budget/{field}')
                else:
                    require(value == saved_stat[field], f'compute budget/{field}')
        print('PASS compute budget: all trajectories, decision times, optimization rounds, and summaries')
    if (root / 'planning_diagnostics_protocol.json').exists():
        from benchmarks.analyze_planning_diagnostics import analyze as analyze_diagnostics
        diagnostics = analyze_diagnostics(load('planning_diagnostics_protocol.json'),
            load('planning_diagnostics_runs.json'), load('planning_diagnostics_normalization.json'))
        require(diagnostics == load('planning_diagnostics_summary.json'),
                'planning diagnostics: regenerated summary differs')
        print('PASS planning diagnostics: full returned plans, restart selection, prediction depths, and summaries')
    print('Scope: historical raw cache paths and matched-boundary feedback checks are not '
          'revalidated; those raw trajectories were not versioned.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=ROOT)
    validate(parser.parse_args().results_dir)

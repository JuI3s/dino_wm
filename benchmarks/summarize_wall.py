"""Summarize every recorded Wall case and create a figure and illustrative GIF."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'benchmarks/results'
LABELS = {'cem': 'CEM', 'blocked_cem': 'Move-blocked CEM', 'hybrid': 'CEM + proximal'}


def records(folder):
    return json.loads((ROOT / 'demo_outputs' / folder / 'results.json').read_text())['records']


def feedback_results():
    """Fresh paired goals for the execution-interval experiment; no extra tuning."""
    runs = records('wall_feedback')
    protocol = json.loads((OUT / 'wall_feedback_protocol.json').read_text())
    summary = {}
    for method in ('cem', 'mpc1'):
        group = [r for r in runs if r['method'] == method]
        assert sorted(r['seed'] for r in group) == sorted(protocol['seeds'])
        # Both controllers get a check every 5 physical actions in this metric,
        # even when the five-chunk controller does not request feedback then.
        reached = [np.linalg.norm(np.array(r['path'])[5::5] - r['goal'], axis=1).min() < 4.5
                   for r in group]
        summary[method] = dict(n=len(group), successes=sum(r['success'] for r in group),
            any_chunk_successes=int(sum(reached)),
            mean_distance=float(np.mean([r['distance'] for r in group])),
            mean_planning_s=float(np.mean([r['planning_s'] for r in group])),
            mean_chunks=float(np.mean([r['chunks'] for r in group])))
    pairs = {m: {r['seed']: r for r in runs if r['method'] == m} for m in summary}
    summary['paired'] = dict(
        wins=sum(pairs['mpc1'][s]['success'] and not pairs['cem'][s]['success'] for s in pairs['cem']),
        losses=sum(pairs['cem'][s]['success'] and not pairs['mpc1'][s]['success'] for s in pairs['cem']))
    (OUT / 'wall_feedback_summary.json').write_text(json.dumps(summary, indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), layout='constrained')
    colors = ['#486D92', '#31866E']
    labels = ['Execute 5 chunks', 'Execute 1 chunk']
    for i, method in enumerate(('cem', 'mpc1')):
        stat = summary[method]
        axes[0].bar(i, stat['successes']/stat['n']*100, color=colors[i])
        axes[0].text(i, stat['successes']/stat['n']*100+2, f"{stat['successes']}/{stat['n']}", ha='center')
        axes[1].bar(i, stat['mean_planning_s'], color=colors[i])
        axes[1].text(i, stat['mean_planning_s'], f"{stat['mean_planning_s']:.1f} s", ha='center', va='bottom')
    axes[0].set(ylabel='Success (%)', ylim=(0,110), title='Same limit: 75 physical actions')
    axes[1].set(ylabel='Total planning seconds per episode', title='Cost of more frequent feedback')
    for ax in axes:
        ax.set(xticks=range(2), xticklabels=labels)
    fig.suptitle('Pretrained Wall · 20 fresh paired goals · same CEM per replan')
    fig.savefig(OUT / 'wall_feedback.png', dpi=170)
    plt.close(fig)
    rescued = [s for s in pairs['cem'] if not pairs['cem'][s]['success'] and pairs['mpc1'][s]['success']]
    seed = rescued[0] if rescued else next(iter(pairs['cem']))
    comparison_gif('wall_feedback', seed, 'mpc1', 'MPC: execute 1 chunk', OUT / 'wall_feedback.gif')
    summary['illustrative_gif_seed'] = seed
    (OUT / 'wall_feedback_summary.json').write_text(json.dumps(summary, indent=2))
    return runs


def comparison_gif(folder, seed, method, label, destination):
    images = []
    for name in ('cem', method):
        with Image.open(ROOT / f'demo_outputs/{folder}/{name}_{seed}.gif') as im:
            frames = []
            for frame in range(im.n_frames):
                im.seek(frame)
                frames.append(im.convert('RGB').copy())
            images.append(frames)
    output = []
    for index in range(max(map(len, images))):
        frame = Image.new('RGB', (448,270), 'white')
        frame.paste(images[0][min(index,len(images[0])-1)], (0,38))
        frame.paste(images[1][min(index,len(images[1])-1)], (224,38))
        draw = ImageDraw.Draw(frame)
        draw.text((5,4), f'Actual pretrained Wall | seed {seed}', fill='black')
        draw.text((5,20), f'CEM vs {label} | green circle = goal', fill='black')
        output.append(frame)
    output[0].save(destination, save_all=True, append_images=output[1:], duration=90, loop=0)


def main():
    runs = records('wall_holdout')
    protocol = json.loads((OUT / 'wall_protocol.json').read_text())
    for method in LABELS:
        assert sorted(r['seed'] for r in runs if r['method'] == method) == sorted(protocol['seeds']), 'Held-out run is incomplete'
    cache = records('wall_cache')
    extra = ROOT / 'demo_outputs/wall_cache_reverse/results.json'
    if extra.exists():
        cache += json.loads(extra.read_text())['records']
    for r in cache:
        if r['method'] == 'uncached':
            cached = next(s for s in cache if s['method'] == 'cem' and s['seed'] == r['seed'])
            assert r['actions'] == cached['actions'] and r['path'] == cached['path']
    summary = {}
    for method in LABELS:
        group = [r for r in runs if r['method'] == method]
        summary[method] = dict(n=len(group), successes=sum(r['success'] for r in group),
            mean_distance=float(np.mean([r['distance'] for r in group])),
            median_distance=float(np.median([r['distance'] for r in group])),
            mean_planning_s=float(np.mean([r['planning_s'] for r in group])),
            mean_chunks=float(np.mean([r['chunks'] for r in group])))
    times = {m: np.array([r['planning_s'] for r in cache if r['method'] == m]) for m in ('uncached', 'cem')}
    summary['cache'] = dict(n=len(times['cem']), uncached_mean_s=float(times['uncached'].mean()),
        cached_mean_s=float(times['cem'].mean()),
        time_reduction_percent=float(100*(1-times['cem'].mean()/times['uncached'].mean())))
    by_seed = {m: {r['seed']: r for r in runs if r['method'] == m} for m in LABELS}
    # Paired, whole-episode bootstrap: descriptive uncertainty, no tuning on these cases.
    rng = np.random.default_rng(42)
    base = list(by_seed['cem'].values())
    for method in ('blocked_cem', 'hybrid'):
        delta = np.array([by_seed[method][r['seed']]['distance'] - r['distance'] for r in base])
        boot = rng.choice(delta, (10000, len(delta)), replace=True).mean(1)
        summary[method]['mean_distance_change_vs_cem_95ci'] = np.quantile(boot, [.025, .975]).tolist()
        summary[method]['success_wins_vs_cem'] = sum(by_seed[method][r['seed']]['success'] and not r['success'] for r in base)
        summary[method]['success_losses_vs_cem'] = sum(r['success'] and not by_seed[method][r['seed']]['success'] for r in base)
    OUT.mkdir(exist_ok=True)
    (OUT / 'wall_summary.json').write_text(json.dumps(summary, indent=2))
    # Preserve every case in versionable results, without duplicating large trajectories.
    clean = lambda r: {k: v for k, v in r.items() if k not in ('actions', 'path')}
    saved = dict(holdout=[clean(r) for r in runs], cache=[clean(r) for r in cache])
    for key, folder in [('pilot', 'wall_controller_pilot'), ('initial_pilot', 'wall_pilot'),
                        ('feedback_pilot', 'wall_feedback_pilot')]:
        if (ROOT / 'demo_outputs' / folder / 'results.json').exists():
            saved[key] = [clean(r) for r in records(folder)]

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout='constrained')
    colors = ['#486D92', '#C99032', '#31866E']
    axes[0].bar(['Original\nencoding', 'Cached\nencoding'], [times['uncached'].mean(), times['cem'].mean()], color=colors[:2])
    for a,b in zip(times['uncached'], times['cem']):
        axes[0].plot([0,1], [a,b], color='black', alpha=.35, marker='.', linewidth=.6)
    axes[0].set(ylabel='Seconds per plan', title=f"Caching: {summary['cache']['time_reduction_percent']:.1f}% less time")
    labels = ['CEM', 'Move\nblocking', 'CEM +\nproximal']
    for i,method in enumerate(LABELS):
        stat = summary[method]
        axes[1].bar(i, stat['successes']/stat['n']*100, color=colors[i])
        axes[1].text(i, stat['successes']/stat['n']*100+2, f"{stat['successes']}/{stat['n']}", ha='center')
        axes[2].bar(i, stat['mean_distance'], color=colors[i])
    axes[1].set(xticks=range(3), xticklabels=labels, ylim=(0,110), ylabel='Success (%)', title='Held-out Wall episodes')
    axes[2].set(xticks=range(3), xticklabels=labels, ylabel='Final distance (environment units)', title='Mean error, including failures')
    fig.suptitle('Released DINO-WM checkpoint · Wall · Apple M2 Pro · no training', fontsize=13)
    fig.savefig(OUT / 'wall_results.png', dpi=170)
    plt.close(fig)

    # Choose the first held-out baseline failure recovered by another controller.
    # This is explicitly an illustrative selection; the figure reports all cases.
    rescued = [(r['seed'], method) for r in base for method in ('hybrid', 'blocked_cem')
               if not r['success'] and by_seed[method][r['seed']]['success']]
    seed, method = rescued[0] if rescued else (base[0]['seed'], 'hybrid')
    comparison_gif('wall_holdout', seed, method, LABELS[method], OUT / 'wall_comparison.gif')
    summary['illustrative_gif'] = dict(seed=seed, comparison=method, selection='First baseline failure recovered by an alternative, otherwise first case')
    (OUT / 'wall_summary.json').write_text(json.dumps(summary, indent=2))
    if (ROOT / 'demo_outputs/wall_feedback/results.json').exists():
        saved['feedback'] = [clean(r) for r in feedback_results()]
    (OUT / 'wall_runs.json').write_text(json.dumps(saved, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

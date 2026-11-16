"""Regenerate compute-budget figures from complete measured episodes."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from benchmarks.analyze_compute_budget import ROOT, analyze


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol', type=Path, default=ROOT / 'compute_budget_protocol.json')
    p.add_argument('--runs', type=Path, default=ROOT / 'compute_budget_runs.json')
    p.add_argument('--output-dir', type=Path, default=ROOT / 'report_figures')
    a = p.parse_args()
    protocol = json.loads(a.protocol.read_text())
    summary = analyze(protocol, json.loads(a.runs.read_text()))
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir / 'compute_budget_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42})
    hs, bs = protocol['horizons_chunks'], sorted(protocol['budgets_s'])
    colors = ['#426b8c', '#24806b', '#bd6838']
    markers = ['o', 's', '^']
    fig, axs = plt.subplots(2, 1, figsize=(3.35, 4.3), layout='constrained')
    for h, color, marker in zip(hs, colors, markers):
        ss = sorted([s for s in summary if s['horizon_chunks'] == h], key=lambda s: s['budget_s'])
        rates = [100 * s['successes'] / s['n'] for s in ss]
        label = f'{5*h} actions'
        axs[0].plot(bs, rates, marker=marker, color=color, label=label, lw=1.3)
        axs[1].plot([s['mean_call_s'] for s in ss], rates, marker=marker, color=color, lw=1.3)
    axs[0].set(xlabel='Time allowance per decision (s)', ylabel='Goals reached (%)',
               title=f'{len(protocol["seeds"])} paired goals; replan every 5 actions', xticks=bs)
    axs[1].set(xlabel='Actual mean planning time per decision (s)', ylabel='Goals reached (%)',
               title='Same measurements, using actual time')
    fig.legend(*axs[0].get_legend_handles_labels(), loc='outside upper center',
               ncol=3, frameon=False, fontsize=7, title='Lookahead', title_fontsize=7)
    for ax in axs:
        ax.set_ylim(-5, 105)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=.2)
        ax.set_axisbelow(True)
    for ext in ('pdf', 'png'):
        fig.savefig(a.output_dir / f'compute_budget_tradeoff.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)

    fig, axs = plt.subplots(3, 1, figsize=(3.35, 5.35), layout='constrained')
    for h, color, marker in zip(hs, colors, markers):
        ss = sorted([s for s in summary if s['horizon_chunks'] == h], key=lambda s: s['budget_s'])
        label = f'{5*h} actions'
        axs[0].plot(bs, [s['mean_utilization'] * 100 for s in ss], marker=marker, color=color, label=label)
        axs[1].plot(bs, [s['mean_rounds'] for s in ss], marker=marker, color=color)
        axs[2].plot(bs, [s['mean_first_plan_best_cost_ratio'] for s in ss], marker=marker, color=color)
    axs[0].axhline(100, ls='--', color='.5', lw=.8)
    axs[0].set(ylabel='Mean allowance used (%)', title='Budget usage')
    fig.legend(*axs[0].get_legend_handles_labels(), loc='outside upper center',
               ncol=3, frameon=False, fontsize=7, title='Lookahead', title_fontsize=7)
    axs[1].set(ylabel='CEM rounds / decision', yscale='log', title='Search effort')
    axs[2].set(ylabel='Best cost / first-round cost', title='First-decision optimization', ylim=(0, 1.08))
    for ax in axs:
        ax.set_xlabel('Time allowance per decision (s)')
        ax.set_xticks(bs)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=.2)
        ax.set_axisbelow(True)
    for ext in ('pdf', 'png'):
        fig.savefig(a.output_dir / f'compute_budget_diagnostics.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Validated {len(protocol["seeds"])*len(hs)*len(bs)} runs; saved two figures and summary to {a.output_dir}')


if __name__ == '__main__':
    main()

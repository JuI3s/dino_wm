"""Plot model-error and optimizer diagnostics from complete measured records."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from benchmarks.analyze_planning_diagnostics import ROOT,analyze


def finish(fig,axes,out,stem):
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(alpha=.2);ax.set_axisbelow(True)
    for ext in ['pdf','png']:fig.savefig(out/f'{stem}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',type=Path,default=ROOT/'planning_diagnostics_protocol.json')
    p.add_argument('--runs',type=Path,default=ROOT/'planning_diagnostics_runs.json')
    p.add_argument('--normalization',type=Path,default=ROOT/'planning_diagnostics_normalization.json')
    p.add_argument('--output-dir',type=Path,default=ROOT/'report_figures')
    a=p.parse_args()
    protocol=json.loads(a.protocol.read_text());rows=json.loads(a.runs.read_text())
    norm=json.loads(a.normalization.read_text())
    summary=analyze(protocol,rows,norm);out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    (out/'planning_diagnostics_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    plt.rcParams.update({'font.size':8,'pdf.fonttype':42})
    fig,axs=plt.subplots(2,1,figsize=(3.35,4.25),layout='constrained')
    for ax,family,title in zip(axs,['random','baseline_cem'],['Random action sequences','CEM-selected 40-action plans']):
        ss=[s for s in summary['prediction_errors'] if s['family']==family]
        x=[s['physical_actions'] for s in ss]
        for mode,label,color,marker in [('free','Uninterrupted','#bd6838','o'),('refreshed','Refreshed each chunk','#24806b','s')]:
            values=[s[f'{mode}_mse'] for s in ss]
            ax.plot(x,[v['mean'] for v in values],label=label,color=color,marker=marker,ms=3,lw=1.2)
            ax.fill_between(x,[v['ci95'][0] for v in values],[v['ci95'][1] for v in values],color=color,alpha=.12,lw=0)
        ax.set(xlabel='Prediction depth (physical actions)',ylabel='Feature prediction MSE',title=title,xticks=[5,15,25,40])
        ax.set_ylim(bottom=0)
    ymax=max(ax.get_ylim()[1] for ax in axs)
    for ax in axs:ax.set_ylim(0,ymax)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='outside upper center',frameon=False,ncol=1,fontsize=7,title=f"{summary['goals']} paired goals",title_fontsize=7)
    finish(fig,axs,out,'prediction_error_diagnostic')

    fig,axs=plt.subplots(2,1,figsize=(3.35,4.15),layout='constrained')
    names=['baseline','wider','deeper','restarts'];labels=['Baseline','Wider','Deeper','4 starts']
    for ax,h in zip(axs,[5,8]):
        ss=[next(s for s in summary['settings'] if s['horizon_chunks']==h and s['setting']==name) for name in names]
        for j,(field,label,color) in enumerate([('predicted','Predicted cost','#426b8c'),('realized','Realized cost','#bd6838')]):
            ax.bar([i+(j-.5)*.34 for i in range(4)],[s[f'mean_{field}_cost'] for s in ss],width=.32,color=color,label=label)
        ax.set(xticks=range(4),xticklabels=labels,ylabel='Mean terminal feature cost',title=f'{h*5}-action lookahead')
        ax.set_ylim(bottom=0)
        ax.tick_params(axis='x',labelsize=7)
    ymax=max(ax.get_ylim()[1] for ax in axs)
    for ax in axs:ax.set_ylim(0,ymax)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='outside upper center',frameon=False,ncol=2,fontsize=7,title=f"{summary['goals']} paired goals",title_fontsize=7)
    finish(fig,axs,out,'cem_search_diagnostic')

    fig,axs=plt.subplots(2,1,figsize=(3.35,4.5),layout='constrained')
    names=['baseline','oracle_baseline','deeper','oracle_deeper']
    labels=['Learned\n4 rounds','Simulator\n4 rounds','Learned\n16 rounds','Simulator\n16 rounds']
    for j,(h,color) in enumerate([(5,'#24806b'),(8,'#426b8c')]):
        ss=[next(s for s in summary['settings'] if s['horizon_chunks']==h and s['setting']==name) for name in names]
        x=[i+(j-.5)*.34 for i in range(4)]
        axs[0].bar(x,[s['mean_realized_cost'] for s in ss],width=.32,color=color,label=f'{h*5} actions')
        bars=axs[1].bar(x,[100*s['successes']/s['n'] for s in ss],width=.32,color=color)
        for bar,s in zip(bars,ss):
            axs[1].text(bar.get_x()+bar.get_width()/2,bar.get_height()+2,f"{s['successes']}/{s['n']}",ha='center',fontsize=5.8)
    axs[0].set(ylabel='Mean realized feature cost',title='Returned plans executed in full')
    axs[1].set(ylabel='Goals reached at plan end (%)',ylim=(0,110),yticks=[0,25,50,75,100])
    for ax in axs:ax.set_xticks(range(4),labels,fontsize=6.5)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='outside upper center',frameon=False,ncol=2,fontsize=7,title='Lookahead',title_fontsize=7)
    finish(fig,axs,out,'simulator_oracle_diagnostic')
    print(f"Audited {summary['goals']} goals and {summary['primary_outcomes']} primary outcomes; saved three figures.")


if __name__=='__main__':main()

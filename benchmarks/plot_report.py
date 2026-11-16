"""Plot versioned Wall metrics; run python -m benchmarks.plot_report.

No simulator, checkpoint, or ignored raw trajectories required.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT = Path(__file__).resolve().parent / 'results'
OUT = ROOT / 'report_figures'
COLUMN = False
COLORS = ['#426b8c', '#b68129', '#24806b']
def load(name): return json.loads((ROOT/name).read_text())
def finish(fig, axes, name):
    if COLUMN: name += '_column'
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',color='#e0e4e7',linewidth=.5)
        ax.set_axisbelow(True)
    for ext in ('pdf','png'): fig.savefig(OUT/f'{name}.{ext}',dpi=250,bbox_inches='tight')
    plt.close(fig)
def bars(ax, values, labels, annotations, colors):
    ax.bar(range(len(values)),values,color=colors,width=.58)
    ax.set_xticks(range(len(values)),labels)
    for i,(v,t) in enumerate(zip(values,annotations)):
        ax.annotate(t,(i,v),xytext=(0,4),textcoords='offset points',ha='center',fontsize=8)
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'pdf.fonttype':42})
    runs=load('wall_runs.json'); feedback=load('wall_feedback_summary.json'); summary=load('wall_summary.json')
    for key,methods,stats in [('feedback',('cem','mpc1'),feedback),('holdout',('cem','blocked_cem','hybrid'),summary)]:
        for m in methods:
            r=[x for x in runs[key] if x['method']==m]
            assert len(r)==stats[m]['n'] and sum(x['success'] for x in r)==stats[m]['successes']
            assert np.isclose(np.mean([x['planning_s'] for x in r]),stats[m]['mean_planning_s'])
    fig,ax=plt.subplots(2 if COLUMN else 1,1 if COLUMN else 2,figsize=(3.35,3.6) if COLUMN else (7,2.05),layout='constrained')
    methods=('cem','mpc1'); labels=['Every 5 chunks','Every 1 chunk']
    bars(ax[0],[100*feedback[m]['successes']/feedback[m]['n'] for m in methods],labels,[f"{feedback[m]['successes']}/20" for m in methods],[COLORS[0],COLORS[2]])
    ax[0].set(ylabel='Success (%)',ylim=(0,103),title='More feedback: +25 percentage points')
    times=[feedback[m]['mean_planning_s'] for m in methods]
    bars(ax[1],times,labels,[f'{v:.2f} s' for v in times],[COLORS[0],COLORS[2]])
    ax[1].set(ylabel='Total planning time (s/episode)',ylim=(0,22),title='Cost: 3.19 times the planning time')
    finish(fig,ax,'feedback_tradeoff')
    pairs={m:{r['seed']:r['planning_s'] for r in runs['cache'] if r['method']==m} for m in ('uncached','cem')}
    assert set(pairs['cem'])==set(pairs['uncached']) and len(pairs['cem'])==8
    seeds=sorted(pairs['cem']); u=np.array([pairs['uncached'][s] for s in seeds]); c=np.array([pairs['cem'][s] for s in seeds])
    assert np.isclose(u.mean(),summary['cache']['uncached_mean_s']) and np.isclose(c.mean(),summary['cache']['cached_mean_s'])
    fig,ax=plt.subplots(2 if COLUMN else 1,1 if COLUMN else 2,figsize=(3.35,3.6) if COLUMN else (7,2.05),layout='constrained')
    for a,b in zip(u,c):ax[0].plot([0,1],[a,b],color=COLORS[0],alpha=.4,marker='o',markersize=3,linewidth=.8)
    ax[0].plot([0,1],[u.mean(),c.mean()],color=COLORS[2],marker='D',linewidth=2,label='Mean')
    ax[0].set_xticks([0,1],['Uncached','Cached']);ax[0].legend(frameon=False,fontsize=7)
    ax[0].set(ylabel='Planning time (s/plan)',title='Eight paired goals')
    bars(ax[1],[u.mean(),c.mean()],['Uncached','Cached'],[f'{u.mean():.3f} s',f'{c.mean():.3f} s'],[COLORS[0],COLORS[2]])
    ax[1].set(ylabel='Mean planning time (s/plan)',ylim=(0,3.25),title='17.0% less planning time')
    finish(fig,ax,'caching_pairs')
    fig,ax=plt.subplots(2 if COLUMN else 1,1 if COLUMN else 2,figsize=(3.35,3.6) if COLUMN else (7,2.05),layout='constrained')
    methods=('cem','blocked_cem','hybrid');labels=['CEM','Move-blocked','CEM + proximal']
    bars(ax[0],[100*summary[m]['successes']/summary[m]['n'] for m in methods],labels,[f"{summary[m]['successes']}/20" for m in methods],COLORS)
    ax[0].set(ylabel='Success (%)',ylim=(0,100),title='Neither variant improves success')
    base={r['seed']:r for r in runs['holdout'] if r['method']=='cem'}
    for i,m in enumerate(methods[1:]):
        rows=sorted([r for r in runs['holdout'] if r['method']==m],key=lambda r:r['seed'])
        delta=np.array([r['distance']-base[r['seed']]['distance'] for r in rows])
        ax[1].scatter(i+np.linspace(-.12,.12,len(delta)),delta,s=12,alpha=.6,color=COLORS[i+1],edgecolor='none')
        ax[1].plot([i-.16,i+.16],[delta.mean()]*2,color='black',linewidth=1.7)
    ax[1].axhline(0,color=COLORS[0],linestyle='--',linewidth=.8)
    ax[1].set_xticks([0,1],labels[1:]);ax[1].set(ylabel='Distance minus paired CEM',title='All 20 cases; lower is better')
    finish(fig,ax,'optimizer_comparison')
    print('Generated three PDF/PNG pairs:', OUT)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--column',action='store_true',help='Stack panels for a two-column paper')
    parser.add_argument('--output-dir', type=Path, default=OUT, help='Destination for regenerated figures')
    args=parser.parse_args()
    COLUMN=args.column
    OUT=args.output_dir
    main()

"""Validate and plot the completed horizon sweep from versioned results."""
import argparse, json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent/'results'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=ROOT/'lookahead_protocol.json')
    parser.add_argument('--runs', type=Path, default=ROOT/'lookahead_runs.json')
    parser.add_argument('--output-dir', type=Path, help='Write figures and summary here without changing saved evidence')
    args=parser.parse_args()
    out=args.output_dir if args.output_dir is not None else ROOT/'report_figures'
    out.mkdir(parents=True, exist_ok=True)
    protocol=json.loads(args.protocol.read_text())
    rows=json.loads(args.runs.read_text())
    hs=protocol['horizons_chunks'];seeds=protocol['seeds'];summary=[]
    assert len(rows)==len(hs)*len(seeds)
    pairs={}
    for h in hs:
        rs=[r for r in rows if r['horizon']==h]
        assert len(rs)==len(seeds) and sorted(r['seed'] for r in rs)==sorted(seeds)
        pairs[h]={r['seed']:r for r in rs}
        for r in rs:
            assert r['execute_chunks']==1 and r['chunks']<=15
            assert len(r['history'])==r['chunks']==r['replans']
            assert len(r['actions'])==5*r['chunks'] and len(r['path'])==len(r['actions'])+1
            assert np.isfinite(np.array(r['path'])).all() and np.isfinite(np.array(r['actions'])).all()
            assert r['success']==(r['distance']<4.5)
            assert math.isclose(float(np.linalg.norm(np.array(r['path'][-1])-r['goal'])),r['distance'],rel_tol=1e-5,abs_tol=1e-5)
            assert math.isclose(sum(t['planning_s'] for t in r['history']),r['planning_s'],rel_tol=1e-10)
        summary.append(dict(horizon_chunks=h,lookahead_actions=h*5,n=len(rs),successes=sum(r['success'] for r in rs),mean_planning_s=float(np.mean([r['planning_s'] for r in rs])),mean_distance=float(np.mean([r['distance'] for r in rs])),mean_replans=float(np.mean([r['replans'] for r in rs])),pooled_seconds_per_plan=sum(r['planning_s'] for r in rs)/sum(r['replans'] for r in rs)))
    for s in summary:
        h=s['horizon_chunks']
        s['success_wins_vs_h5']=sum(pairs[h][seed]['success'] and not pairs[5][seed]['success'] for seed in seeds)
        s['success_losses_vs_h5']=sum(not pairs[h][seed]['success'] and pairs[5][seed]['success'] for seed in seeds)
    for seed in seeds:
        for h in hs:
            assert pairs[h][seed]['start']==pairs[hs[0]][seed]['start']
            assert pairs[h][seed]['goal']==pairs[hs[0]][seed]['goal']
    summary_path=(out if args.output_dir is not None else ROOT)/'lookahead_summary.json'
    summary_path.write_text(json.dumps(summary,indent=2))
    plt.rcParams.update({'font.size':8,'pdf.fonttype':42})
    fig,axs=plt.subplots(2,1,figsize=(3.35,3.9),layout='constrained')
    rate=np.array([100*s['successes']/s['n'] for s in summary]);look=[s['lookahead_actions'] for s in summary];times=[s['mean_planning_s'] for s in summary]
    axs[0].plot(look,rate,'o-',color='#24806b',lw=1.3)
    axs[0].set(xlabel='Lookahead (physical actions)',ylabel='Goals reached (%)',ylim=(-5,110),xticks=look,title=f'{len(seeds)} new goals; replan every 5 actions')
    for x,y,s in zip(look,rate,summary):axs[0].annotate(f"{s['successes']}/{s['n']}",(x,y),xytext=(0,8),textcoords='offset points',ha='center',fontsize=7)
    axs[1].plot(times,rate,'o-',color='#426b8c',lw=1.3)
    axs[1].set(xlabel='Mean total planning time (s/episode)',ylabel='Goals reached (%)',ylim=(-5,110),title='Success versus planning time')
    for i,(x,y,h) in enumerate(zip(times,rate,look)):
        axs[1].annotate(f'{h} actions',(x,y),xytext=(3 if i<3 else -3,9 if i==2 else -14),textcoords='offset points',ha='left' if i<3 else 'right',fontsize=7)
    for ax in axs:
        ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.2);ax.set_axisbelow(True);ax.margins(x=.08);ax.set_yticks([0,25,50,75,100])
    for ext in ['pdf','png']:fig.savefig(out/f'lookahead_tradeoff.{ext}',dpi=300,bbox_inches='tight')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()

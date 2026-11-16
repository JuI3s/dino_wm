"""Audit single-plan diagnostic evidence and summarize paired outcomes."""
import argparse
import json
import math
import random
import statistics
from pathlib import Path
from benchmarks.validate_results import require, close

ROOT=Path(__file__).resolve().parent/'results'
SETTINGS=['baseline','wider','deeper','restarts','oracle_baseline','oracle_deeper']
RAW={'baseline','wider','deeper','oracle_baseline','oracle_deeper','restart_1','restart_2','restart_3'}


def mean_ci(values, seed=60501):
    rng=random.Random(seed);n=len(values)
    means=sorted(statistics.fmean(values[rng.randrange(n)] for _ in range(n)) for _ in range(2000))
    return dict(mean=statistics.fmean(values), ci95=[means[49],means[1949]])


def validate_plan(r,h,start,goal,norm=None):
    require(len(r['actions_normalized'])==h and all(len(a)==10 for a in r['actions_normalized']), 'diagnostic: normalized action shape')
    require(len(r['actions'])==5*h and len(r['path'])==5*h+1, 'diagnostic: full plan length')
    require(r['path'][0]==start, 'diagnostic: initial state')
    require(all(len(a)==2 and all(math.isfinite(v) for v in a) for k in ['actions','path'] for a in r[k]), 'diagnostic: nonfinite or malformed trajectory')
    if norm:
        flat=[a[j:j+2] for a in r['actions_normalized'] for j in range(0,10,2)]
        for normalized,physical in zip(flat,r['actions']):
            for d in range(2):
                close(normalized[d]*norm['action_std'][d]+norm['action_mean'][d],physical[d], 'diagnostic: action normalization',1e-6)
    distances=[math.dist(a,goal) for a in r['path']]
    close(distances[-1],r['distance'],'diagnostic: terminal distance',1e-5)
    close(distances[5],r['first_chunk_distance'],'diagnostic: first action chunk',1e-5)
    close(min(distances[5::5]),r['best_boundary_distance'],'diagnostic: best boundary',1e-5)
    require(r['success']==(r['distance']<4.5),'diagnostic: success flag')
    for field,component in [('predicted_cost','predicted_goal_cost'),('realized_cost','realized_goal_cost'),('prediction_mse','terminal_prediction_mse')]:
        value=sum(r['components'][k][component] for k in ['visual','proprio'])
        close(value,r[field],f'diagnostic: {field}')
        require(math.isfinite(value) and value>=0,'diagnostic: invalid feature cost')
    if 'trace' in r:
        require(len(r['trace'])==r['rounds'] and r['candidate_evaluations']==r['rounds']*r['samples'],'diagnostic: work count')
        for i,t in enumerate(r['trace'],1):
            require(t['round']==i and math.isfinite(t['round_s']) and t['round_s']>0,'diagnostic: round trace')
            require(math.isfinite(t['best_sample_cost']) and t['best_sample_cost']>=0,'diagnostic: sampled cost')
    if 'error_curve' in r:
        require(len(r['error_curve'])==h,'diagnostic: error-curve length')
        for i,t in enumerate(r['error_curve'],1):
            require(t['chunk']==i and t['physical_actions']==5*i,'diagnostic: prediction-depth alignment')
            for mode in ['free','refreshed']:
                parts=[t[f'{mode}_{k}_mse'] for k in ['visual','proprio']]
                require(all(math.isfinite(v) and v>=0 for v in parts),'diagnostic: invalid error')
                close(sum(parts),t[f'{mode}_mse'],'diagnostic: summed error')
        close(r['error_curve'][0]['free_mse'],r['error_curve'][0]['refreshed_mse'],'diagnostic: first-step agreement',1e-5)
        close(r['error_curve'][-1]['free_mse'],r['prediction_mse'],'diagnostic: final error agreement',1e-6)


def analyze(protocol,rows,norm=None):
    seeds=protocol['seeds'];hs=sorted(protocol['horizons_chunks'])
    require(len(rows)==len(seeds) and sorted(r['seed'] for r in rows)==sorted(seeds),'diagnostic: missing, duplicate or unexpected goals')
    indexed={r['seed']:r for r in rows};grouped={}
    for seed in seeds:
        row=indexed[seed]
        require(sorted(h['horizon_chunks'] for h in row['horizons'])==hs,'diagnostic: horizons')
        for hrow in row['horizons']:
            h=hrow['horizon_chunks'];rs=hrow['results']
            require(set(rs)==RAW,'diagnostic: missing or unexpected settings')
            for name,r in rs.items():
                expected_name='baseline' if name.startswith('restart_') else name
                expected=protocol['settings'][expected_name]
                require(r['samples']==expected['samples'] and r['rounds']==expected['rounds'],'diagnostic: settings changed')
                restart=int(name[-1]) if name.startswith('restart_') else 0
                require(r['optimizer_seed']==seed+1000003*restart,'diagnostic: optimizer seed')
                validate_plan(r,h,row['start'],row['goal'],norm)
            require(rs['baseline']['trace']==rs['deeper']['trace'][:4],'diagnostic: learned shared prefix')
            require(rs['oracle_baseline']['trace']==rs['oracle_deeper']['trace'][:4],'diagnostic: oracle shared prefix')
            pool=['baseline','restart_1','restart_2','restart_3']
            selected=min(pool,key=lambda name:rs[name]['predicted_cost'])
            require(selected==hrow['restarts_selected'],'diagnostic: restart selection uses wrong cost')
            for setting in SETTINGS:
                r=rs[selected] if setting=='restarts' else rs[setting]
                grouped.setdefault((h,setting),{})[seed]=r
        validate_plan(row['random_sequence'],8,row['start'],row['goal'],norm)
    settings=[]
    for h in hs:
        for setting in SETTINGS:
            rs=list(grouped[h,setting].values());base=grouped[h,'baseline']
            stat=dict(horizon_chunks=h,lookahead_actions=5*h,setting=setting,n=len(rs),successes=sum(r['success'] for r in rs))
            for field in ['predicted_cost','realized_cost','prediction_mse','distance','first_chunk_distance','best_boundary_distance']:
                stat['mean_'+field]=statistics.fmean(r[field] for r in rs)
                stat['median_'+field]=statistics.median(r[field] for r in rs)
            stat['mean_optimism_gap']=statistics.fmean(r['realized_cost']-r['predicted_cost'] for r in rs)
            stat['mean_first_chunk_progress']=statistics.fmean(math.dist(indexed[s]['start'],indexed[s]['goal'])-r['first_chunk_distance'] for s,r in grouped[h,setting].items())
            stat['wins_vs_baseline']=sum(r['success'] and not base[s]['success'] for s,r in grouped[h,setting].items())
            stat['losses_vs_baseline']=sum(not r['success'] and base[s]['success'] for s,r in grouped[h,setting].items())
            settings.append(stat)
    comparisons=[]
    for h in hs:
        for a,b in [('wider','baseline'),('deeper','baseline'),('restarts','baseline'),('oracle_baseline','baseline'),('oracle_deeper','deeper'),('oracle_deeper','oracle_baseline')]:
            aa,bb=grouped[h,a],grouped[h,b]
            out=dict(horizon_chunks=h,method=a,reference=b,n=len(seeds))
            for field in ['predicted_cost','realized_cost','distance']:
                out[field+'_difference']=mean_ci([aa[s][field]-bb[s][field] for s in seeds])
            out['optimism_gap_difference']=mean_ci([(aa[s]['realized_cost']-aa[s]['predicted_cost'])-(bb[s]['realized_cost']-bb[s]['predicted_cost']) for s in seeds])
            out['predicted_improves_realized_worsens']=sum(aa[s]['predicted_cost']<bb[s]['predicted_cost']-1e-8 and aa[s]['realized_cost']>bb[s]['realized_cost']+1e-8 for s in seeds)
            out['realized_improves_distance_worsens']=sum(aa[s]['realized_cost']<bb[s]['realized_cost']-1e-8 and aa[s]['distance']>bb[s]['distance']+1e-8 for s in seeds)
            out['success_wins']=sum(aa[s]['success'] and not bb[s]['success'] for s in seeds)
            out['success_losses']=sum(not aa[s]['success'] and bb[s]['success'] for s in seeds)
            comparisons.append(out)
    errors=[]
    for family in ['random','baseline_cem']:
        curves=[indexed[s]['random_sequence']['error_curve'] if family=='random' else grouped[8,'baseline'][s]['error_curve'] for s in seeds]
        for i in range(8):
            stat=dict(family=family,chunk=i+1,physical_actions=5*(i+1),n=len(seeds))
            for field in ['free_mse','refreshed_mse','free_visual_mse','refreshed_visual_mse','free_proprio_mse','refreshed_proprio_mse']:
                stat[field]=mean_ci([c[i][field] for c in curves])
            stat['paired_free_minus_refreshed']=mean_ci([c[i]['free_mse']-c[i]['refreshed_mse'] for c in curves])
            errors.append(stat)
    interactions=[]
    for learned,oracle in [('baseline','oracle_baseline'),('deeper','oracle_deeper')]:
        row=dict(learned=learned,oracle=oracle,
                 formula='(learned H40 - learned H25) - (simulator H40 - simulator H25)')
        for field in ['realized_cost','distance','success']:
            differences=[(float(grouped[8,learned][s][field])-float(grouped[5,learned][s][field]))-
                         (float(grouped[8,oracle][s][field])-float(grouped[5,oracle][s][field])) for s in seeds]
            row[field+'_horizon_interaction']=mean_ci(differences)
        interactions.append(row)
    return dict(settings=settings,comparisons=comparisons,prediction_errors=errors,horizon_interactions=interactions,
                bootstrap=dict(resamples=2000,seed=60501,unit='paired goal',interval='percentile 95%; exploratory, no multiplicity adjustment'),
                goals=len(seeds),primary_outcomes=len(seeds)*len(hs)*len(SETTINGS),
                recorded_returned_plans=len(seeds)*len(hs)*len(RAW),random_sequences=len(seeds))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',type=Path,default=ROOT/'planning_diagnostics_protocol.json')
    p.add_argument('--runs',type=Path,default=ROOT/'planning_diagnostics_runs.json')
    p.add_argument('--normalization',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    norm=json.loads(a.normalization.read_text()) if a.normalization else None
    s=analyze(json.loads(a.protocol.read_text()),json.loads(a.runs.read_text()),norm)
    if a.output:a.output.write_text(json.dumps(s,indent=2)+'\n')
    print(json.dumps(s,indent=2))


if __name__=='__main__':main()

"""Measure lookahead versus compute: python -m benchmarks.lookahead_sweep --assets PATH --output PATH."""
import argparse, contextlib, json, platform, os
from pathlib import Path
from types import SimpleNamespace
import torch
from benchmarks.wall_control import load, warmup, episode, DINO_REV

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--episodes',type=int,default=20);p.add_argument('--device',default='mps')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);hs=[1,3,5,8]
    protocol=dict(horizons_chunks=hs,physical_actions_per_chunk=5,seeds=[30001+99*i for i in range(a.episodes)],execute_chunks=1,max_chunks=15,samples=32,elites=8,iters=4,cache=True,selection='Fresh fixed goals. Horizon order rotates across goals. No outcome-dependent tuning.',cost='terminal visual plus proprioceptive MSE',device=a.device,torch_version=torch.__version__,mps_fallback=os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK','0'),platform=platform.platform(),dino_revision=DINO_REV,note='Equal candidates and iterations, not equal compute. All horizons measured in this environment.')
    pp=a.output/'protocol.json'
    if pp.exists():assert json.loads(pp.read_text())==protocol
    else:pp.write_text(json.dumps(protocol,indent=2))
    rf=a.output/'runs.json';rows=json.loads(rf.read_text()) if rf.exists() else [];done={(r['seed'],r['horizon']) for r in rows}
    torch.set_num_threads(4);wm,pre,frameskip,cfg=load(a.assets,a.device)
    s=SimpleNamespace(device=a.device,samples=32,elites=8,iters=4,take=1,max_chunks=15,gain=1.,methods=['cem'],horizon=1,grad_steps=10,lr=10.,effort=.001,smooth=.01)
    for h in hs:s.horizon=h;warmup(wm,s,2*frameskip)
    print('WARMUP COMPLETE',flush=True)
    for i,seed in enumerate(protocol['seeds']):
        for h in hs[i%4:]+hs[:i%4]:
            if (seed,h) in done:continue
            s.horizon=h;s.output=a.output/f'h{h}';s.output.mkdir(exist_ok=True)
            with (a.output/'episode_log.txt').open('a') as log,contextlib.redirect_stdout(log):r=episode(wm,pre,frameskip,cfg,s,'cem',seed)
            r['horizon']=h;r['replans']=len(r['history']);rows.append(r)
            temp=rf.with_suffix('.tmp');temp.write_text(json.dumps(rows,indent=2));temp.replace(rf)
            print(f"{len(rows)}/{4*a.episodes}: seed={seed} H={h}, success={r['success']}, distance={r['distance']:.2f}, planning={r['planning_s']:.2f}s",flush=True)
if __name__=='__main__':main()

"""Check diagnostic CEM equivalence and exact simulator replay."""
import copy
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from examples.cache_observation import tiny_world
from planning.cem import CEMPlanner
from planning.objectives import create_objective_fn
from benchmarks.planning_diagnostics import Diagnostics,cem_search,feature_cost
from benchmarks.wall_control import WallEnvWrapper,DEFAULT_CFG


class DiagnosticTests(unittest.TestCase):
    def test_cem_snapshots_match_original_planner(self):
        torch.set_num_threads(1);torch.manual_seed(3)
        wm=tiny_world(1)
        # Tiny world expects two action dimensions. Wrap its rollout to use a
        # fixed projection, while both planners still optimize ten variables.
        rollout=wm.rollout_from_latent
        wm.rollout_from_latent=lambda z,a:rollout(z,a[...,:2])
        obs={'visual':torch.randn(1,1,3,16,16),'proprio':torch.randn(1,1,2)}
        goal={k:torch.randn_like(v) for k,v in obs.items()}
        z=wm.encode_obs(obs);zg=wm.encode_obs(goal)
        def score(a):
            pred,_=wm.rollout_from_latent({k:v.expand(len(a),*v.shape[1:]) for k,v in z.items()},a)
            return feature_cost({k:v[:,-1:] for k,v in pred.items()},zg)
        actual=cem_search(score,5,32,8,77,'cpu',[4,8])
        for n in [4,8]:
            planner=CEMPlanner(horizon=5,topk=8,num_samples=32,var_scale=1,opt_steps=n,
                eval_every=1,wm=wm,action_dim=10,objective_fn=create_objective_fn(1,2),cache_obs=True,
                preprocessor=SimpleNamespace(transform_obs=lambda x:x),evaluator=None,
                wandb_run=SimpleNamespace(log=lambda *a:None),log_filename=None)
            torch.manual_seed(77);expected=planner.plan(obs,goal)[0][0]
            torch.testing.assert_close(torch.tensor(actual[n]['actions_normalized']),expected)

    def test_error_curve_separates_accumulation_from_one_step_error(self):
        d=Diagnostics.__new__(Diagnostics);d.device='cpu'
        def path(start,actions):
            physical=torch.tensor(actions).reshape(-1,2)
            states=torch.cat([torch.tensor(start)[None],torch.tensor(start)[None]+2*physical.cumsum(0)])
            return states,physical
        d.path=path
        d.render=lambda state: {'visual':state.numpy(),'proprio':state.numpy()}
        d.encode=lambda obs: {k:torch.tensor(np.stack([o[k] for o in obs]))[:,None] for k in ['visual','proprio']}
        def rollout(initial,actions):
            delta=2*actions.reshape(len(actions),-1,5,2).sum(2)+.1
            result={k:torch.cat([v,v+delta.cumsum(1)],dim=1) for k,v in initial.items()}
            return result,None
        d.wm=SimpleNamespace(rollout_from_latent=rollout)
        start=np.array([20.,20.],dtype=np.float32);goal=np.array([30.,30.],dtype=np.float32)
        initial=d.encode([d.render(torch.tensor(start))]);target=d.encode([d.render(torch.tensor(goal))])
        row=d.error_curve({'actions_normalized':torch.zeros(8,10).tolist()},initial,target,start,goal)
        for i,t in enumerate(row['error_curve'],1):
            self.assertAlmostEqual(t['free_mse'],.02*i*i,places=4)
            self.assertAlmostEqual(t['refreshed_mse'],.02,places=4)

    def test_deferred_rendering_matches_regular_simulator(self):
        torch.set_num_threads(1)
        cfg=copy.deepcopy(DEFAULT_CFG)
        pre=SimpleNamespace(denormalize_actions=lambda x:x)
        d=Diagnostics(None,pre,cfg,'cpu')
        regular=WallEnvWrapper(wall_config=copy.deepcopy(cfg))
        for seed in [99002,99003]:
            start,_=regular.sample_random_init_goal_states(seed)
            for scale in [1.,4.]:
                generator=torch.Generator().manual_seed(seed)
                actions=torch.randn(8,10,generator=generator)*scale
                expected_obs,expected_path=regular.rollout(seed,start,actions.reshape(-1,2))
                path,_=d.path(start,actions)
                np.testing.assert_allclose(path,expected_path,rtol=0,atol=0)
                terminal=d.render(path[-1])
                for key in terminal:
                    np.testing.assert_allclose(terminal[key],expected_obs[key][-1],rtol=0,atol=0)


if __name__=='__main__':unittest.main()

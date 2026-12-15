"""Figure 4b for DAN (PPO): trajectory entropy and solution diversity, same definitions as ../../diversity.py.
Uses the DAN authors' sampling loop (test_trained_model.py) and records the policy entropy and actions.
Run from baselines/dan_run:
  python diversity_dan.py --device cuda --data_source SD1 --test_data 10x5 --model_source SD1 --test_model 10x5
Writes test_results/diversity_10x5.json.
"""
import json
import os
import sys
import numpy as np
import torch
from tqdm import tqdm
from params import configs
from common_utils import setup_seed
from data_utils import pack_data_from_config
from model.PPO import PPO_initialize
from fjsp_env_same_op_nums import FJSPEnvForSameOpNums

device = torch.device(configs.device)


def main():
    setup_seed(configs.seed_test)
    ppo = PPO_initialize()
    path = f'./trained_network/{configs.model_source}/{configs.test_model[0]}.pth'
    ppo.policy.load_state_dict(torch.load(path, map_location=device))
    ppo.policy.eval()
    data, name = pack_data_from_config(configs.data_source, configs.test_data)[0]
    S = configs.sample_times
    n_j = data[0][0].shape[0]
    n_m = data[1][0].shape[1]
    env = FJSPEnvForSameOpNums(n_j, n_m)

    ents, divs = [], []
    for i in tqdm(range(len(data[0])), file=sys.stdout):
        state = env.set_initial_data(np.tile(data[0][i][None], (S, 1)), np.tile(data[1][i][None], (S, 1, 1)))
        ent = torch.zeros(S, device=device)
        acts = []
        while True:
            with torch.no_grad():
                pi, _ = ppo.policy(fea_j=state.fea_j_tensor, op_mask=state.op_mask_tensor,
                                   candidate=state.candidate_tensor, fea_m=state.fea_m_tensor,
                                   mch_mask=state.mch_mask_tensor, comp_idx=state.comp_idx_tensor,
                                   dynamic_pair_mask=state.dynamic_pair_mask_tensor,
                                   fea_pairs=state.fea_pairs_tensor)
            ent += -torch.where(pi > 0, pi * torch.log(pi.clamp_min(1e-30)), torch.zeros_like(pi)).sum(-1)
            a = torch.distributions.Categorical(pi).sample()
            acts.append(a.cpu().numpy())
            state, _, done = env.step(a.cpu().numpy())
            if done.all():
                break
        ents += list(ent.cpu().numpy())
        seqs = np.stack(acts, 1)
        divs.append(100 * len({s.tobytes() for s in seqs}) / S)

    res = dict(method='DAN (PPO)', model=path, samples=S, instances=len(divs),
               trajectory_entropy=float(np.mean(ents)), solution_diversity=float(np.mean(divs)))
    os.makedirs('./test_results', exist_ok=True)
    out = f'./test_results/diversity_{name}.json'
    json.dump(res, open(out, 'w'), indent=1)
    print(res, '->', out)


if __name__ == '__main__':
    main()

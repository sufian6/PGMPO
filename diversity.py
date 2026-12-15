"""Figure 4b for PGMPO: trajectory entropy and solution diversity on the SD1 10x5 test set.

Per instance, 100 schedules are sampled (bit vectors drawn from the C trained ones, as in evaluate.py).
  trajectory entropy = sum over the decisions of a schedule of H(pi(.|s_t)), averaged over all schedules
  solution diversity = distinct action sequences / schedules sampled, in %, averaged over instances
Writes <ckpt folder>/diversity_10x5.json; baselines/dan_run/diversity_dan.py writes the same for DAN (PPO).
"""
import argparse, json, os
import numpy as np
import torch
from tqdm import tqdm
from fjsp_env import FJSPEnv, load_dir
from model import Policy, bit_vectors, to_torch


@torch.no_grad()
def sample(model, env, z, dev):
    ent = torch.zeros(env.E, device=dev)
    actions = []
    while not env.done.all():
        idx = np.where(~env.done)[0]
        lp = torch.log_softmax(model(to_torch(env.obs(idx), dev), z[idx]), -1)
        p = lp.exp()
        ent[torch.from_numpy(idx).to(dev)] += -torch.where(p > 0, p * lp, torch.zeros_like(p)).sum(-1)
        a = torch.multinomial(p, 1).squeeze(1).cpu().numpy()
        act = np.full(env.E, -1, dtype=np.int64)
        act[idx] = a
        actions.append(act.copy())
        env.step(np.where(act < 0, 0, act))
    return ent.cpu().numpy(), np.stack(actions, 1)        # [E], [E, T] (-1 after an env is done)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='runs/pgmpo/last.pt')
    ap.add_argument('--data', default='data/SD1/10x5')
    ap.add_argument('--samples', type=int, default=100)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = Policy().to(dev).eval()
    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(ck['model'] if 'model' in ck else ck)
    C = ck['args']['C'] if isinstance(ck, dict) and 'args' in ck else 128
    Zall = bit_vectors(C)

    ents, divs = [], []
    for inst in tqdm(load_dir(args.data)):
        z = torch.from_numpy(Zall[rng.choice(C, args.samples, replace=C < args.samples)]).to(dev)
        ent, acts = sample(model, FJSPEnv([inst] * args.samples), z, dev)
        ents += list(ent)
        divs.append(100 * len({a.tobytes() for a in acts}) / args.samples)
    res = dict(method='PGMPO', C=C, samples=args.samples, instances=len(divs),
               trajectory_entropy=float(np.mean(ents)), solution_diversity=float(np.mean(divs)))
    out = os.path.join(os.path.dirname(args.ckpt), 'diversity_10x5.json')
    json.dump(res, open(out, 'w'), indent=1)
    print(res, '->', out)


if __name__ == '__main__':
    main()

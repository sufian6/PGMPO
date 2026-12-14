"""Test a trained HGNN (Song et al., 2022) on a folder of .fjs files with the sampling strategy (DRL-S).

Same procedure as the authors' test.py with "sample": true: each instance is copied `--samples` times,
every copy is scheduled by sampling from the policy, and the best makespan is kept. Time is measured
around scheduling only, as in test.py. Unlike test.py, this script takes its settings on the command
line and writes a CSV instead of Excel files (the Excel API it used was removed in pandas 2).

Example:
    python run_hgnn.py --data ../../data/SD1/10x5 --model results/save_10_5.pt --out out/SD1_10x5.csv
"""
import argparse, copy, csv, json, os, random, time

import numpy as np
import torch

import PPO_model
from env.fjsp_env import FJSPEnv
from env.load_data import nums_detec


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def schedule(env, model, memories):
    """Copy of schedule() in test.py, with sampling on."""
    state, dones, done = env.state, env.done_batch, False
    t0 = time.time()
    while not done:
        with torch.no_grad():
            actions = model.policy_old.act(state, memories, dones, flag_sample=True, flag_train=False)
        state, _, dones = env.step(actions)
        done = dones.all()
    secs = time.time() - t0
    valid = bool(env.validate_gantt()[0])
    return env.makespan_batch.clone(), secs, valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='folder of .fjs instances')
    ap.add_argument('--model', required=True, help='trained model, e.g. results/save_10_5.pt')
    ap.add_argument('--out', required=True, help='CSV to write: file, makespan, seconds, valid')
    ap.add_argument('--samples', type=int, default=100)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    device = torch.device(args.device)
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', 0)
    # the authors' code creates tensors without a device; test.py makes them land on the GPU this way
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    if hasattr(torch, 'set_default_device'):           # PyTorch >= 2.0
        torch.set_default_device(device)
    else:
        torch.set_default_tensor_type('torch.cuda.FloatTensor' if device.type == 'cuda' else 'torch.FloatTensor')
    setup_seed(args.seed)

    cfg = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.json')))
    env_paras, model_paras, train_paras = cfg['env_paras'], cfg['model_paras'], cfg['train_paras']
    env_paras['device'] = model_paras['device'] = device
    env_paras['batch_size'] = args.samples
    model_paras['actor_in_dim'] = model_paras['out_size_ma'] * 2 + model_paras['out_size_ope'] * 2
    model_paras['critic_in_dim'] = model_paras['out_size_ma'] + model_paras['out_size_ope']

    model = PPO_model.PPO(model_paras, train_paras)
    ck = torch.load(args.model, map_location=device)
    model.policy.load_state_dict(ck)
    model.policy_old.load_state_dict(ck)
    memories = PPO_model.Memory()

    files = sorted(f for f in os.listdir(args.data) if f.endswith('.fjs'))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    rows = []
    print(f'{args.model} on {args.data}: {len(files)} instances, {args.samples} samples, {device}')
    for k, f in enumerate(files):
        path = os.path.join(args.data, f)
        with open(path) as fh:
            n_jobs, n_mas, _ = nums_detec(fh.readlines())
        paras = copy.deepcopy(env_paras)
        paras['num_jobs'], paras['num_mas'] = n_jobs, n_mas
        env = FJSPEnv(case=[path] * args.samples, env_paras=paras, data_source='file')
        ms, secs, valid = schedule(env, model, memories)
        memories.clear_memory()
        best = float(ms.min())
        rows.append((f, best, round(secs, 3), valid))
        print(f'{k + 1}/{len(files)} {f}: makespan {best:g}, {secs:.2f}s{"" if valid else "  INVALID SCHEDULE"}',
              flush=True)
    with open(args.out, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['file', 'makespan', 'seconds', 'valid'])
        w.writerows(rows)
    ms = np.array([r[1] for r in rows])
    print(f'mean makespan {ms.mean():.2f}, mean time {np.mean([r[2] for r in rows]):.2f}s, '
          f'invalid {sum(not r[3] for r in rows)} -> {args.out}')


if __name__ == '__main__':
    main()

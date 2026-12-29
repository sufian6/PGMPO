
import argparse, csv, os, time
import numpy as np
import torch
from tqdm import tqdm
from fjsp_env import FJSPEnv, load_dir, load_fjs
from model import Policy, bit_vectors, rollout

PAPER = {'10x5': (99.03, 2.81), '20x5': (189.46, 0.70), '15x10': (150.12, 4.59),
         '20x10': (189.72, -3.20), '30x10': (274.02, -0.24), '40x10': (363.91, -0.56)}


def reverse(inst):
    """The same instance with the operation order of every job reversed. Flipping a schedule of it in time gives a
    schedule of the original instance with the same makespan."""
    jl, pt = inst
    return jl, np.concatenate([pt[end - n:end][::-1] for end, n in zip(np.cumsum(jl), jl)])


def bench(args, run):
  
    with open(os.path.join(args.bench_dir, 'BenchDataSolution.csv'), encoding='utf-8-sig') as f:
        known = {r['filename']: (float(r['lb']), float(r['ub'])) for r in csv.DictReader(f)}
    rows = []
    for folder in sorted(d for d in os.listdir(args.bench_dir) if os.path.isdir(os.path.join(args.bench_dir, d))):
        names = sorted(n for n in os.listdir(os.path.join(args.bench_dir, folder)) if n.endswith('.fjs'))
        out, gaps, secs = [], [], []
        for n in tqdm(names, desc=folder, leave=False):
            jl, pt = load_fjs(os.path.join(args.bench_dir, folder, n))
            b, s = run((jl, pt))
            lb, ub = known[n[:-4]]
            assert b >= lb, f'{n}: makespan {b} below the known lower bound {lb}'
            g = 100 * (b - ub) / ub
            out.append((n[:-4], f'{len(jl)}x{pt.shape[1]}', b, lb, ub, f'{g:.2f}', f'{s:.2f}'))
            gaps.append(g); secs.append(s)
        with open(os.path.join(args.out, f'bench_{folder}.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['instance', 'size', 'pgmpo', 'lb', 'best_known_ub', 'gap_vs_ub_%', 'seconds'])
            w.writerows(out)
        n_match = sum(r[2] <= r[4] for r in out)
        rows.append(f'| {folder} | {len(names)} | {np.mean(gaps):.2f}% | {n_match}/{len(names)} | {np.mean(secs):.2f}s |')
        print(rows[-1], flush=True)
    print('\n| Benchmark | Instances | Mean gap vs best-known | Matched/beat best-known | Time/inst |')
    print('|---|---|---|---|---|')
    print('\n'.join(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='runs/pgmpo/last.pt')
    ap.add_argument('--sizes', default='10x5,20x5,15x10,20x10,30x10,40x10')
    ap.add_argument('--samples', type=int, default=100)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--data', default='data/SD1')
    ap.add_argument('--or_dir', default='cplex_sol/SD1', help='output folder of cplex_solve.py')
    ap.add_argument('--bench', action='store_true', help='evaluate the public benchmarks in --bench_dir instead of SD1')
    ap.add_argument('--bench_dir', default='data/BenchData')
    ap.add_argument('--temp', type=float, default=1.0, help='sampling temperature (our enhancement; the paper uses 1)')
    ap.add_argument('--two_way', action='store_true', help='our enhancement: 20%% of the samples on the instance, 20%% on '
                    'the reversed instance, the rest in the direction with the lower mean makespan')
    ap.add_argument('--out', help='output folder (default: the folder of --ckpt)')
    args = ap.parse_args()
    args.out = args.out or os.path.dirname(args.ckpt)
    os.makedirs(args.out, exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    model = Policy().to(dev).eval()
    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(ck['model'] if 'model' in ck else ck)
    C = ck['args']['C'] if isinstance(ck, dict) and 'args' in ck else 128   # number of policies trained
    Zall = bit_vectors(C)
    print(f'model trained with C={C} policies; {args.samples} solutions per instance')

    def policy(obs, z):
        return model(obs, z) / args.temp

    def solve(inst, z):
        return rollout(policy, FJSPEnv([inst] * len(z)), z, dev, grad=False)[0]

    def run(inst):
        """All copies of one instance in one batch (time scale = that instance's max pt); best makespan, seconds.
        Draws `samples` of the C trained bit vectors (with replacement when C < samples, Table 4 of the paper)."""
        z = torch.from_numpy(Zall[rng.choice(C, args.samples, replace=C < args.samples)]).to(dev)
        if dev == 'cuda':
            torch.cuda.synchronize()
        t0 = time.time()
        if args.two_way:
            k = args.samples // 5
            fwd, bwd = solve(inst, z[:k]), solve(reverse(inst), z[k:2 * k])
            rest = solve(inst if fwd.mean() <= bwd.mean() else reverse(inst), z[2 * k:])
            ms = np.concatenate([fwd, bwd, rest])
        else:
            ms = solve(inst, z)
        if dev == 'cuda':
            torch.cuda.synchronize()
        return ms.min(), time.time() - t0

    if args.bench:
        return bench(args, run)

    limits = {}                                           # size -> CP Optimizer time limit (s)
    info = os.path.join(args.or_dir, 'solver_info.csv')
    if os.path.exists(info):
        limits = {r['size']: r['time_limit_s'] for r in csv.DictReader(open(info))}

    rows = []
    for size in args.sizes.split(','):
        insts = load_dir(os.path.join(args.data, size))
        best, secs = [], []
        for inst in tqdm(insts, desc=size, leave=False):
            b, s = run(inst)
            best.append(b); secs.append(s)
        mean_ms = float(np.mean(best))
        or_path = os.path.join(args.or_dir, f'solution_{size}.npy')
        cp = '| n/a | n/a | n/a | n/a | n/a | n/a '
        if os.path.exists(or_path):
            sol = np.load(or_path)                        # cplex_solve.py: [makespan, bound, seconds, proved_opt]
            ref = sol[:, 0]
            assert len(ref) == len(best), f'{or_path}: {len(ref)} rows for {len(best)} instances'
            b = np.array(best)
            g = 100 * (b - ref) / ref                     # paper: average of per-instance gaps
            win, tie, loss = (b < ref).sum(), (b == ref).sum(), (b > ref).sum()
            lim = f'{limits[size]}s' if size in limits else '?'
            cp = (f'| {np.nanmean(ref):.2f} | {lim} | {int(sol[:, 3].sum())}/{len(sol)} '
                  f'| {np.nanmean(g):+.2f}% | {win}/{tie}/{loss} ')
        else:
            print(f'WARNING: no reference for {size} at {or_path}; run cplex_solve.py or pass --or_dir', flush=True)
        p_ms, p_gap = PAPER.get(size, (float('nan'), float('nan')))
        row = f'| {size} | {mean_ms:.2f} | {np.mean(secs):.2f}s {cp}| {p_ms:.2f} | {p_gap:+.2f}% |'
        rows.append(row)
        print(row, flush=True)
        np.save(os.path.join(args.out, f'eval_{size}.npy'), np.array(best))
        np.save(os.path.join(args.out, f'eval_time_{size}.npy'), np.array(secs))
    print('\n| Size | PGMPO ms | PGMPO time/inst | CP Optimizer ms | CP Optimizer time limit | Proved optimal '
          '| Gap PGMPO vs CP Optimizer | PGMPO better/tie/worse | Paper PGMPO ms | Paper gap (vs OR-Tools, 1800 s) |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    print('\n'.join(rows))


if __name__ == '__main__':
    main()

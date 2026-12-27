"""Compare trained models on validation instances (generated, separate from the SD1 test sets).
Use this to choose between enhancements; use evaluate.py on the test sets only for the final model.

    python validate.py runs/pgmpo/last.pt runs/other/last.pt      (the first model is the reference)
"""
import argparse
import numpy as np
import torch
from fjsp_env import FJSPEnv, gen_flex, gen_instance
from model import Policy, bit_vectors, rollout

# name, jobs, machines, instances, (flexibility q, spread v) of gen_flex or None for SD1-type instances
SETS = [('SD1 10x5', 10, 5, 200, None), ('SD1 15x10', 15, 10, 50, None), ('SD1 30x10', 30, 10, 20, None),
        ('low flexibility 10x10', 10, 10, 50, (0.03, 0.0)), ('medium flexibility 15x10', 15, 10, 50, (0.12, 0.0)),
        ('large spread 15x8', 15, 8, 50, (0.2, 0.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpts', nargs='+')
    ap.add_argument('--samples', type=int, default=100)
    ap.add_argument('--seeds', type=int, default=2, help='sampling repeats, averaged per instance')
    args = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    Z = bit_vectors(128)
    for name, J, M, n, flex in SETS:
        gen = np.random.default_rng(987654)
        insts = [gen_flex(gen, J, M, *flex) if flex else gen_instance(gen, J, M) for _ in range(n)]
        ref = None
        for path in args.ckpts:
            model = Policy().to(dev).eval()
            model.load_state_dict(torch.load(path, map_location=dev, weights_only=False)['model'])
            res = np.zeros((args.seeds, n))
            for s in range(args.seeds):
                torch.manual_seed(s)
                rng = np.random.default_rng(s)
                for i, inst in enumerate(insts):
                    z = torch.from_numpy(Z[rng.choice(128, args.samples, replace=False)]).to(dev)
                    res[s, i] = rollout(model, FJSPEnv([inst] * args.samples), z, dev, grad=False)[0].min()
            r = res.mean(0)
            ref = r if ref is None else ref
            d = 100 * (r - ref) / ref
            print(f'{name} {path}: {r.mean():.3f}  change {d.mean():+.3f}% (se {d.std(ddof=1) / n ** 0.5:.3f})', flush=True)


if __name__ == '__main__':
    main()

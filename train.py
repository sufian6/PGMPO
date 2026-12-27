"""PGMPO training (paper Alg. 1) on SD1 10x5."""
import argparse, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from fjsp_env import FJSPEnv, gen_instance, gen_varied
from model import Policy, bit_vectors, rollout


def pgmpo_loss(ms, logp, n_ops, kind='bt', weight='ratio'):
    """Eq. 12 over the C-1 best-reference pairs of each instance (Eq. 9), beta = f(tau^l) / (f(tau*) |O|).
    The loss is -log sigma(u). kind='bt': sigma = sigmoid (Bradley-Terry, the paper's loss). kind='exp':
    sigma = exp, so the loss is -u (the paper's Figure 4c comparison).
    weight='gap' (our enhancement): the ratio f(tau^l) / f(tau*) in beta is replaced by the excess makespan
    f(tau^l) - f(tau*), divided by its mean over the instance's losers. Ties with the best get weight 0."""
    B, C = ms.shape
    ar = np.arange(B)
    best = ms.argmin(1)
    w = ms / ms[ar, best][:, None]
    if weight == 'gap':
        d = ms - ms[ar, best][:, None]
        w = d / np.maximum(d.sum(1, keepdims=True) / (C - 1), 1e-9)      # all tied: d = 0, so w = 0
    beta = w / np.asarray(n_ops, float)[:, None]
    beta = torch.as_tensor(beta, dtype=logp.dtype, device=logp.device)   # no gradient
    u = beta * (logp[ar, best][:, None] - logp)
    keep = np.ones((B, C), bool)
    keep[ar, best] = False
    keep = torch.as_tensor(keep, device=logp.device)
    if kind == 'exp':
        return -u[keep].mean()
    return -F.logsigmoid(u[keep]).mean()


VARIED_SIZES = [(6, 6), (8, 6), (10, 5), (8, 8), (12, 6), (10, 8), (10, 10), (15, 10)]      # jobs, machines; 15x10 needs a 16 GB GPU


def make_groups(rng, B, mb, data):
    """The B instances of a step as (standard?, micro-batch) pairs. data='sd1': all SD1 10x5 (the paper).
    data='varied' (our enhancement): every second group of mb instances is varied, with one size per group."""
    if data == 'sd1':
        insts = [gen_instance(rng) for _ in range(B)]
        return [(True, insts[k:k + mb]) for k in range(0, B, mb)]
    out = []
    for g, k in enumerate(range(0, B, mb)):
        n = min(mb, B - k)
        if g % 2 == 0:
            out.append((True, [gen_instance(rng) for _ in range(n)]))
            continue
        J, M = VARIED_SIZES[rng.integers(len(VARIED_SIZES))]
        insts = [gen_varied(rng, J, M) for _ in range(n)]
        size = mb if J * M <= 50 else max(1, mb // 2) if J * M <= 80 else 1      # memory grows with (operations)^2
        out += [(False, insts[i:i + size]) for i in range(0, n, size)]
    return out


def open_log(path, start, header):
    """Fresh run: new log. Resume from step `start`: keep only rows of steps before it, because steps
    done after the last checkpoint are run (and logged) again."""
    if start == 1:
        f = open(path, 'w')
        f.write(header)
        return f
    keep = []
    if os.path.exists(path):
        for line in open(path):
            s = line.split(',', 1)[0]
            if not s.isdigit() or int(s) < start:
                keep.append(line)
    f = open(path, 'w')
    f.writelines(keep)
    f.flush()
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--C', type=int, default=128)
    ap.add_argument('--B', type=int, default=16)
    ap.add_argument('--mb', type=int, default=4, help='instances per micro-batch (gradient accumulation)')
    ap.add_argument('--lr', type=float, default=3e-4, help='DAN default (wrqccc/FJSP-DRL params.py)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='runs/pgmpo')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--loss', choices=['bt', 'exp'], default='bt', help='bt: paper loss; exp: Figure 4c comparison')
    ap.add_argument('--weight', choices=['ratio', 'gap'], default='ratio', help='pair weight; ratio: paper, gap: ours')
    ap.add_argument('--lr_final', type=float, default=None, help='cosine decay from --lr to this value (default: constant)')
    ap.add_argument('--init', default=None, help='start a new run from the weights and Adam state of this last.pt')
    ap.add_argument('--data', choices=['sd1', 'varied'], default='sd1',
                    help='sd1: 10x5 only (paper); varied: half 10x5, half varied size, flexibility and spread (ours)')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = Policy().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    Z = torch.from_numpy(bit_vectors(args.C)).to(dev)
    if args.init:
        ck = torch.load(args.init, map_location=dev, weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt'])
    start = 1
    ckpt_path = os.path.join(args.out, 'last.pt')
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt'])
        rng.bit_generator.state = ck['rng']; torch.set_rng_state(ck['torch_rng'])
        if dev == 'cuda':
            torch.cuda.set_rng_state(ck['cuda_rng'])
        start = ck['step'] + 1
    log = open_log(os.path.join(args.out, 'log.csv'), start,
                   f'# {vars(args)}\nstep,loss,best_of_C_ms,mean_ms,seconds\n')

    # progress bar: steps done / total, elapsed and estimated remaining time
    pbar = tqdm(range(start, args.steps + 1), initial=start - 1, total=args.steps, unit='step', dynamic_ncols=True)
    for step in pbar:
        t0 = time.time()
        if args.lr_final is not None:
            t = (step - 1) / max(args.steps - 1, 1)
            for g in opt.param_groups:
                g['lr'] = args.lr_final + (args.lr - args.lr_final) * (1 + math.cos(math.pi * t)) / 2
        groups = make_groups(rng, args.B, args.mb, args.data)
        opt.zero_grad()
        tot_loss, best_ms, all_ms = 0.0, [], []
        for standard, part in groups:              # split by instance, never along C
            env = FJSPEnv([inst for inst in part for _ in range(args.C)])   # env i*C + c uses z_c
            ms, logp = rollout(model, env, Z.repeat(len(part), 1), dev)
            ms = ms.reshape(len(part), args.C)
            loss = pgmpo_loss(ms, logp.view(len(part), args.C), [len(pt) for _, pt in part],
                              args.loss, args.weight)
            (loss * len(part) / args.B).backward()
            tot_loss += loss.item() * len(part) / args.B
            if standard:                           # log 10x5 only, so the curves of all runs are comparable
                best_ms += list(ms.min(1)); all_ms += list(ms.ravel())
        opt.step()
        line = f'{step},{tot_loss:.6f},{np.mean(best_ms):.3f},{np.mean(all_ms):.3f},{time.time() - t0:.2f}'
        log.write(line + '\n'); log.flush()
        pbar.set_postfix(loss=f'{tot_loss:.4f}', best=f'{np.mean(best_ms):.2f}', mean=f'{np.mean(all_ms):.2f}')
        if step % 50 == 0:  # keep a permanent line in the console every 50 steps
            tqdm.write(line)
        if step % 10 == 0 or step == args.steps:
            ck = dict(model=model.state_dict(), opt=opt.state_dict(), step=step, args=vars(args),
                      rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                      cuda_rng=torch.cuda.get_rng_state() if dev == 'cuda' else None)
            torch.save(ck, ckpt_path + '.tmp'); os.replace(ckpt_path + '.tmp', ckpt_path)
            if step % 500 == 0:
                torch.save(model.state_dict(), os.path.join(args.out, f'model_{step}.pt'))


if __name__ == '__main__':
    main()

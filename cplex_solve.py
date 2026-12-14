"""Reference solutions for the SD1 test sets with IBM CP Optimizer (CPLEX Studio).

The paper's reference is OR-Tools CP-SAT with 1800 s per instance; this one uses CP Optimizer with a
shorter limit, recorded per size in <out>/solver_info.csv so evaluate.py can report it."""


import argparse, os, time
from multiprocessing import Pool
import numpy as np
from tqdm import tqdm
from fjsp_env import load_dir


def solve(args):
   
    idx, jl, pt, time_limit, workers = args
    from docplex.cp.model import CpoModel
    N, M = pt.shape
    mdl = CpoModel()
    ops, alts = [], {m: [] for m in range(M)}
    choice = []
    for i in range(N):
        op = mdl.interval_var(name=f'o{i}')
        opts = []
        for m in np.flatnonzero(pt[i]):
            a = mdl.interval_var(size=int(pt[i, m]), optional=True, name=f'o{i}m{m}')
            alts[m].append(a); opts.append((m, a))
        mdl.add(mdl.alternative(op, [a for _, a in opts]))     # exactly one machine
        ops.append(op); choice.append(opts)
    first = np.concatenate([[0], np.cumsum(jl)[:-1]])
    for j in range(len(jl)):                                   # job precedence
        for i in range(first[j], first[j] + jl[j] - 1):
            mdl.add(mdl.end_before_start(ops[i], ops[i + 1]))
    for m in range(M):                                         # one op at a time per machine
        if alts[m]:
            mdl.add(mdl.no_overlap(alts[m]))
    mdl.add(mdl.minimize(mdl.max([mdl.end_of(o) for o in ops])))
    t0 = time.time()
    try:
        res = mdl.solve(TimeLimit=time_limit, Workers=workers, LogVerbosity='Quiet')
    except Exception as e:                      # the solver process crashed (e.g. out of memory)
        return idx, None, repr(e), time.time() - t0, 0, None
    secs = time.time() - t0
    if not res:
        return idx, np.nan, np.nan, secs, 0, None
    # independent feasibility check of the returned schedule
    st, en, mch = np.zeros(N), np.zeros(N), np.zeros(N, int)
    for i in range(N):
        for m, a in choice[i]:
            s = res.get_var_solution(a)
            if s.is_present():
                st[i], en[i], mch[i] = s.get_start(), s.get_end(), m
        assert en[i] - st[i] == pt[i, mch[i]] > 0
    for j in range(len(jl)):
        for i in range(first[j], first[j] + jl[j] - 1):
            assert st[i + 1] >= en[i]
    for m in range(M):
        o = np.argsort(st[mch == m])
        assert (st[mch == m][o][1:] >= en[mch == m][o][:-1]).all()
    ms = res.get_objective_value()
    assert ms == en.max()
    bound = res.get_objective_bound()
    return idx, ms, bound, secs, int(res.get_solve_status() == 'Optimal'), (st, en, mch)


def write_schedule(path, name, jl, schedule, ms, opt):
    """One row per operation: job, op (1-indexed within its job), machine (1-indexed as in .fjs), start, end."""
    st, en, mch = schedule
    job = np.repeat(np.arange(len(jl)), jl)
    k = np.concatenate([np.arange(n) for n in jl])
    with open(path, 'w') as f:
        f.write(f'# {name}  makespan={ms:g}  proved_optimal={bool(opt)}\njob,op,machine,start,end\n')
        for i in np.lexsort((st, mch)):   
            f.write(f'{job[i] + 1},{k[i] + 1},{mch[i] + 1},{st[i]:g},{en[i]:g}\n')


def record_settings(out, size, time_limit, workers):
    """Keep one row per size in solver_info.csv (a rerun of a size replaces its row)."""
    path = os.path.join(out, 'solver_info.csv')
    rows = {}
    if os.path.exists(path):
        for line in open(path).read().splitlines()[1:]:
            rows[line.split(',')[0]] = line
    rows[size] = f'{size},CP Optimizer,{time_limit:g},{workers}'
    with open(path, 'w') as f:
        f.write('size,solver,time_limit_s,workers\n' + '\n'.join(rows.values()) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sizes', default='10x5,20x5,15x10,20x10,30x10,40x10')
    ap.add_argument('--time', type=float, default=60, help='time limit per instance in seconds (paper: 1800)')
    ap.add_argument('--procs', type=int, default=6, help='instances solved in parallel')
    ap.add_argument('--workers', type=int, default=2, help='CPU threads per solve')
    ap.add_argument('--limit', type=int, default=None, help='only the first N instances per size (for a quick test)')
    ap.add_argument('--data', default='data/SD1')
    ap.add_argument('--out', default='cplex_sol/SD1')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    print(f'{args.procs} parallel solves x {args.workers} threads, {args.time:g}s per instance')

    for size in args.sizes.split(','):
        folder = os.path.join(args.data, size)
        names = sorted(n for n in os.listdir(folder) if n.endswith('.fjs'))[:args.limit]  
        insts = load_dir(folder)[:args.limit]
        sched_dir = os.path.join(args.out, f'schedules_{size}')
        os.makedirs(sched_dir, exist_ok=True)
        part = os.path.join(args.out, f'partial_{size}.csv')
        done = {}
        if os.path.exists(part):
            for line in open(part):
                r = line.strip().split(',')
                done[int(r[0])] = [float(x) for x in r[1:]]
        todo = [(i, jl, pt, args.time, args.workers) for i, (jl, pt) in enumerate(insts) if i not in done]
        failed = []
        with open(part, 'a') as f, Pool(args.procs) as pool:
            for i, ms, lb, secs, opt, sched in tqdm(pool.imap_unordered(solve, todo), total=len(todo),
                                                    desc=f'{size} ({len(done)} done before)', unit='inst'):
                if ms is None:                  # crashed: not recorded, so the next run retries it
                    failed.append(i)
                    tqdm.write(f'{size} instance {i} ({names[i]}): solver crashed after {secs:.0f}s: {lb}')
                    continue
                if sched is not None:
                    write_schedule(os.path.join(sched_dir, names[i].replace('.fjs', '.csv')),
                                   names[i], insts[i][0], sched, ms, opt)
                done[i] = [ms, lb, secs, opt]
                f.write(f'{i},{ms},{lb},{secs:.2f},{opt}\n'); f.flush()
        record_settings(args.out, size, args.time, args.workers)
        if failed:
            print(f'{size}: {len(failed)} solve(s) crashed and were not saved: instances {sorted(failed)}. '
                  f'Run the same command again (with fewer --procs) to retry them.')
            continue
        sol = np.array([done[i] for i in range(len(insts))])
        np.save(os.path.join(args.out, f'solution_{size}.npy'), sol)
        print(f'{size}: mean makespan {np.nanmean(sol[:, 0]):.2f}, mean bound {np.nanmean(sol[:, 1]):.2f}, '
              f'proved optimal {int(sol[:, 3].sum())}/{len(sol)}, mean time {sol[:, 2].mean():.1f}s')


if __name__ == '__main__':
    main()

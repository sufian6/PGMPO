"""Build the paper's Tables 2, 3 and 4 from the result files of this project.

Sources (all per instance):
  PGMPO            runs/<run>/eval_<size>.npy, eval_time_<size>.npy, bench_<set>.csv
  FIFO/MOR/SPT/MWKR, DAN   baselines/dan_run/test_results/...   (DAN authors' code, 100 samples)
  HGNN             baselines/hgnn_run/out/*.csv                  (HGNN authors' code, 100 samples)
  reference        cplex_sol*/SD1/solution_<size>.npy             (CP Optimizer, time limit in solver_info.csv)
  MCGA, ME-GNN, RS no public code: makespans copied from the PGMPO paper (marked *)

Gap = mean over instances of 100 (C - C_ref) / C_ref, as in the paper.
Output: printed and written to tables.md.

    python make_tables.py
"""
import argparse, csv, os, re
import numpy as np

SIZES = ['10x5', '20x5', '15x10', '20x10', '30x10', '40x10']
BENCH = [('Brandimarte', 'MK'), ('Hurink_rdata', 'rdata'), ('Hurink_edata', 'edata'), ('Hurink_vdata', 'vdata')]
RULES = ['FIFO', 'MOR', 'SPT', 'MWKR']
# DAN model used per test size, as in the DAN paper and the PGMPO paper's Table 2 (same scheme for HGNN)
DAN_MODEL = {'10x5': '10x5', '20x5': '20x5', '15x10': '15x10', '20x10': '20x10', '30x10': '10x5', '40x10': '10x5'}
# from the PGMPO paper (Tables 2 and 3): makespan only, no per-instance results exist
PAPER_ONLY = {
    'MCGA*': {'10x5': 105.00, '20x5': 203.88, '15x10': 160.42, '20x10': 211.08, '30x10': 308.83, '40x10': 411.71,
              'MK': 191.00, 'rdata': 987.60, 'edata': 1115.05, 'vdata': 931.35},
    'ME-GNN*': {'10x5': 104.89, '20x5': 203.74, '15x10': 159.92, '20x10': 210.72, '30x10': 308.33, '40x10': 410.19,
                'MK': 190.70, 'rdata': 988.28, 'edata': 1115.23, 'vdata': 930.30},
    'RS*': {'10x5': 103.31, '20x5': 201.73, '15x10': 157.30, '20x10': 207.86, '30x10': 305.27, '40x10': 407.28,
            'MK': 181.11, 'rdata': 976.40, 'edata': 1112.57, 'vdata': 925.78},
}
PAPER_BENCH_GAP = {'MCGA*': [18.67, 5.71, 8.38, 1.40], 'ME-GNN*': [18.59, 5.78, 8.39, 1.30], 'RS*': [15.40, 4.72, 7.90, 0.70]}


def dan_order(folder):
    """File order used by the DAN code (data_utils.load_data_from_files)."""
    files = [f for f in os.listdir(folder) if f.endswith('.fjs')]
    files.sort(key=lambda s: int(re.findall(r'\d+', s)[0]))
    files.sort(key=lambda s: int(re.findall(r'\d+', s)[-1]))
    return files


def load_dan(path, files):
    """DAN-repo result [N, 2] (makespan, seconds) -> dicts keyed by file name."""
    if not os.path.exists(path):
        return None
    r = np.load(path)
    assert len(r) == len(files), path
    return {f: (float(r[i, 0]), float(r[i, 1])) for i, f in enumerate(files)}


def load_csv(path, key, ms, sec, strip=''):
    if not os.path.exists(path):
        return None
    out = {}
    for row in csv.DictReader(open(path)):
        if 'valid' in row and row['valid'] != 'True':
            raise SystemExit(f'{path}: invalid schedule for {row[key]}')
        out[row[key] + strip] = (float(row[ms]), float(row[sec]))
    return out


def summarize(res, ref):
    """res, ref: {file: makespan(,seconds)} -> (mean makespan, mean gap %, mean seconds)."""
    keys = sorted(ref)
    assert set(res) == set(keys), 'instance names differ'
    c = np.array([res[k][0] for k in keys]); r = np.array([ref[k] for k in keys])
    t = [res[k][1] for k in keys]
    return c.mean(), np.mean(100 * (c - r) / r), None if None in t else float(np.mean(t))


def cell(s, time=True):
    if s is None:
        return 'n/a'
    ms, gap, sec = s
    return f'{ms:.2f} / {gap:+.2f}%' + (f' / {sec:.2f}s' if time and sec is not None else '')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='runs/pgmpo', help='PGMPO run (C=128) for Tables 2 and 3')
    ap.add_argument('--refs', default='cplex_sol/SD1,cplex_sol_1800/SD1',
                    help='reference folders; a later one overrides an earlier one for the sizes it has')
    ap.add_argument('--out', default='tables.md')
    args = ap.parse_args()
    lines = []
    say = lambda s='': (print(s), lines.append(s))

    # ---------------- Table 2: SD1
    ref, limit = {}, {}
    for d in args.refs.split(','):
        info = os.path.join(d, 'solver_info.csv')
        lim = {r['size']: r['time_limit_s'] for r in csv.DictReader(open(info))} if os.path.exists(info) else {}
        for s in SIZES:
            p = os.path.join(d, f'solution_{s}.npy')
            if os.path.exists(p):
                files = sorted(f for f in os.listdir(f'data/SD1/{s}') if f.endswith('.fjs'))
                ref[s] = dict(zip(files, np.load(p)[:, 0]))
                limit[s] = lim.get(s, '?')

    cols = RULES + ['HGNN', 'MCGA*', 'ME-GNN*', 'RS*', 'DAN', 'PGMPO']
    say('## Table 2: SD1 (makespan / gap vs CP Optimizer / time per instance)')
    say()
    say('| Size | ' + ' | '.join(cols) + ' | CP Optimizer (limit) |')
    say('|---' * (len(cols) + 2) + '|')
    for s in SIZES:
        folder = f'data/SD1/{s}'
        files_dan, files = dan_order(folder), sorted(f for f in os.listdir(folder) if f.endswith('.fjs'))
        tr = f'baselines/dan_run/test_results/SD1/{s}'
        res = {m: load_dan(f'{tr}/Result_{m}_{s}.npy', files_dan) for m in RULES}
        res['DAN'] = load_dan(f'{tr}/Result_DANIELS+{DAN_MODEL[s]}_{s}.npy', files_dan)
        res['HGNN'] = load_csv(f'baselines/hgnn_run/out/SD1_{s}.csv', 'file', 'makespan', 'seconds')
        ev, et = f'{args.run}/eval_{s}.npy', f'{args.run}/eval_time_{s}.npy'
        if os.path.exists(ev):
            t = np.load(et) if os.path.exists(et) else [None] * len(files)
            res['PGMPO'] = {f: (float(m), None if t[i] is None else float(t[i]))
                            for i, (f, m) in enumerate(zip(files, np.load(ev)))}
        row = []
        for m in cols:
            if m in PAPER_ONLY:
                row.append(f'{PAPER_ONLY[m][s]:.2f}')
            elif res.get(m) is None or s not in ref:
                row.append('n/a')
            else:
                row.append(cell(summarize(res[m], ref[s])))
        r = f'{np.mean(list(ref[s].values())):.2f} ({limit[s]} s)' if s in ref else 'n/a'
        say(f'| {s} | ' + ' | '.join(row) + f' | {r} |')
    say()
    say('\\* no public code: makespan copied from the PGMPO paper (no per-instance results, so no gap).')
    say()

    # ---------------- Table 3: benchmarks
    known = {r['filename']: float(r['ub']) for r in
             csv.DictReader(open('data/BenchData/BenchDataSolution.csv', encoding='utf-8-sig'))}
    cols3 = ['MWKR', 'HGNN', 'MCGA*', 'ME-GNN*', 'RS*', 'DAN', 'PGMPO']
    say('## Table 3: benchmarks (makespan / gap vs best-known solution)')
    say()
    say('| Data | ' + ' | '.join(cols3) + ' |')
    say('|---' * (len(cols3) + 1) + '|')
    for j, (folder, short) in enumerate(BENCH):
        files_dan = dan_order(f'data/BenchData/{folder}')
        ub = {f: known[f[:-4]] for f in files_dan}
        tr = f'baselines/dan_run/test_results/BenchData/{folder}'
        res = {'MWKR': load_dan(f'{tr}/Result_MWKR_{folder}.npy', files_dan),
               'DAN': load_dan(f'{tr}/Result_DANIELS+10x5_{folder}.npy', files_dan),
               'HGNN': load_csv(f'baselines/hgnn_run/out/{folder}.csv', 'file', 'makespan', 'seconds'),
               'PGMPO': load_csv(f'{args.run}/bench_{folder}.csv', 'instance', 'pgmpo', 'seconds', strip='.fjs')}
        row = []
        for m in cols3:
            if m in PAPER_ONLY:
                row.append(f'{PAPER_ONLY[m][short]:.2f} / {PAPER_BENCH_GAP[m][j]:.2f}%')
            elif res[m] is None:
                row.append('n/a')
            else:
                row.append(cell(summarize(res[m], ub), time=False))
        say(f'| {short} | ' + ' | '.join(row) + ' |')
    say()
    say('\\* no public code: makespan and gap copied from the PGMPO paper (same best-known reference).')
    say()

    # ---------------- Table 4: effect of C
    runs = [(c, f'runs/pgmpo_C{c}') for c in (16, 32, 64)] + [(128, args.run)]
    say('## Table 4: effect of C (gap vs best-known solution)')
    say()
    say('| Data | ' + ' | '.join(f'C = {c}' for c, _ in runs) + ' |')
    say('|---' * (len(runs) + 1) + '|')
    for folder, short in BENCH:
        files_dan = dan_order(f'data/BenchData/{folder}')
        ub = {f: known[f[:-4]] for f in files_dan}
        row = []
        for c, run in runs:
            r = load_csv(f'{run}/bench_{folder}.csv', 'instance', 'pgmpo', 'seconds', strip='.fjs')
            row.append('n/a' if r is None else f'{summarize(r, ub)[1]:.2f}%')
        say(f'| {short} | ' + ' | '.join(row) + ' |')

    with open(args.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'\nwritten to {args.out}')


if __name__ == '__main__':
    main()

"""Figure 4 of the PGMPO paper, from this project's results: figures/figure4a, 4b, 4c (.png and .pdf).

(a) Improvement of PGMPO over DAN (PPO) on SD1, per size: 100 (DAN - PGMPO) / DAN on the mean makespan.
    The paper uses total tardiness here; we use makespan (the objective we trained for).
(b) Trajectory entropy (sum of step-wise entropy) and unique solution ratio on SD1 10x5, from diversity.py and
    baselines/dan_run/diversity_dan.py, next to the paper's printed values. Two plots instead of two y-axes.
(c) Training curves, best-of-C makespan on the training instances (log.csv), mean of every 200 steps.
    Exp = runs/pgmpo_exp_paper (loss -u), used up to step 2000 (model_2000.pt) for lack of time.

    python make_figures.py
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SIZES = ['10x5', '20x5', '15x10', '20x10', '30x10', '40x10']
DAN_MODEL = {'10x5': '10x5', '20x5': '20x5', '15x10': '15x10', '20x10': '20x10', '30x10': '10x5', '40x10': '10x5'}
BLUE, ORANGE = '#257de0', '#f47230'
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK, labelsize=8)
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def missing(ax, msg):
    ax.text(0.5, 0.5, msg, ha='center', va='center', fontsize=8, color=INK2, transform=ax.transAxes, wrap=True)
    ax.set_xticks([]); ax.set_yticks([])


def bar_labels(ax, bars, fmt):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 2), textcoords='offset points', ha='center', va='bottom', fontsize=7.5, color=INK)


def panel_a(ax, run):
    sizes, imp = [], []
    for s in SIZES:
        d = f'baselines/dan_run/test_results/SD1/{s}/Result_DANIELS+{DAN_MODEL[s]}_{s}.npy'
        p = f'{run}/eval_{s}.npy'
        if os.path.exists(d) and os.path.exists(p):
            dan, pg = np.load(d)[:, 0].mean(), np.load(p).mean()
            sizes.append(s); imp.append(100 * (dan - pg) / dan)
    style(ax)
    if not sizes:
        return missing(ax, 'no DAN / PGMPO results')
    bar_labels(ax, ax.bar(sizes, imp, width=0.62, color=BLUE), '{:.1f}%')
    ax.set_ylabel('Improvement over DAN (PPO) (%)', fontsize=8.5, color=INK)
    ax.set_xlabel('SD$_1$ datasets (makespan)', fontsize=8.5, color=INK)
    ax.set_ylim(0, max(imp) * 1.2)
    print('(a) improvement over DAN %:', dict(zip(sizes, np.round(imp, 2))))


def panel_b(ax_e, ax_d, run):
    """Our measurements (solid) next to the values printed in the paper's Figure 4b (light)."""
    def ours(path):
        if not os.path.exists(path):
            return None
        r = json.load(open(path))
        return r['trajectory_entropy'], r['solution_diversity']
    bars = [('PPO\n(paper)', (12.9, 91.6), ORANGE, 0.4),
            ('PPO\n(ours)', ours('baselines/dan_run/test_results/diversity_10x5.json'), ORANGE, 1),
            ('PGMPO\n(paper)', (16.6, 100.0), BLUE, 0.4),
            ('PGMPO\n(ours)', ours(f'{run}/diversity_10x5.json'), BLUE, 1)]
    bars = [b for b in bars if b[1] is not None]
    for ax, i, label, fmt in ((ax_e, 0, 'Trajectory entropy', '{:.1f}'), (ax_d, 1, 'Unique solutions (%)', '{:.1f}%')):
        style(ax)
        cont = ax.bar([b[0] for b in bars], [b[1][i] for b in bars], width=0.6, color=[b[2] for b in bars])
        for rect, b in zip(cont, bars):
            rect.set_alpha(b[3])
        bar_labels(ax, cont, fmt)
        ax.set_ylabel(label, fontsize=8.5, color=INK)
        ax.set_ylim(0, max(b[1][i] for b in bars) * 1.15)
        ax.tick_params(axis='x', labelsize=7.5)
    print('(b)', {b[0].replace('\n', ' '): b[1] for b in bars})


def curve(path, w=200, last=None):
    if not os.path.exists(path):
        return None
    a = np.loadtxt(path, delimiter=',', comments='#', skiprows=2)
    ms = a[:last, 2]
    n = len(ms) // w
    return np.arange(1, n + 1) * w, ms[:n * w].reshape(n, w).mean(1)


def panel_c(ax, runs):
    style(ax)
    for path, name, col, mk, ls, last in runs:
        c = curve(f'{path}/log.csv', last=last)
        if c is not None:
            ax.plot(*c, color=col, lw=1.6, ls=ls, marker=mk, ms=5, mfc='white' if ls != '-' else col, label=name)
            print(f'(c) {name}: last window {c[1][-1]:.2f}')
    ax.legend(frameon=False, fontsize=8)
    ax.set_xlabel('Training steps', fontsize=8.5, color=INK)
    ax.set_ylabel('Best-of-C makespan (train)', fontsize=8.5, color=INK)
    ax.set_xlim(0, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='runs/pgmpo')
    ap.add_argument('--out', default='figures/figure4')
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    runs = [(args.run, 'BT: $-\\log\\,\\sigma(u)$', BLUE, 'o', '-', None),
            ('runs/pgmpo_exp_paper', 'Exp: $-u$ (first 2000 steps)', ORANGE, 's', '--', 2000)]

    def save(fig, name):
        for ext in ('png', 'pdf'):
            fig.savefig(f'{name}.{ext}', dpi=220, bbox_inches='tight')
        plt.close(fig)

    # one file per panel, readable at page width
    fig, ax = plt.subplots(figsize=(5.6, 2.7)); panel_a(ax, args.run); save(fig, args.out + 'a')
    fig, axs = plt.subplots(1, 2, figsize=(6.2, 2.5), gridspec_kw=dict(wspace=0.35))
    panel_b(*axs, args.run); save(fig, args.out + 'b')
    fig, ax = plt.subplots(figsize=(5.6, 2.8)); panel_c(ax, runs); save(fig, args.out + 'c')
    print(f'written to {args.out}a/b/c .png and .pdf')


if __name__ == '__main__':
    main()

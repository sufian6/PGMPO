
import os
import numpy as np


# ---------------------------------------------------------------- data

def load_fjs(path):
   
    with open(path) as f:
        tok = f.read().split()
    J, M = int(tok[0]), int(tok[1])
    pos = 3  # skip avg_options
    job_length, rows = [], []
    for _ in range(J):
        n = int(tok[pos]); pos += 1
        job_length.append(n)
        for _ in range(n):
            k = int(tok[pos]); pos += 1
            row = np.zeros(M)
            for _ in range(k):
                row[int(tok[pos]) - 1] = float(tok[pos + 1]); pos += 2
            rows.append(row)
    return np.array(job_length, dtype=np.int64), np.array(rows)


def load_dir(folder):
    """All .fjs files of a folder, sorted by filename."""
    names = sorted(n for n in os.listdir(folder) if n.endswith('.fjs'))
    return [load_fjs(os.path.join(folder, n)) for n in names]


def gen_instance(rng, J=10, M=5):
    """SD1 instance: ops/job ~ U(0.8M, 1.2M), machines/op ~ U(1, M), p_bar ~ U(1, 20),
    p ~ U(max(1, round(0.8 p_bar)), min(20, round(1.2 p_bar))). All bounds inclusive."""
    job_length = rng.integers(int(0.8 * M), int(1.2 * M) + 1, size=J)
    rows = []
    for _ in range(job_length.sum()):
        k = rng.integers(1, M + 1)
        mchs = rng.choice(M, size=k, replace=False)
        pbar = rng.integers(1, 21)
        lo, hi = max(1, round(0.8 * pbar)), min(20, round(1.2 * pbar))
        row = np.zeros(M)
        row[mchs] = rng.integers(lo, hi + 1, size=k)
        rows.append(row)
    return job_length.astype(np.int64), np.array(rows)


def gen_varied(rng, J, M):
    """Varied training instance (our enhancement). Two properties are drawn once per instance:
    q: flexibility, machines/op = 1 + Binomial(M-1, q), q = 0.6 U^2 with U ~ U(0, 1), so that low flexibility
       (most operations on one machine) is common;
    v: spread, p ~ U((1-v) p_bar, (1+v) p_bar) with v ~ U(0, 0.6); v = 0 means equal times on all machines.
    Ops/job and p_bar are as in gen_instance."""
    q, v = 0.6 * rng.random() ** 2, rng.uniform(0, 0.6)
    return gen_flex(rng, J, M, q, v)


def gen_flex(rng, J, M, q, v):
    """Instance with a given flexibility q and spread v (see gen_varied)."""
    job_length = rng.integers(int(0.8 * M), int(1.2 * M) + 1, size=J)
    rows = []
    for _ in range(job_length.sum()):
        k = 1 + rng.binomial(M - 1, q)
        mchs = rng.choice(M, size=k, replace=False)
        pbar = rng.integers(1, 21)
        lo, hi = max(1, round((1 - v) * pbar)), min(20, round((1 + v) * pbar))
        row = np.zeros(M)
        row[mchs] = rng.integers(lo, hi + 1, size=k)
        rows.append(row)
    return job_length.astype(np.int64), np.array(rows)


# ---------------------------------------------------------------- environment

EPS = 1e-8


def standardize(x, alive):
    
    w = alive[..., None].astype(x.dtype)
    cnt = np.maximum(w.sum(1, keepdims=True), 1)
    x = x * w
    mean = x.sum(1, keepdims=True) / cnt
    std = np.sqrt((((x - mean) ** 2) * w).sum(1, keepdims=True) / cnt)
    return (x - mean) / (std + EPS) * w


class FJSPEnv:

    def __init__(self, instances):
        E = len(instances)
        J, M = len(instances[0][0]), instances[0][1].shape[1]
        assert all(len(jl) == J and pt.shape[1] == M for jl, pt in instances)
        self.E, self.J, self.M = E, J, M
        self.n_ops = np.array([pt.shape[0] for _, pt in instances])
        N = self.N = self.n_ops.max()
        self.op_pt = np.zeros((E, N, M))
        self.op_job = np.zeros((E, N), dtype=np.int64) 
        self.job_first = np.zeros((E, J), dtype=np.int64)
        for e, (jl, pt) in enumerate(instances):
            self.op_pt[e, :len(pt)] = pt
            self.op_job[e, :len(pt)] = np.repeat(np.arange(J), jl)
            self.job_first[e] = np.concatenate([[0], np.cumsum(jl)[:-1]])
        self.job_last = self.job_first + np.array([jl for jl, _ in instances]) - 1
        ar = np.arange(N)
        self.op_valid = ar[None] < self.n_ops[:, None]
        self.job_onehot = (self.op_job[:, :, None] == np.arange(J)) & self.op_valid[:, :, None]  # [E,N,J]
        self.is_first = (ar[None] == np.take_along_axis(self.job_first, self.op_job, 1)) & self.op_valid
        self.is_last = (ar[None] == np.take_along_axis(self.job_last, self.op_job, 1)) & self.op_valid

        
        self.scale = float(self.op_pt.max())               # time scale: largest processing time in the batch
        self.compat = self.op_pt > 0
        self.pt_n = self.op_pt / self.scale
        self.n_compat = self.compat.sum(-1)
        nc = np.maximum(self.n_compat, 1)
        self.min_pt = np.where(self.compat, self.op_pt, np.inf).min(-1)
        self.min_pt[~self.op_valid] = 0
        self.max_pt = self.op_pt.max(-1)
        self.mean_pt = self.op_pt.sum(-1) / nc
        # static per-machine mean pt over the (valid) ops compatible with it
        self.mch_mean_pt = self.pt_n.sum(1) / np.maximum(self.compat.sum(1), 1)
        self.reset()

    def reset(self):
        E, J, M, N = self.E, self.J, self.M, self.N
        self.job_ready = np.zeros((E, J))
        self.mch_free = np.zeros((E, M))
        self.cand = self.job_first.copy()
        self.job_done = np.zeros((E, J), dtype=bool)
        self.op_ct = np.zeros((E, N))
        self.scheduled = np.zeros((E, N), dtype=bool)
        
        cs = np.cumsum(self.min_pt, 1)
        first = np.take_along_axis(self.job_first, self.op_job, 1)
        offset = np.take_along_axis(cs, first, 1) - np.take_along_axis(self.min_pt, first, 1)
        self.op_ct_lb = (cs - offset) * self.op_valid
        self.makespan = np.zeros(E)
        self.steps = np.zeros(E, dtype=np.int64)
        self.done = self.steps >= self.n_ops
        self._update()

    def step(self, actions):
        """actions [E] ints; entries of finished envs are ignored."""
        e = np.where(~self.done)[0]
        a = np.asarray(actions)[e]
        j, m = a // self.M, a % self.M
        assert self.avail[e, j, m].all(), 'action outside the action set'
        op = self.cand[e, j]
        start = np.maximum(self.job_ready[e, j], self.mch_free[e, m])
        end = start + self.op_pt[e, op, m]
        self.job_ready[e, j] = end
        self.mch_free[e, m] = end
        self.op_ct[e, op] = end
        self.scheduled[e, op] = True
        ar = np.arange(self.N)[None]
        rest = (ar >= op[:, None]) & (ar <= self.job_last[e, j][:, None])
        self.op_ct_lb[e] += (end - self.op_ct_lb[e, op])[:, None] * rest
        last = op == self.job_last[e, j]
        self.job_done[e[last], j[last]] = True
        self.cand[e[~last], j[~last]] += 1
        self.makespan[e] = np.maximum(self.makespan[e], end)
        self.steps[e] += 1
        self.done = self.steps >= self.n_ops
        self._update()

    def _update(self):
        
        E, M, N, s = self.E, self.M, self.N, self.scale
        cand_pt = np.take_along_axis(self.op_pt, self.cand[:, :, None], 1)          # [E,J,M]
        cand_ok = (cand_pt > 0) & ~self.job_done[:, :, None]
        pair_ready = np.maximum(self.job_ready[:, :, None], self.mch_free[:, None, :])
        t_now = np.where(cand_ok, pair_ready, np.inf).min((1, 2))
        t_now = np.where(self.done, self.makespan, t_now)
        self.t_now = t_now
        self.avail = cand_ok & (pair_ready <= t_now[:, None, None])

        unsched = self.op_valid & ~self.scheduled
        self.op_alive = self.op_valid & ~(self.scheduled & (self.op_ct <= t_now[:, None]))  # O_u
        unsched_compat = self.compat & unsched[:, :, None]                                  # [E,N,M]
        self.mch_alive = unsched_compat.any(1)                                              # M_u
        tn = t_now[:, None]

        # ---- operation features [E,N,10]
        job_wait = np.maximum(tn - self.job_ready, 0) / s * ~self.job_done                 # [E,J]
        op_wait = np.zeros((E, N))
        ee, jj = np.nonzero(~self.job_done)
        op_wait[ee, self.cand[ee, jj]] = job_wait[ee, jj]
        job_cnt = np.einsum('enj,en->ej', self.job_onehot, unsched.astype(float))
        job_rem = np.einsum('enj,en->ej', self.job_onehot, unsched * self.mean_pt / s)
        f = np.stack([
            self.scheduled.astype(float),
            self.op_ct_lb / s,
            self.min_pt / s,
            (self.max_pt - self.min_pt) / s * self.op_valid,
            self.mean_pt / s,
            op_wait,
            np.maximum(self.op_ct - tn, 0) / s * self.scheduled,
            np.take_along_axis(job_cnt, self.op_job, 1),
            np.take_along_axis(job_rem, self.op_job, 1),
            self.n_compat / M,
        ], -1)
        self.op_x = standardize(f, self.op_alive)

        # ---- machine features [E,M,8]
        mch_wait = np.maximum(tn - self.mch_free, 0) / s
        g = np.stack([
            self.avail.sum(1).astype(float),
            unsched_compat.sum(1).astype(float),
            
            np.where(unsched_compat, self.pt_n, 0).max(1),
            self.mch_mean_pt,
            mch_wait,
            np.maximum(self.mch_free - tn, 0) / s,
            self.mch_free / s,
            (self.mch_free > tn).astype(float),
        ], -1)
        self.mch_x = standardize(g, self.mch_alive)

        # ---- pair features [E,J,M,8] 
        p = np.where(cand_ok, cand_pt / s, 0)
        upt = np.where(unsched_compat, self.pt_n, 0)                                         # [E,N,M]
        self.pair_x = np.stack([
            p,
            p / (p.max(2, keepdims=True) + EPS),
            p / (p.max(1, keepdims=True) + EPS),
            p / (upt.max((1, 2))[:, None, None] + EPS),
            p / (upt.max(1)[:, None, :] + EPS),
            p / (p.max((1, 2))[:, None, None] + EPS),
            p / (job_rem[:, :, None] + EPS),
            job_wait[:, :, None] + mch_wait[:, None, :],
        ], -1)

        # ---- masks (op_mask: True = blocked; mch_mask: True = edge)
        pred_deleted = np.concatenate([np.ones((E, 1), bool), ~self.op_alive[:, :-1]], 1)
        self.op_mask = np.stack([
            self.is_first | pred_deleted | ~self.op_valid,
            np.zeros((E, N), bool),
            self.is_last | ~self.op_valid,
        ], -1)
        uc = unsched_compat.astype(float)
        self.mch_mask = (np.einsum('enk,enq->ekq', uc, uc) > 0) | np.eye(M, dtype=bool)[None]
        A = self.avail.transpose(0, 2, 1)                                                     # [E,M,J]
        self.comp = A[:, :, None, :] & A[:, None, :, :]                                       # [E,M,M,J]

    def obs(self, idx=None):
        """Network inputs for envs idx (default all)."""
        idx = np.arange(self.E) if idx is None else idx
        return dict(op_x=self.op_x[idx], mch_x=self.mch_x[idx], pair_x=self.pair_x[idx],
                    op_mask=self.op_mask[idx], mch_mask=self.mch_mask[idx], comp=self.comp[idx],
                    cand=self.cand[idx], avail=self.avail[idx],
                    op_alive=self.op_alive[idx], mch_alive=self.mch_alive[idx])

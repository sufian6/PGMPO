"""Bit-conditioned DAN policy for PGMPO."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BITS = 7


def bit_vectors(C, bits=BITS):
    
    c = np.arange(C)[:, None]
    return ((c >> np.arange(bits - 1, -1, -1)[None]) & 1).astype(np.float32)


def _xavier(shape, fan_in, fan_out):
    """Xavier-uniform with gain 1.414, fans given per head."""
    b = 1.414 * (6.0 / (fan_in + fan_out)) ** 0.5
    return nn.Parameter(torch.empty(*shape).uniform_(-b, b))


class OpAttention(nn.Module):
    

    def __init__(self, d_in, heads, d_out, concat):
        super().__init__()
        self.W = _xavier((heads, d_in, d_out), d_in, d_out)
        self.a1, self.a2 = (_xavier((heads, d_out), 2 * d_out, 1) for _ in range(2))
        self.concat = concat

    def forward(self, h, op_mask):                          # h [E,N,d], op_mask [E,N,3] True = blocked
        Wh = torch.einsum('end,hdk->enhk', h, self.W)       # [E,N,H,D]
        s1 = torch.einsum('enhk,hk->enh', Wh, self.a1)
        s2 = torch.einsum('enhk,hk->enh', Wh, self.a2)
        
        s_pred = torch.cat([s2[:, :1], s2[:, :-1]], 1)
        s_succ = torch.cat([s2[:, 1:], s2[:, -1:]], 1)
        e = torch.stack([s1 + s_pred, s1 + s2, s1 + s_succ], 2)            # [E,N,3,H]
        e = F.leaky_relu(e, 0.2).masked_fill(op_mask[..., None], float('-inf'))
        al = torch.softmax(e, 2)[..., None]                                # [E,N,3,H,1]
        out = al[:, :, 1] * Wh
        out = out + F.pad(al[:, 1:, 0] * Wh[:, :-1], (0, 0, 0, 0, 1, 0))   # from predecessor
        out = out + F.pad(al[:, :-1, 2] * Wh[:, 1:], (0, 0, 0, 0, 0, 1))   # from successor
        return out.flatten(2) if self.concat else out.mean(2)


class MchAttention(nn.Module):
  

    def __init__(self, d_in, heads, d_out, concat):
        super().__init__()
        self.W = _xavier((heads, d_in, d_out), d_in, d_out)
        self.W_edge = _xavier((heads, d_in, d_out), d_in, d_out)
        self.a1, self.a2, self.a3 = (_xavier((heads, d_out), 3 * d_out, 1) for _ in range(3))
        self.concat = concat

    def forward(self, h, comp, hc, mch_mask):

        Wh = torch.einsum('emd,hdk->emhk', h, self.W)       # [E,M,H,D]
        v = torch.einsum('hdf,hf->hd', self.W_edge, self.a3)                 # [H,d]
        e_edge = torch.einsum('ekqj,ejh->ekqh', comp, torch.einsum('ejd,hd->ejh', hc, v))
        e = (torch.einsum('emhk,hk->emh', Wh, self.a1)[:, :, None]
             + torch.einsum('emhk,hk->emh', Wh, self.a2)[:, None, :] + e_edge)  # [E,M,M,H]
        e = F.leaky_relu(e, 0.2).masked_fill(~mch_mask[..., None], float('-inf'))
        out = torch.einsum('ekqh,eqhd->ekhd', torch.softmax(e, 2), Wh)
        return out.flatten(2) if self.concat else out.mean(2)


def masked_mean(h, alive):                                  
    w = alive.to(h.dtype)[..., None]
    return (h * w).sum(1) / w.sum(1).clamp(min=1)


class Policy(nn.Module):
    def __init__(self, d_h=128, heads=(4, 4), dims=(32, 8), bits=BITS, hidden=64):
        super().__init__()
        self.W1, self.W2 = nn.Linear(10, d_h, bias=False), nn.Linear(8, d_h, bias=False)  # Eq. 3 (no bias)
        self.W3, self.W4 = nn.Linear(bits, d_h, bias=False), nn.Linear(bits, d_h, bias=False)  # Eq. 7
        self.omb, self.mmb = nn.ModuleList(), nn.ModuleList()
        d = d_h
        for l, (H, D) in enumerate(zip(heads, dims)):
            concat = l < len(heads) - 1                     # concat heads except in the last layer (mean)
            self.omb.append(OpAttention(d, H, D, concat))
            self.mmb.append(MchAttention(d, H, D, concat))
            d = H * D if concat else D
        self.head = nn.Sequential(nn.Linear(4 * d + 8, hidden), nn.Tanh(),             # Eq. 6
                                  nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, o, z):
       
        cand = o['cand']                                    # [E,J]
        h_op = self.W1(o['op_x']) + self.W3(z)[:, None]
        h_m = self.W2(o['mch_x']) + self.W4(z)[:, None]
        comp = o['comp'].to(h_op.dtype)                     # [E,M,M,J]
        for omb, mmb in zip(self.omb, self.mmb):
            hc = torch.gather(h_op, 1, cand[..., None].expand(-1, -1, h_op.shape[-1]))  # [E,J,d], layer input
            h_op, h_m = F.elu(omb(h_op, o['op_mask'])), F.elu(mmb(h_m, comp, hc, o['mch_mask']))
        E, J, M = o['avail'].shape
        g_op, g_m = masked_mean(h_op, o['op_alive']), masked_mean(h_m, o['mch_alive'])
        # MLP on the pairs in the action set only; every other pair gets -inf (same result as masking after)
        e, j, m = o['avail'].nonzero(as_tuple=True)
        op_e = h_op[e, cand[e, j]]
        x = torch.cat([op_e, h_m[e, m], g_op[e], g_m[e], o['pair_x'][e, j, m]], -1)   # [P,40]
        logits = torch.full((E, J, M), float('-inf'), dtype=x.dtype, device=x.device)
        logits = logits.index_put((e, j, m), self.head(x).squeeze(-1))
        return logits.view(E, J * M)


def to_torch(obs, device):
    out = {}
    for k, v in obs.items():
        t = torch.from_numpy(np.ascontiguousarray(v))
        out[k] = (t.float() if v.dtype == np.float64 else t).to(device, non_blocking=True)
    return out


def rollout(model, env, z, device, grad=True):
    """Sample one schedule per env (env e uses policy z[e]); returns makespans and log pi(tau | g, z) (Eq. 1)."""
    logp = torch.zeros(env.E, device=device)
    with torch.set_grad_enabled(grad):
        while not env.done.all():
            idx = np.where(~env.done)[0]
            logits = model(to_torch(env.obs(idx), device), z[idx])
            lp = torch.log_softmax(logits, -1)
            a = torch.multinomial(lp.exp(), 1)
            idx_t = torch.from_numpy(idx).to(device)
            logp = logp.index_add(0, idx_t, lp.gather(1, a).squeeze(1))
            act = np.zeros(env.E, dtype=np.int64)
            act[idx] = a.squeeze(1).cpu().numpy()
            env.step(act)
    return env.makespan.copy(), logp

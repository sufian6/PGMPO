"""Average the weights of several checkpoints of one run into a single model (no training).

    python average.py runs/pgmpo_gap/avg.pt runs/pgmpo_gap/model_2500.pt runs/pgmpo_gap/model_3000.pt ...
"""
import sys
import torch


def main():
    out, paths = sys.argv[1], sys.argv[2:]
    cks = [torch.load(p, map_location='cpu', weights_only=False) for p in paths]
    cks = [c.get('model', c) for c in cks]                       # last.pt holds more than the weights
    avg = {k: torch.stack([c[k] for c in cks]).mean(0) if v.is_floating_point() else v for k, v in cks[-1].items()}
    torch.save(avg, out)
    print(f'{out}: average of {len(paths)} checkpoints')


if __name__ == '__main__':
    main()

import argparse
import glob
import json
import os

import torch

from doomagent.dm.agent import pick_device
from doomagent.dm.config import DM
from doomagent.dm.data import MatchSegments, MatchSteps
from doomagent.dm.model import load_model
from doomagent.dm.train import holdout_metrics


def scalars(d):
    return {k: float(v) for k, v in d.items() if isinstance(v, (int, float))}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='teacher-label cross-entropy and accuracy of models on recorded matches')
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--data', nargs='+', required=True, metavar='NAME=DIR', help='folders of ep_*.npz, e.g. map05=data/dm/newmap_map05')
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--seg-len', type=int, default=DM.seg_len, help='window of M1 evaluation (1: no memory)')
    ap.add_argument('--burn-in', type=int, default=None, help='warm-up steps of a window (default: seg-len // 4; 0 for seg-len 1)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    burn = (a.seg_len // 4 if a.seg_len > 1 else 0) if a.burn_in is None else a.burn_in
    dev = pick_device()
    sets = {}
    for item in a.data:
        name, d = item.split('=', 1)
        sets[name] = sorted(glob.glob(os.path.join(d, 'ep_*.npz')))
        print(name, len(sets[name]), 'matches', flush=True)
    res = {}
    for path in a.models:
        m = load_model(path, DM).to(dev)
        res[path] = {}
        for name, files in sets.items():
            ds = (MatchSegments(files, a.seg_len, burn, DM.stack, compact=True) if m.memory
                  else MatchSteps(files, DM.stack))
            out, _ = holdout_metrics(m, ds, m.memory, dev, a.batch)
            res[path][name] = scalars(out)
            print(os.path.basename(path), name, 'ce %.3f acc %.3f' % (out['holdout_ce'], out['holdout_acc']), flush=True)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w') as fh:
        json.dump(res, fh, indent=1)

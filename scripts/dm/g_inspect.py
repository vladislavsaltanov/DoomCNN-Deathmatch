import glob, json, sys
import numpy as np
import torch
from doomagent.dm.data import MatchSegments

CK = [('BC', 'g4a_rg_lru_h512_w128'), ('r1', 'e9_rglru_w128_g4a_r1'), ('r2', 'e9_rglru_w128_g4a_r2'), ('r3', 'e9_rglru_w128_g4a_r3')]

print('=== lam: a = sigmoid(lam), time constant tau = -1/ln(a) steps (init: log-uniform 1..200)')
for lab, n in CK:
    lam = torch.load(f'runs/dm/e9/{n}.pt', map_location='cpu')['state']['gru.lam'].double()
    a = torch.sigmoid(lam)
    tau = -1 / torch.log(a)
    q = lambda x: [float(v) for v in np.percentile(x.numpy(), [0, 5, 50, 95, 100])]
    print('%-3s a   min/p5/med/p95/max %s' % (lab, ' '.join('%.4f' % v for v in q(a))))
    print('    tau min/p5/med/p95/max %s   share tau>100: %.3f  tau>1000: %.3f' % (
        ' '.join('%.1f' % v for v in q(tau)), float((tau > 100).float().mean()), float((tau > 1000).float().mean())))
base = torch.load('runs/dm/e9/g4a_rg_lru_h512_w128.pt', map_location='cpu')['state']['gru.lam'].double()
for lab, n in CK[1:]:
    lam = torch.load(f'runs/dm/e9/{n}.pt', map_location='cpu')['state']['gru.lam'].double()
    d = lam - base
    print('%-3s lam change vs BC: mean %.4f |d| mean %.4f max %.4f' % (lab, float(d.mean()), float(d.abs().mean()), float(d.abs().max())))

print('\n=== per-epoch train/holdout CE inside each round (rows of the log)')
for lab, n in CK:
    L = json.load(open(f'runs/dm/e9/{n}.pt.log.json'))
    for e in L['log']:
        print('%-3s epoch %2d train %.3f/%.3f  hold %.3f/%.3f  minutes %.1f' % (
            lab, e['epoch'], e['train_ce'], e['train_acc'], e['holdout_ce'], e['holdout_acc'], e['minutes']))

print('\n=== share of sampled windows per round (windows * weight), from the config of each run')
for lab, n in CK[1:]:
    c = json.load(open(f'runs/dm/e9/{n}.pt.log.json'))['config']
    W = c['dir_weights']
    rows = []
    for d in c['dirs']:
        fs = sorted(glob.glob(d + '/*.npz'))
        ds = MatchSegments(fs, 128, 32, compact=True)
        rows.append((d, len(fs), len(ds), float(W.get(d, 1.0))))
    tot = sum(r[2] * r[3] for r in rows)
    groups = {}
    for d, f, w, wt in rows:
        g = 'BC' if ('/e9_' not in d) else d.split('_')[-2]
        groups[g] = groups.get(g, 0.0) + w * wt / tot * 100
    print(lab, 'dirs', len(rows), ' shares %:', ' '.join('%s %.1f' % (k, v) for k, v in groups.items()))
    for d, f, w, wt in rows:
        if '/e9_' in d:
            print('     %-46s files %3d windows %4d weight %4.1f share %.1f%%' % (d, f, w, wt, 100 * w * wt / tot))

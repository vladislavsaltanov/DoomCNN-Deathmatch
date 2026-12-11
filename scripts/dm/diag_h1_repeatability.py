"""H1 repeatability diagnostic (design: reports/dm/h1_repeatability_design_2026-12-12.md).
D1 oracle floor (true labels, interp vs nearest-bearing), D2 independence baseline
(true labels + iid resampled empirical errors), D3 geometry decomposition,
D4 depth-error profile. Held_ep only. -> reports/dm/diag_h1_repeatability.json"""
import json
import os
import pickle

import numpy as np
import torch

from doomagent.dm.nav import walls_from_sectors
from doomagent.dm.proximity import (MAX_D, ProximityEncoder, raycast_depths_seg,
                                    repeatability_detail)

MANIFEST = 'data/dm_h1/manifest.json'
LAB = 'data/dm_h1/labels'
CKPT = 'runs/dm/h1_proximity/last.pt'
OUT = 'reports/dm/diag_h1_repeatability.json'


def frames_mm(npz):
    return np.load(npz[:-4] + '.frames.npy', mmap_mode='r')


def label_path(group, npz):
    return os.path.join(LAB, group, os.path.splitext(os.path.basename(npz))[0] + '.npy')


def median(x):
    x = np.asarray(x, float)
    return float(np.median(x)) if len(x) else None


def bucket_median(err, key, edges):
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (key >= lo) & (key < hi)
        out[f'{lo:g}-{hi:g}'] = dict(median=median(err[m]), n=int(m.sum()))
    return out


def main():
    sp = json.load(open(MANIFEST))
    files = sp['held_ep']
    assert files and all('data/dm/r0' in f.replace('\\', '/') or 'data/dm/r1' in f.replace('\\', '/')
                         for f in files), 'split leak'
    with open('data/dm_h1/sectors/map02.pkl', 'rb') as fh:
        walls = walls_from_sectors(pickle.load(fh))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    enc = ProximityEncoder().to(device)
    enc.load_state_dict(torch.load(CKPT, map_location=device)['state'])
    enc.eval()

    eps = []
    with torch.no_grad():
        for f in files:
            lab = np.load(label_path('held_ep', f)).astype(np.float64)
            mm = frames_mm(f)
            preds = np.empty_like(lab)
            for s in range(0, len(lab), 256):
                idx = np.arange(s, min(s + 256, len(lab)))
                fr = torch.from_numpy(np.ascontiguousarray(mm[idx])[:, None].astype(np.float32) / 255.0).to(device)
                preds[idx] = enc(fr)['depth'].cpu().numpy()
            with np.load(f) as z:
                pose = z['pose'].astype(np.float64)
                first = z['first']
            segs = np.array([raycast_depths_seg(walls, x, y, a)[1] for x, y, a in pose])
            eps.append(dict(lab=lab, preds=preds, pose=pose, first=first, segs=segs))
            print('loaded', os.path.basename(f), flush=True)

    def detail_all(preds_key, stride=1, horizon=30):
        parts = []
        for e in eps:
            sl = slice(None, None, stride)
            parts.append(repeatability_detail(e['pose'][sl], e['first'][sl],
                                              e[preds_key][sl].astype(np.float64), e['segs'][sl], horizon=horizon))
        keys = parts[0].keys()
        return {k: np.concatenate([p[k] for p in parts]) for k in keys}

    # sanity anchor: replicate run-1 eval protocol (stride 3, horizon 30 on strided arrays)
    anchor = detail_all('preds', stride=3, horizon=30)
    # plan-text protocol: stride 1, <=30 real steps
    actual = detail_all('preds', stride=1, horizon=30)
    oracle = detail_all('lab', stride=1, horizon=30)

    # D2: iid resampled empirical signed errors (hit rays), seed 0
    rng = np.random.default_rng(0)
    emp = np.concatenate([(e['preds'] - e['lab'])[e['lab'] < MAX_D].ravel() for e in eps])
    for e in eps:
        noise = rng.choice(emp, size=e['lab'].shape, replace=True)
        e['noisy'] = np.clip(e['lab'] + noise, 1.0, MAX_D)
    noisy = detail_all('noisy', stride=1, horizon=30)
    assert abs(noisy['err_interp'].size - actual['err_interp'].size) < 0.34 * actual['err_interp'].size

    # D4
    by_bearing = []
    all_lab = np.concatenate([e['lab'] for e in eps])
    all_pred = np.concatenate([e['preds'] for e in eps])
    hit = all_lab < MAX_D
    for i in range(16):
        by_bearing.append(median(np.abs(all_pred[:, i] - all_lab[:, i])[hit[:, i]]))
    by_dist = bucket_median(np.abs(all_pred - all_lab)[hit], all_lab[hit], [0, 128, 512, 1024])

    report = dict(
        protocol='stride1 horizon30 (plan text) primary; stride3/horizon30 replicates run-1 eval (effective 90 steps)',
        sanity_anchor_run1_protocol=dict(err_interp=median(anchor['err_interp']), n=int(len(anchor['err_interp']))),
        actual=dict(err_interp=median(actual['err_interp']), err_nearest=median(actual['err_nearest']),
                    n=int(len(actual['err_interp']))),
        D1_oracle=dict(err_interp=median(oracle['err_interp']), err_nearest=median(oracle['err_nearest']),
                       n=int(len(oracle['err_interp']))),
        D2_independence=dict(err_interp=median(noisy['err_interp']), err_nearest=median(noisy['err_nearest']),
                             n=int(len(noisy['err_interp'])), emp_err_mean=float(emp.mean()),
                             emp_err_std=float(emp.std())),
        D3=dict(
            by_dist1=bucket_median(actual['err_interp'], actual['dist1'], [0, 128, 512, 1025]),
            by_dhead=bucket_median(actual['err_interp'], actual['dhead'], [15, 45, 120, 181]),
            by_off_frac=bucket_median(actual['err_interp'], actual['off_frac'], [0, 0.25, 0.51]),
            same_seg=dict(median=median(actual['err_interp'][actual['same_seg']]),
                          n=int(actual['same_seg'].sum())),
            diff_seg=dict(median=median(actual['err_interp'][~actual['same_seg']]),
                          n=int((~actual['same_seg']).sum()),
                          frac=float((~actual['same_seg']).mean())),
        ),
        D4=dict(by_bearing=by_bearing, by_true_dist=by_dist),
    )
    with open(OUT, 'w') as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()

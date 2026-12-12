"""H1 proximity encoder training + bar evaluation (TRILOOP plan §3 H1).

Loss: L1 on wall distance (hit rays) + confidence BCE + repeatability self-consistency
on pose pairs <=30 steps apart after a >=15deg heading change (same geometry as the
numpy eval metric). Bars: held_ep median <=40u, repeatability <=32u, held_map
(MAP03-25) median <=64u. Report -> reports/dm/TRILOOP_H1_report.json.
"""
import argparse
import json
import os
import pickle
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from doomagent.dm.nav import walls_from_sectors
from doomagent.dm.proximity import (MAX_D, N_BEARINGS, ProximityEncoder, bearing_offsets,
                                    flip_sample, raycast_depths_seg, repeatability_detail)

MANIFEST = 'data/dm_h1/manifest.json'
LAB = 'data/dm_h1/labels'


def ep_files(group):
    return json.load(open(MANIFEST))[group]


def frames_mm(npz):
    return np.load(npz[:-4] + '.frames.npy', mmap_mode='r')


def label_path(group, npz):
    return os.path.join(LAB, group, os.path.splitext(os.path.basename(npz))[0] + '.npy')


class StepDataset(Dataset):
    def __init__(self, files, group, stride=2):
        self.items = []
        self._mm = {}
        self._lab = {}
        self.rng = np.random.default_rng(1234)
        for i, f in enumerate(files):
            lab = np.load(label_path(group, f), mmap_mode='r')
            self._lab[i] = lab
            for t in range(0, len(lab), stride):
                self.items.append((i, f, t))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        i, f, t = self.items[k]
        if i not in self._mm:
            self._mm[i] = frames_mm(f)
        fr = np.ascontiguousarray(self._mm[i][t])
        lab = np.array(self._lab[i][t])
        if self.rng.random() < 0.5:  # exact mirror augmentation (labels reversed)
            fr, lab = flip_sample(fr, lab)
            fr = np.ascontiguousarray(fr)
        return torch.from_numpy(fr[None].astype(np.float32) / 255.0), torch.from_numpy(lab)


def _geom_key(variant):
    m = re.search(r'map(\d+)', str(variant).lower())
    return 'map' + m.group(1) if m and str(variant).startswith(('obs_', 'newmap_')) else 'map02'


def pair_index(files, group):
    """(file, t, t2) same-life pairs, t2-t in {2,5,10,20,30}, |dheading|>=5deg;
    plus per-file segment-id labels (T,16) for same-wall masking of the rep loss."""
    pairs = []
    seg_by_file = {}
    walls = {}
    for f in files:
        with np.load(f) as z:
            pose = z['pose'].astype(np.float64)
            first = z['first']
            variant = str(z['variant']) if 'variant' in z.files else 'base'
        gk = _geom_key(variant)
        if gk not in walls:
            with open(f'data/dm_h1/sectors/{gk}.pkl', 'rb') as fh:
                walls[gk] = walls_from_sectors(pickle.load(fh))
        seg_by_file[f] = np.array([raycast_depths_seg(walls[gk], x, y, a)[1]
                                   for x, y, a in pose], np.int16)
        idx = np.where(first, np.arange(len(first)), 0)
        starts = np.maximum.accumulate(idx)
        for t in range(len(pose) - 1):
            for k in (2, 5, 10, 20, 30):
                t2 = t + k
                if t2 < len(pose) and starts[t2] == starts[t]:
                    dh = abs((pose[t2, 2] - pose[t, 2] + 180) % 360 - 180)
                    if dh >= 5:
                        pairs.append((f, t, t2))
        del pose
    return pairs, seg_by_file


def rep_loss_torch(enc, batch, device):
    """Same-wall consistency: point P from view-1 prediction (detached target),
    view-2 depth interpolated toward P; masked to bearings whose wall segment
    agrees from both poses (plan: 'odnoi steny' - one wall from two viewpoints)."""
    offs = torch.tensor(bearing_offsets(), dtype=torch.float32, device=device)
    (f1, p1, s1, f2, p2, s2) = batch
    o1, o2 = enc(f1), enc(f2)
    d1, d2 = o1['depth'].detach(), o2['depth']
    wdir = (p1[:, 2:3] + offs[None, :]) * (np.pi / 180.0)
    px = p1[:, 0:1] + d1 * torch.cos(wdir)
    py = p1[:, 1:2] + d1 * torch.sin(wdir)
    vx, vy = px - p2[:, 0:1], py - p2[:, 1:2]
    dist2 = torch.hypot(vx, vy)
    off2 = torch.atan2(vy, vx).rad2deg() - p2[:, 2:3]
    off2 = (off2 + 180) % 360 - 180
    step = 90.0 / N_BEARINGS
    f = ((45 - step / 2) - off2) / step
    ok = (f >= 0) & (f <= N_BEARINGS - 1)
    lo = torch.clamp(torch.floor(f).long(), 0, N_BEARINGS - 2)
    frac = torch.clamp(f - lo.float(), 0, 1)
    interp = d2.gather(1, lo) * (1 - frac) + d2.gather(1, lo + 1) * frac
    near = torch.clamp(torch.round(f).long(), 0, N_BEARINGS - 1)
    same_seg = (s1 == s2.gather(1, near)) & (s1 >= 0)
    mask = ok & same_seg
    err = (interp - dist2).abs()
    return (err * mask).sum() / mask.sum().clamp(min=1) / 100.0


def evaluate(enc, group, device, stride=2, with_rep=True, files=None):
    enc.eval()
    files = ep_files(group) if files is None else files
    errs, near_errs, rep_all = [], [], []
    _walls = {}
    false_wall = missed_wall = tot = 0
    with torch.no_grad():
        for f in files:
            lab = np.load(label_path(group, f))
            mm = frames_mm(f)
            preds = np.empty_like(lab)
            for s in range(0, len(lab), 256):
                idx = np.arange(s, min(s + 256, len(lab)))
                fr = torch.from_numpy(np.ascontiguousarray(mm[idx])[:, None].astype(np.float32) / 255.0).to(device)
                preds[idx] = enc(fr)['depth'].cpu().numpy()
            hit = lab < MAX_D
            e = np.abs(preds - lab)[hit]
            errs.append(e)
            near_errs.append(np.abs(preds - lab)[hit & (lab <= 512)])
            false_wall += int(((preds <= 256) & (lab >= 512)).sum())
            missed_wall += int(((lab <= 256) & (preds >= 512)).sum())
            tot += lab.size
            if with_rep and group in ('held_ep', 'held_map'):
                with np.load(f) as z:
                    pose = z['pose'].astype(np.float64)
                    first = z['first']
                    variant = str(z['variant']) if 'variant' in z.files else 'base'
                gk = _geom_key(variant)
                if gk not in _walls:
                    with open(f'data/dm_h1/sectors/{gk}.pkl', 'rb') as fh:
                        _walls[gk] = walls_from_sectors(pickle.load(fh))
                segs = np.array([raycast_depths_seg(_walls[gk], x, y, a)[1] for x, y, a in pose])
                rep_all.append(repeatability_detail(pose, first, preds.astype(np.float64), segs))
    enc.train()
    out = dict(median_err=float(np.median(np.concatenate(errs))) if errs else None,
               median_err_near512=float(np.median(np.concatenate(near_errs))) if near_errs else None,
               false_wall_rate=false_wall / max(tot, 1), missed_wall_rate=missed_wall / max(tot, 1),
               n_rays=int(tot))
    if rep_all:
        r = {k: np.concatenate([p[k] for p in rep_all]) for k in rep_all[0]}
        out['repeatability_median'] = float(np.median(r['err_interp'])) if len(r['err_interp']) else None
        out['repeatability_n'] = int(len(r['err_interp']))
        out['repeatability_same_seg_median'] = (float(np.median(r['err_interp'][r['same_seg']]))
                                                if r['same_seg'].any() else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--bs', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--rep-weight', type=float, default=0.5)
    ap.add_argument('--kill-checks', action='store_true',
                    help='run-3 falsifier gates at epochs 1/4/8 (minimax thresholds)')
    ap.add_argument('--out', default='runs/dm/h1_proximity')
    ap.add_argument('--report', default='reports/dm/TRILOOP_H1_report.json')
    ap.add_argument('--eval-only', action='store_true')
    ap.add_argument('--max-steps', type=int, default=0, help='smoke cap per epoch')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(0)
    enc = ProximityEncoder().to(device)
    ckpt = os.path.join(args.out, 'last.pt')
    if args.eval_only:
        enc.load_state_dict(torch.load(ckpt, map_location=device)['state'])
    else:
        ds = StepDataset(ep_files('train'), 'train', stride=2)
        dl = DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=0)
        print('train samples', len(ds), flush=True)
        if args.rep_weight > 0:
            pairs, seg_by_file = pair_index(ep_files('train'), 'train')
            print('rep pairs', len(pairs), flush=True)
        else:
            pairs, seg_by_file = None, None
            print('rep loss OFF (run-3 bundle)', flush=True)
        rng = np.random.default_rng(0)
        pair_mm = {}

        def pair_batch(n=32):
            pick = [pairs[i] for i in rng.integers(0, len(pairs), n)]
            frs, poss, segs = [], [], []
            for f, t, t2 in pick:
                if f not in pair_mm:
                    pair_mm[f] = (frames_mm(f), None)
                    with np.load(f) as z:
                        pair_mm[f] = (pair_mm[f][0], z['pose'].astype(np.float32))
                mm, pose = pair_mm[f]
                frs.append(np.ascontiguousarray(mm[t])); poss.append(pose[t]); segs.append(seg_by_file[f][t])
                frs.append(np.ascontiguousarray(mm[t2])); poss.append(pose[t2]); segs.append(seg_by_file[f][t2])
            frames = torch.from_numpy(np.stack(frs)[:, None].astype(np.float32) / 255.0).to(device)
            poss_t = torch.from_numpy(np.stack(poss)).to(device)
            segs_t = torch.from_numpy(np.stack(segs).astype(np.int64)).to(device)
            return frames, poss_t, segs_t

        opt = torch.optim.AdamW(enc.parameters(), lr=args.lr, weight_decay=1e-4)
        total_steps = args.epochs * len(dl)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps)
        t0 = time.time()
        for ep in range(args.epochs):
            run = dict(d=0.0, c=0.0, r=0.0, n=0)
            for bi, (fr, lab) in enumerate(dl):
                if args.max_steps and bi >= args.max_steps:
                    break
                fr, lab = fr.to(device), lab.to(device)
                o = enc(fr)
                hit = lab < MAX_D
                dloss = (o['depth'] - lab).abs()[hit].mean() / 100.0
                closs = F.binary_cross_entropy_with_logits(o['conf_logit'], hit.float())
                if args.rep_weight > 0:
                    frames, poss, segs_t = pair_batch()
                    rloss = rep_loss_torch(enc, (frames[0::2], poss[0::2], segs_t[0::2],
                                                 frames[1::2], poss[1::2], segs_t[1::2]), device)
                else:
                    rloss = torch.zeros((), device=device)
                loss = dloss + 0.25 * closs + args.rep_weight * rloss
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(enc.parameters(), 5.0)
                opt.step(); sched.step()
                run['d'] += dloss.item(); run['c'] += closs.item(); run['r'] += rloss.item(); run['n'] += 1
                if bi % 200 == 0:
                    print(f"ep{ep} step{bi} d={dloss.item():.3f} c={closs.item():.3f} r={rloss.item():.3f} "
                          f"t={time.time()-t0:.0f}s", flush=True)
            print(f"epoch {ep} mean d={run['d']/max(run['n'],1):.3f} c={run['c']/max(run['n'],1):.3f} "
                  f"r={run['r']/max(run['n'],1):.3f} ({time.time()-t0:.0f}s)", flush=True)
            torch.save(dict(state=enc.state_dict()), ckpt)
            if args.kill_checks and ep in (0, 3, 7):
                dep = evaluate(enc, 'held_ep', device, with_rep=False)
                dmap = evaluate(enc, 'held_map', device, with_rep=False) if ep >= 3 else None
                d8 = evaluate(enc, 'held_ep', device, with_rep=True,
                              files=ep_files('held_ep')[:8]) if ep == 7 else None
                print(f"KILLCHECK ep{ep}: held_ep depth={dep['median_err']:.1f} "
                      f"held_map={None if dmap is None else round(dmap['median_err'], 1)} "
                      f"same_seg8={None if d8 is None else round(d8.get('repeatability_same_seg_median') or -1, 1)}",
                      flush=True)
                breach = ((ep == 0 and dep['median_err'] > 80) or
                          (ep == 3 and (dep['median_err'] > 50 or dmap['median_err'] > 95)) or
                          (ep == 7 and (dep['median_err'] > 26 or
                                        (d8.get('repeatability_same_seg_median') or 999) > 48)))
                if breach:
                    with open(args.report, 'w') as fh:
                        json.dump(dict(config=vars(args), killed_at_epoch=ep,
                                       verdict='KILLED by falsifier gate'), fh, indent=1)
                    print('KILLED by falsifier gate, stopping', flush=True)
                    return
    res = {g: evaluate(enc, g, device) for g in ('held_ep', 'held_map', 'map01')}
    bars = dict(
        held_ep_median_le40=res['held_ep']['median_err'] is not None and res['held_ep']['median_err'] <= 40,
        repeatability_le32=res['held_ep'].get('repeatability_same_seg_median') is not None
        and res['held_ep']['repeatability_same_seg_median'] <= 32,  # plan text: ONE wall
        held_map_median_le64=res['held_map']['median_err'] is not None and res['held_map']['median_err'] <= 64,
    )
    report = dict(config=vars(args), device=device, results=res, bars=bars,
                  verdict='PASS' if all(bars.values()) else 'FAIL')
    with open(args.report, 'w') as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report, indent=1), flush=True)


if __name__ == '__main__':
    main()

"""On-policy probe: can the student's plan/memory state predict imminent stuck/displacement?

Uses DAgger rollouts (student-visited states): encode p_pre per step with the student checkpoint
via the dagger cache, targets from recorded privileged pose:
  disp17_t = ||pose_t - pose_{t-17}|| (log1p), stuck_t = pos_stuck label (same def as gate).
Grouped-by-episode CV (ep_idx % 3 folds), LogisticRegression AUC for stuck, Ridge R2 for log-disp.
Inputs compared: [p_pre] vs [p_pre + mean-pooled slots]. CPU/GPU: runs on cuda if available.
"""
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import glob
import json

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from doomagent.dm.config import DM
from doomagent.dm.corticalloop_s3 import _pad_chunk, load_cached_episode, load_episode_labels
from doomagent.dm.model import load_model


@torch.no_grad()
def collect(model, items, dev, max_eps):
    Xp, Xs, y_stuck, y_disp, ep_ids = [], [], [], [], []
    model.eval()
    for ei, it in enumerate(items[:max_eps]):
        ep = load_cached_episode(it)
        lbl = load_episode_labels(it)
        with np.load(it['npz']) as z:
            pose = np.asarray(z['pose'], dtype=np.float64)
        T = len(pose)
        disp = np.full(T, np.nan)
        if T > 17:
            disp[17:] = np.hypot(pose[17:, 0] - pose[:-17, 0], pose[17:, 1] - pose[:-17, 1])
        st = model.init_state(1, device=dev)
        for s in range(0, T, 32):
            ch = _pad_chunk(ep, s, 32, is_chunk0=(s == 0))
            z0 = torch.from_numpy(ch['z0'][None]).to(dev)
            m0 = torch.from_numpy(ch['m0'][None]).to(dev)
            pa = torch.from_numpy(ch['prev_action'][None]).to(dev)
            rsp = torch.from_numpy(ch['respawn'][None]).to(dev)
            mf = torch.from_numpy(ch['match_first'][None]).to(dev)
            p_pre, st, _, _dm, _dt, _aux = model.encode_s2_from_cache(z0, m0, state=st, prev_actions=pa,
                                                      first=rsp, match_first=mf, num_loops=4, collect_diag=False)
            st = st.detach()
            slots_mean = model.last_slots[0].float().mean(dim=1).cpu().numpy()  # (32,128)
            vm = ch['valid']
            gidx = s + np.where(vm)[0]  # global step indices of valid positions (vm is seg_len-padded)
            Xp.append(p_pre[0, vm].float().cpu().numpy())
            Xs.append(slots_mean[vm])
            y_stuck.append(lbl['pos_stuck'][gidx])
            y_disp.append(disp[gidx])
            ep_ids.append(np.full(int(vm.sum()), ei))
    return (np.concatenate(Xp), np.concatenate(Xs), np.concatenate(y_stuck),
            np.concatenate(y_disp), np.concatenate(ep_ids))


def probe(X, y_stuck, y_disp, ep_ids, name):
    folds = ep_ids % 3
    aucs, r2s = [], []
    ok_disp = ~np.isnan(y_disp)
    for f in range(3):
        tr, te = folds != f, folds == f
        if len(np.unique(y_stuck[te])) > 1 and len(np.unique(y_stuck[tr])) > 1:
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced').fit(sc.transform(X[tr]), y_stuck[tr].astype(int))
            aucs.append(float(roc_auc_score(y_stuck[te], clf.predict_proba(sc.transform(X[te]))[:, 1])))
        mtr, mte = tr & ok_disp, te & ok_disp
        if mtr.sum() > 100 and mte.sum() > 100:
            sc = StandardScaler().fit(X[mtr])
            reg = Ridge(alpha=10.0).fit(sc.transform(X[mtr]), np.log1p(y_disp[mtr]))
            r2s.append(float(r2_score(np.log1p(y_disp[mte]), reg.predict(sc.transform(X[mte])))))
    out = dict(inputs=name, stuck_auc=round(float(np.mean(aucs)), 4) if aucs else None,
               logdisp_r2=round(float(np.mean(r2s)), 4) if r2s else None,
               stuck_rate=round(float(y_stuck.mean()), 4), n=int(len(y_stuck)))
    print(json.dumps(out), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='runs/dm/stage4_v1_ppo/best.pt')
    ap.add_argument('--data-dir', default='data/dm/dagger_v1')
    ap.add_argument('--cache-dir', default='E:/OtherProjects/DoomCNN/DoomCNN/data/dm_cache_cl_fp16/dagger_v1')
    ap.add_argument('--max-eps', type=int, default=46)
    ap.add_argument('--out', default='reports/dm/probe_disp17_dagger.json')
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    items = []
    for p in sorted(glob.glob(os.path.join(args.data_dir, 'ep_*.npz'))):
        items.append({'npz': p, 'cache': os.path.join(args.cache_dir, os.path.basename(p)),
                      'dir': 'dagger_v1', 'weight': 1.0})
    model = load_model(args.ckpt, DM).to(dev).eval()
    Xp, Xs, ys, yd, ep_ids = collect(model, items, dev, args.max_eps)
    res = {'ckpt': args.ckpt, 'n_eps': min(len(items), args.max_eps),
           'p_pre': probe(Xp, ys, yd, ep_ids, 'p_pre'),
           'p_pre+slots': probe(np.concatenate([Xp, Xs], 1), ys, yd, ep_ids, 'p_pre+slots_mean'),
           'slots': probe(Xs, ys, yd, ep_ids, 'slots_mean')}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(res, open(args.out, 'w'), indent=2)
    print('saved', args.out, flush=True)


if __name__ == '__main__':
    main()

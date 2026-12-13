"""R5+U1 understanding probes (minimax restructure sequence, no training):
R5: teacher-action agreement of linear probes on feature sets
  (a) [h_s1,p_pre] (b) +goal dir/dist+mode (c) +pose/bot/depth privileged.
  Kill R1 line if (b)-(a) < 5pp on move.
U1: geodesic route-direction probe (16 bins, A* lookahead labels vs Euclid baseline)
  on [h_s1,p_pre,z0pool,prox]. Kill if probe <= Euclid+5pp or <=25% acc.
Features from current ckpt (step_00602k) on dagger_triloop eps + cache. -> reports/dm/diag_understanding_probes.json"""
import glob
import json
import os
import pickle

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from doomagent.dm.config import BOT, DM
from doomagent.dm.corticalloop_s3 import compute_positional_stuck  # noqa: F401  (parity of labels)
from doomagent.dm.model import load_model
from doomagent.dm.nav import NavGrid, lookahead

import os as _os
CKPT = _os.environ.get('DIAG_CKPT', 'runs/dm/triloop_ppo/step_00602k.pt')
CACHE = 'data/dm_cache_triloop_fp16/dagger_triloop'
SRC = 'data/dm/dagger_triloop'
SECTORS = 'data/dm_h1/sectors'
STRIDE = 3


def extract(ckpt_model, files, device):
    rows = []
    navs = {}
    for f in files:
        name = os.path.basename(f)
        with np.load(f) as z:
            pose = z['pose'].astype(np.float64)
            actions = z['actions'].astype(np.int64)
            executed = (z['executed'] if 'executed' in z.files else z['actions']).astype(np.int64)
            first = z['first']
            vec = z['vec']
            goal = z['goal'].astype(np.float64)
            modes = z['modes'].astype(int)
            botvis = z['bot_visible']
            enemy_x = z['enemy_x'].astype(np.float64)
            variant = str(z['variant'])
        with np.load(os.path.join(CACHE, name)) as c:
            z0 = c['z0'].astype(np.float32)
            m0 = c['m0'].astype(np.float32)
            hs1 = c['h_s1'].astype(np.float32)
            prox_d = c['prox_depth'].astype(np.float32)
            prox_c = c['prox_conf'].astype(np.float32)
        # map key for sectors
        import re
        mm = re.search(r'map(\d+)', variant.lower())
        gk = 'map' + mm.group(1) if mm else 'map02'
        if gk not in navs:
            with open(os.path.join(SECTORS, gk + '.pkl'), 'rb') as fh:
                navs[gk] = NavGrid(pickle.load(fh))
        nav = navs[gk]
        T = len(pose)
        # p_pre via encode_s2_from_cache chunked (state carry)
        ppres = []
        st = None
        with torch.no_grad():
            for s in range(0, T, 256):
                e = min(s + 256, T)
                z0t = torch.from_numpy(z0[None, s:e]).to(device)
                m0t = torch.from_numpy(m0[None, s:e]).to(device)
                prev = torch.from_numpy(executed[None, s:e]).to(device)
                first_t = torch.from_numpy(first[None, s:e]).to(device)
                p_pre, st, *_ = ckpt_model.encode_s2_from_cache(
                    z0t, m0t, state=st, prev_actions=prev, first=first_t, collect_diag=False,
                    prox=(torch.from_numpy(prox_d[None, s:e]).to(device),
                          torch.from_numpy(prox_c[None, s:e]).to(device)))
                st = st.detach()
                ppres.append(p_pre[0].float().cpu().numpy())
        p_pre = np.concatenate(ppres)
        z0pool = z0.mean(axis=1).reshape(T, -1)  # (T,48)
        proxfeat = np.concatenate([np.log(np.clip(prox_d, 1, 1024)), prox_c], axis=1)
        # privileged features
        heading = np.radians(pose[:, 2])
        dgoal = goal - pose[:, :2]
        gdist = np.linalg.norm(dgoal, axis=1)
        gdir_ang = np.arctan2(dgoal[:, 1], dgoal[:, 0]) - heading
        priv_b = np.stack([np.cos(gdir_ang), np.sin(gdir_ang), np.log1p(gdist) / 8.0], axis=1)
        mode_oh = np.eye(5)[np.clip(modes, 0, 4)]
        priv_c = np.concatenate([
            np.stack([np.cos(heading), np.sin(heading)], axis=1),
            botvis.astype(np.float32)[:, None], (enemy_x / 8.0)[:, None],
            np.clip(gdist, 0, 4096)[:, None] / 4096.0], axis=1)
        # U1 labels: geodesic direction bin (16) via A* lookahead (stride subsample later)
        u1 = np.full(T, -1)
        euclid = np.full(T, -1)
        for t in range(0, T, 5):
            if not np.all(np.isfinite(goal[t])) or not np.all(np.isfinite(pose[t, :2])):
                continue
            path = nav.path(tuple(pose[t, :2]), tuple(goal[t]))
            if not path:
                continue
            la = lookahead(path, pose[t, 0], pose[t, 1], 64.0)
            if la is None:
                continue
            rel = np.degrees(np.arctan2(la[1] - pose[t, 1], la[0] - pose[t, 0]) - heading[t])
            u1[t] = int(((rel + 180.0) % 360.0) // 22.5) % 16
            rel_e = np.degrees(np.arctan2(dgoal[t, 1], dgoal[t, 0]) - heading[t])
            euclid[t] = int(((rel_e + 180.0) % 360.0) // 22.5) % 16
        rows.append(dict(hs1=hs1, p_pre=p_pre, z0pool=z0pool, prox=proxfeat,
                         priv_b=np.concatenate([priv_b, mode_oh], axis=1), priv_c=priv_c,
                         actions=actions, u1=u1, euclid=euclid, first=first))
        print('extracted', name, flush=True)
    return rows


def stack(rows, key, stride=STRIDE):
    return np.concatenate([r[key][::stride] for r in rows])


def probe_acc(Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=400, C=1.0)
    clf.fit(sc.transform(Xtr), ytr)
    return float(clf.score(sc.transform(Xte), yte))


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model(CKPT, DM).to(device).eval()
    files = sorted(glob.glob(SRC + '/ep_*.npz'))
    rows = extract(model, files, device)
    tr = [r for i, r in enumerate(rows) if i % 3 != 2]
    te = [r for i, r in enumerate(rows) if i % 3 == 2]

    def feats(rs, keys):
        return np.nan_to_num(np.concatenate(
            [np.concatenate([r[k][::STRIDE] for k in keys], axis=1) for r in rs]))

    out = {}
    # R5: move agreement (and turn) per feature set
    for head, hi in (('move', 0), ('turn', 1)):
        ytr = np.concatenate([r['actions'][::STRIDE, hi] for r in tr])
        yte = np.concatenate([r['actions'][::STRIDE, hi] for r in te])
        acc = {}
        for name, keys in (('a_hs1_ppre', ('hs1', 'p_pre')),
                           ('b_plus_route_mode', ('hs1', 'p_pre', 'priv_b')),
                           ('c_plus_privileged', ('hs1', 'p_pre', 'priv_b', 'priv_c'))):
            acc[name] = probe_acc(feats(tr, keys), ytr, feats(te, keys), yte)
        out[f'R5_{head}'] = acc
        print(f'R5 {head}', acc, flush=True)
    # U1: geodesic direction probe per feature set + Euclid baseline accuracy
    ytr = np.concatenate([r['u1'][::STRIDE] for r in tr])
    yte = np.concatenate([r['u1'][::STRIDE] for r in te])
    eu_te = np.concatenate([r['euclid'][::STRIDE] for r in te])
    ok = (yte >= 0) & (eu_te >= 0)
    euclid_acc = float((eu_te[ok] == yte[ok]).mean())
    u1 = {'euclid_baseline': euclid_acc, 'chance': 1 / 16}
    for name, keys in (('hs1_ppre', ('hs1', 'p_pre')),
                       ('z0pool_prox', ('z0pool', 'prox')),
                       ('all', ('hs1', 'p_pre', 'z0pool', 'prox'))):
        Xtr = feats(tr, keys); Xte = feats(te, keys)
        mtr = ytr >= 0
        u1[name] = probe_acc(Xtr[mtr], ytr[mtr], Xte[ok], yte[ok])
    out['U1'] = u1
    out['R5_move_gain_b_over_a'] = out['R5_move']['b_plus_route_mode'] - out['R5_move']['a_hs1_ppre']
    out['kill_R1_line'] = bool(out['R5_move_gain_b_over_a'] < 0.05 or
                               u1['all'] <= euclid_acc + 0.05 or u1['all'] <= 0.25)
    with open('reports/dm/diag_understanding_probes.json', 'w') as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()

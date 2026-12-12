"""H2 probe parity: linear-probe stuck AUC from h_s1 + per-head teacher agreement,
new tract vs historical bc_s1 on identical held episodes (plan §3 H2 bar, R2 ruling).
bc_s1 used ONLY as probe reference (no weights/init/targets). -> reports/dm/TRILOOP_H2_probes.json"""
import importlib.util
import json
import os

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from doomagent.dm.config import DM
from doomagent.dm.corticalloop import CorticalLoop
from doomagent.dm.corticalloop_s3 import compute_positional_stuck
from doomagent.dm.data import life_starts, stack_at
from doomagent.dm.model import load_model

_spec = importlib.util.spec_from_file_location(
    'train_h2_vision', os.path.join(os.path.dirname(__file__), 'train_h2_vision.py'))
h2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(h2)


def extract(model, files, device):
    model.eval()
    feats, labels, acts = [], [], []
    agree = {h: [0, 0] for h in ('move', 'turn', 'fire', 'weapon')}
    with torch.no_grad():
        for f in files:
            with np.load(f) as z:
                vec = z['vec'].astype(np.float32)
                executed = (z['executed'] if 'executed' in z.files else z['actions']).astype(np.int64)
                actions = z['actions'].astype(np.int64)
                first = z['first']
                pose = z['pose'].astype(np.float64)
                vis = z['bot_visible']
            mm = np.load(f[:-4] + '.frames.npy', mmap_mode='r')
            starts = life_starts(first)
            T = len(vec)
            state = None
            hs = []
            for s in range(0, T, 128):
                e = min(s + 128, T)
                fr = np.stack([stack_at(mm, t, starts[t], DM.stack) for t in range(s, e)])
                fr_t = torch.from_numpy(fr[None]).to(device)
                vec_t = torch.from_numpy(vec[None, s:e]).to(device)
                prev_t = torch.from_numpy(executed[None, s:e]).to(device)
                first_t = torch.from_numpy(first[None, s:e]).to(device)
                _, _, h, state = model.encode_s1(fr_t, vec_t, state=state,
                                                  prev_actions=prev_t, first=first_t)
                hs.append(h[0].float().cpu().numpy())
                with torch.no_grad():
                    act = torch.from_numpy(actions[None, s:e]).to(device)
                    hh = h.float()
                    preds = dict(move=model.head_move(hh).argmax(-1),
                                 turn=model.head_turn(torch.cat(
                                     [hh, model.move_embed(act[..., 0])], dim=-1)).argmax(-1),
                                 fire=model.head_fire(hh).argmax(-1),
                                 weapon=model.head_weapon(hh).argmax(-1))
                    for i, hn in enumerate(agree):
                        agree[hn][0] += int((preds[hn][0] == act[0, :, i]).sum())
                        agree[hn][1] += e - s
            feats.append(np.concatenate(hs))
            labels.append(compute_positional_stuck(first, pose, vis))
            acts.append(actions)
    agreement = {k: v[0] / max(v[1], 1) for k, v in agree.items()}
    return feats, labels, agreement


def probe_auc(feats, labels, fit_feats=None, fit_labels=None):
    """Grouped-split probe by default; if fit_* given, fit on those (train episodes)
    and score on feats/labels (held) — stabler with rare stuck positives."""
    if fit_feats is not None:
        Xtr = np.concatenate(fit_feats); ytr = np.concatenate(fit_labels).astype(int)
        X = np.concatenate(feats); y = np.concatenate(labels).astype(int)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit((Xtr - mu) / sd, ytr)
        p = clf.predict_proba((X - mu) / sd)[:, 1]
        return float(roc_auc_score(y, p)), int(len(y)), float(y.mean())
    X = np.concatenate(feats)
    y = np.concatenate(labels).astype(int)
    ep_id = np.concatenate([np.full(len(f), i) for i, f in enumerate(feats)])
    tr, te = ep_id % 3 != 2, ep_id % 3 == 2
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    clf = LogisticRegression(max_iter=1000, C=1.0)
    clf.fit((X[tr] - mu) / sd, y[tr])
    p = clf.predict_proba((X[te] - mu) / sd)[:, 1]
    return float(roc_auc_score(y[te], p)), int(te.sum()), float(y[te].mean())


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    _, held = h2.collect_files()
    new_model = CorticalLoop(DM, aux=True)
    ck = torch.load('runs/dm/h2_vision/last.pt', map_location='cpu')
    missing, unexpected = new_model.load_state_dict(ck['state'], strict=False)
    new_model = new_model.to(device)
    print(f'new tract loaded: {len(missing)} missing (System2 fresh), {len(unexpected)} unexpected', flush=True)
    ref_model = load_model('runs/dm/corticalloop_s1/bc_s1.pt', DM).to(device)
    train_files, _ = h2.collect_files()
    fit_sample = train_files[::12][:48]
    out = {}
    for name, model in (('new_tract', new_model), ('bc_s1_ref', ref_model)):
        feats, labels, agreement = extract(model, held, device)
        auc, n, prev = probe_auc(feats, labels)
        fit_feats, fit_labels, _ = extract(model, fit_sample, device)
        auc_fit, n_fit, prev_fit = probe_auc(feats, labels, fit_feats, fit_labels)
        out[name] = dict(stuck_auc=auc, n_test=n, stuck_prev=prev, agreement=agreement,
                         stuck_auc_trainfit=auc_fit, fit_prev=prev_fit)
        print(name, out[name], flush=True)
    out['delta_auc_new_minus_bc_s1'] = out['new_tract']['stuck_auc'] - out['bc_s1_ref']['stuck_auc']
    out['delta_auc_trainfit_new_minus_bc_s1'] = (out['new_tract']['stuck_auc_trainfit']
                                                 - out['bc_s1_ref']['stuck_auc_trainfit'])
    out['held_files'] = [os.path.basename(f) for f in held]
    with open('reports/dm/TRILOOP_H2_probes.json', 'w') as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()

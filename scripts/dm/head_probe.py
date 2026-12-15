"""Step 0 (V7 plan): forward S2 over all clean caches -> cache d_nav = w_nav(p_pre) (fp32)
+ offline per-mode metrics of 602k policy heads vs teacher labels.

Outputs: data/dm_dnav/<ds>/<ep>.npz ['d_nav' (T,24) fp32], reports/dm/head_probe_metrics.json
"""
import argparse
import glob
import json
import os
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch

sys.path.insert(0, os.path.join('scripts', 'dm'))
from train_triloop_bc import CACHE_ROOT, SRC_ROOT, discover_items, load_full, pad_chunk  # noqa: E402
from doomagent.dm.config import DM  # noqa: E402
from doomagent.dm.model import load_model  # noqa: E402

CKPT = 'runs/dm/triloop_ppo/step_00602k.pt'
MODES = ('combat', 'chase', 'gear', 'items', 'patrol')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=CKPT)
    ap.add_argument('--out-root', default='data/dm_dnav')
    ap.add_argument('--seg-len', type=int, default=64)
    ap.add_argument('--limit-eps', type=int, default=0)
    ap.add_argument('--report', default='reports/dm/head_probe_metrics.json')
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    roots = [(CACHE_ROOT, SRC_ROOT), ('data/dm_cache_scaling_fp16', 'data/dm_scaling')]
    items = discover_items(roots)
    items = [it for it in items if it['ds'] != 'h2_round0' and os.path.basename(it['npz']) not in ('',)]
    # exclude smoke leftovers? scaling is clean full set
    if a.limit_eps:
        items = items[:a.limit_eps]
    print(f'items: {len(items)} episodes', flush=True)

    model = load_model(a.ckpt, DM).to(dev).eval()
    model.route_off = True
    model.aim_on = False
    model.tracker_on = False

    cnt = dict(n=0, move_ok=0, turn_ok=0, fire_ok=0, weapon_ok=0,
               fire_tp=0, fire_pred=0, fire_true=0,
               w_tp=0, w_pred=0, w_true=0,
               combat_n=0, combat_fire_tp=0, combat_fire_pred=0, combat_fire_true=0)
    mode_stats = {m: dict(n=0, move_ok=0, turn_ok=0) for m in MODES}
    t0 = time.time()
    for i, it in enumerate(items, 1):
        ep = load_full(it)
        T = len(ep['action'])
        ds = it['ds']
        out_dir = os.path.join(a.out_root, ds)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, os.path.basename(it['cache']))
        d_nav_all = np.zeros((T, 24), dtype=np.float32)
        st = None
        with torch.no_grad():
            for start in range(0, T, a.seg_len):
                is0 = start == 0
                ch = pad_chunk(ep, start, a.seg_len, is0)
                n = max(0, min(T, start + a.seg_len) - start)
                z0 = torch.from_numpy(ch['z0'][None]).to(dev)
                m0 = torch.from_numpy(ch['m0'][None]).to(dev)
                hs = torch.from_numpy(ch['h_s1'][None]).to(dev)
                prev = torch.from_numpy(ch['prev_action'][None]).to(dev)
                first = torch.from_numpy(ch['respawn'][None]).to(dev)
                mf = torch.from_numpy(ch['match_first'][None]).to(dev)
                prox = (torch.from_numpy(ch['prox_depth'][None]).to(dev),
                        torch.from_numpy(ch['prox_conf'][None]).to(dev))
                p_pre, st, *_ = model.encode_s2_from_cache(
                    z0, m0, state=st, prev_actions=prev, first=first, match_first=mf,
                    collect_diag=False, prox=prox)
                dn = model.w_nav(p_pre.float())[0, :n]
                d_nav_all[start:start + n] = dn.cpu().numpy()
                if n <= 0:
                    continue
                model.eval()
                lg = model.decode_logits(hs[:, :n].float(), p_pre=p_pre[:, :n].float(), zero_plan=False)[0]
                pm = lg[:, :9].argmax(-1).cpu().numpy()
                pt = lg[:, 9:24].argmax(-1).cpu().numpy()
                pf = lg[:, 24:26].argmax(-1).cpu().numpy()
                pw = lg[:, 26:28].argmax(-1).cpu().numpy()
                act = ch['action'][:n]
                md = ch['mode'][:n]
                cnt['n'] += n
                cnt['move_ok'] += int((pm == act[:, 0]).sum())
                cnt['turn_ok'] += int((pt == act[:, 1]).sum())
                cnt['fire_ok'] += int((pf == act[:, 2]).sum())
                cnt['weapon_ok'] += int((pw == act[:, 3]).sum())
                ft = (act[:, 2] == 1); fp_ = (pf == 1)
                cnt['fire_tp'] += int((ft & fp_).sum()); cnt['fire_pred'] += int(fp_.sum()); cnt['fire_true'] += int(ft.sum())
                wt = (act[:, 3] == 1); wp = (pw == 1)
                cnt['w_tp'] += int((wt & wp).sum()); cnt['w_pred'] += int(wp.sum()); cnt['w_true'] += int(wt.sum())
                comb = md == 0
                if comb.any():
                    cnt['combat_n'] += int(comb.sum())
                    cnt['combat_fire_tp'] += int((ft[comb] & fp_[comb]).sum())
                    cnt['combat_fire_pred'] += int(fp_[comb].sum())
                    cnt['combat_fire_true'] += int(ft[comb].sum())
                for mi, mname in enumerate(MODES):
                    sel = md == mi
                    if sel.any():
                        ms = mode_stats[mname]
                        ms['n'] += int(sel.sum())
                        ms['move_ok'] += int((pm[sel] == act[sel, 0]).sum())
                        ms['turn_ok'] += int((pt[sel] == act[sel, 1]).sum())
                st = st.detach()
        np.savez_compressed(out_path, d_nav=d_nav_all)
        if i % 50 == 0 or i == len(items):
            print(f'{i}/{len(items)} eps, {cnt["n"]} steps, {time.time()-t0:.0f}s', flush=True)

    def prf(tp, pred, true):
        p = tp / max(pred, 1); r = tp / max(true, 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        return dict(precision=round(p, 4), recall=round(r, 4), f1=round(f1, 4),
                    pred=pred, true=true)

    res = dict(n_eps=len(items), steps=cnt['n'],
               move_acc=round(cnt['move_ok'] / max(cnt['n'], 1), 4),
               turn_acc=round(cnt['turn_ok'] / max(cnt['n'], 1), 4),
               fire_acc=round(cnt['fire_ok'] / max(cnt['n'], 1), 4),
               weapon_acc=round(cnt['weapon_ok'] / max(cnt['n'], 1), 4),
               fire_overall=prf(cnt['fire_tp'], cnt['fire_pred'], cnt['fire_true']),
               fire_combat=prf(cnt['combat_fire_tp'], cnt['combat_fire_pred'], cnt['combat_fire_true']),
               weapon_switch=prf(cnt['w_tp'], cnt['w_pred'], cnt['w_true']),
               weapon_pred_rate=round(cnt['w_pred'] / max(cnt['n'], 1), 4),
               per_mode={m: dict(n=v['n'],
                                 move_acc=round(v['move_ok'] / max(v['n'], 1), 4),
                                 turn_acc=round(v['turn_ok'] / max(v['n'], 1), 4))
                         for m, v in mode_stats.items()})
    json.dump(res, open(a.report, 'w'), indent=1)
    print(json.dumps(res, indent=1))
    print('saved', a.report, flush=True)


if __name__ == '__main__':
    main()

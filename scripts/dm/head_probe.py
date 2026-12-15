"""Step 0 (V7 plan): batched forward S2 over clean caches -> cache d_nav = w_nav(p_pre) fp32
+ offline per-mode metrics of 602k policy heads vs teacher labels.

B=8 episodes batched per chunk (seg=64), state carried sequentially per batch.
Outputs: data/dm_dnav/<ds>/<ep>.npz ['d_nav' (T,24) fp32], reports/dm/head_probe_metrics.json
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch

sys.path.insert(0, os.path.join('scripts', 'dm'))
from train_triloop_bc import CACHE_ROOT, SRC_ROOT, discover_items, load_full  # noqa: E402
from doomagent.dm.config import DM  # noqa: E402
from doomagent.dm.model import load_model  # noqa: E402

CKPT = 'runs/dm/triloop_ppo/step_00602k.pt'
MODES = ('combat', 'chase', 'gear', 'items', 'patrol')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=CKPT)
    ap.add_argument('--out-root', default='data/dm_dnav')
    ap.add_argument('--seg-len', type=int, default=64)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--limit-eps', type=int, default=0)
    ap.add_argument('--report', default='reports/dm/head_probe_metrics.json')
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    roots = [(CACHE_ROOT, SRC_ROOT), ('data/dm_cache_scaling_fp16', 'data/dm_scaling')]
    items = discover_items(roots)
    items = [it for it in items if it['ds'] != 'h2_round0']
    if a.limit_eps:
        items = items[:a.limit_eps]
    # group by approximate length to reduce padding: lengths from cache npz are all ~1050,
    # just batch discovery order (sorted by ds/name); pad to group max T.
    print(f'items: {len(items)} episodes, batch={a.batch}, seg={a.seg_len}', flush=True)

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
    seg = a.seg_len
    B = a.batch
    for g0 in range(0, len(items), B):
        grp = items[g0:g0 + B]
        eps = []
        for it in grp:
            ep = load_full(it)
            T = len(ep['action'])
            ep['_ds'] = it['ds']
            ep['_name'] = os.path.basename(it['cache'])
            ep['_T'] = T
            eps.append(ep)
        Tmax = max(e['_T'] for e in eps)
        b_actual = len(eps)
        dnav_out = [np.zeros((e['_T'], 24), dtype=np.float32) for e in eps]
        st = None
        with torch.no_grad():
            for start in range(0, Tmax, seg):
                z0 = torch.zeros((B, seg, 96, 6, 8), dtype=torch.float32, device=dev)
                m0 = torch.zeros((B, seg, 32, 6, 8), dtype=torch.float32, device=dev)
                h_t = torch.zeros((B, seg, 384), dtype=torch.float32, device=dev)
                pd = torch.zeros((B, seg, 16), dtype=torch.float32, device=dev)
                pc = torch.zeros((B, seg, 16), dtype=torch.float32, device=dev)
                prev_t = torch.zeros((B, seg, 4), dtype=torch.long, device=dev)
                first_t = torch.zeros((B, seg), dtype=torch.bool, device=dev)
                mf_t = torch.zeros((B, seg), dtype=torch.bool, device=dev)
                ns = []
                for bi, ep in enumerate(eps):
                    T = ep['_T']
                    n = max(0, min(seg, T - start))
                    ns.append(n)
                    if n <= 0:
                        continue
                    e = start + n
                    z0[bi, :n] = torch.from_numpy(ep['z0'][start:e].astype(np.float32))
                    m0[bi, :n] = torch.from_numpy(ep['m0'][start:e].astype(np.float32))
                    h_t[bi, :n] = torch.from_numpy(ep['h_s1'][start:e].astype(np.float32))
                    pd[bi, :n] = torch.from_numpy(ep['prox_depth'][start:e].astype(np.float32))
                    pc[bi, :n] = torch.from_numpy(ep['prox_conf'][start:e].astype(np.float32))
                    prev_t[bi, :n] = torch.from_numpy(ep['prev_action'][start:e]).long()
                    first_t[bi, :n] = torch.from_numpy(ep['respawn'][start:e]).bool()
                    mf_t[bi, 0] = (start == 0)
                if max(ns) <= 0:
                    break
                p_pre, st, *_ = model.encode_s2_from_cache(
                    z0, m0, state=st, prev_actions=prev_t, first=first_t, match_first=mf_t,
                    collect_diag=False, prox=(pd, pc))
                dn = model.w_nav(p_pre.float())  # (B,seg,24)
                lg = model.decode_logits(h_t, p_pre=p_pre, zero_plan=False)  # (B,seg,28)
                dn_np = dn.cpu().numpy()
                lg_np = lg.cpu().numpy()
                for bi, ep in enumerate(eps):
                    n = ns[bi]
                    if n <= 0:
                        continue
                    dnav_out[bi][start:start + n] = dn_np[bi, :n]
                    pm = lg_np[bi, :n, :9].argmax(-1)
                    pt = lg_np[bi, :n, 9:24].argmax(-1)
                    pf = lg_np[bi, :n, 24:26].argmax(-1)
                    pw = lg_np[bi, :n, 26:28].argmax(-1)
                    act = ep['action'][start:start + n]
                    md = ep['mode'][start:start + n]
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
        for bi, ep in enumerate(eps):
            out_dir = os.path.join(a.out_root, ep['_ds'])
            os.makedirs(out_dir, exist_ok=True)
            np.savez_compressed(os.path.join(out_dir, ep['_name']), d_nav=dnav_out[bi])
        if ((g0 // B) + 1) % 20 == 0 or g0 + B >= len(items):
            print(f'{min(g0+B, len(items))}/{len(items)} eps, {cnt["n"]} steps, {time.time()-t0:.0f}s', flush=True)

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

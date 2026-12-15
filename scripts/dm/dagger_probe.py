"""Stage 0.2 mini-DAgger probe: offline learnability/failure check on recorded deploy states.

Loads recorded deploy episodes (source npz + encoded cache), runs the student (204k) S2/heads on
those states, compares with teacher labels and executed actions by mode, and reports stuck-state
teacher/executed behavior. GO/NO-GO for a full DAgger round is decided from this report, not offline
accuracy alone.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join('scripts', 'dm'))
from doomagent.dm.config import DM  # noqa: E402
from doomagent.dm.model import load_model  # noqa: E402

MODES = ('combat', 'chase', 'gear', 'items', 'patrol')


def discover(out_root, cache_root):
    items = []
    for src in sorted(glob.glob(os.path.join(out_root, '*', 'ep_*.npz'))):
        ds = os.path.basename(os.path.dirname(src))
        cache = os.path.join(cache_root, ds, os.path.basename(src))
        if os.path.exists(cache):
            items.append(dict(npz=src, cache=cache, ds=ds))
    return items


def prf(tp, pred, true):
    p = tp / max(pred, 1)
    r = tp / max(true, 1)
    return dict(p=round(p, 4), r=round(r, 4), f1=round(2 * p * r / max(p + r, 1e-9), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='runs/dm/triloop_ppo/step_00204k.pt')
    ap.add_argument('--out-root', default='data/dm_dagger_probe')
    ap.add_argument('--cache-root', default='data/dm_cache_dagger_probe_fp16')
    ap.add_argument('--seg-len', type=int, default=64)
    ap.add_argument('--report', default='reports/dm/dagger_probe_report.json')
    a = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    items = discover(a.out_root, a.cache_root)
    if not items:
        raise SystemExit('no recorded deploy episodes found')
    model = load_model(a.ckpt, DM).to(dev).eval()
    model.route_off = True
    model.aim_on = False
    model.tracker_on = False
    seg = a.seg_len
    agg = {m: dict(n=0, move_ok=0, turn_ok=0, fire_tp=0, fire_pred=0, fire_true=0,
                   w_tp=0, w_pred=0, w_true=0,
                   ag_move=0, ag_turn=0, ag_fire=0, ag_weapon=0) for m in MODES}
    stuck = dict(n=0, move_ok=0, turn_ok=0, teacher_moves={}, teacher_turns={},
                 exec_moves={}, exec_turns={}, fire_true=0, turn_true=0)
    overall = dict(n=0, move_ok=0, turn_ok=0, fire_tp=0, fire_pred=0, fire_true=0,
                   w_tp=0, w_pred=0, w_true=0,
                   ag_move=0, ag_turn=0, ag_fire=0, ag_weapon=0)
    with torch.no_grad():
        for it in items:
            with np.load(it['cache']) as c:
                z0 = torch.from_numpy(c['z0'].astype(np.float32)).to(dev)
                m0 = torch.from_numpy(c['m0'].astype(np.float32)).to(dev)
                h = torch.from_numpy(c['h_s1'].astype(np.float32)).to(dev)
                pd = torch.from_numpy(c['prox_depth'].astype(np.float32)).to(dev)
                pc = torch.from_numpy(c['prox_conf'].astype(np.float32)).to(dev)
            with np.load(it['npz']) as s:
                teacher = np.asarray(s['actions'], np.int64)
                executed = np.asarray(s['executed'], np.int64) if 'executed' in s.files else teacher
                first = np.asarray(s['first'], bool)
                modes = np.asarray(s['modes'], np.int64) if 'modes' in s.files else np.full(len(teacher), 4)
                pose = np.asarray(s['pose'], np.float64)
                enemy = np.asarray(s['bot_visible'], bool) if 'bot_visible' in s.files else np.zeros(len(teacher), bool)
            T = len(teacher)
            prev = np.zeros_like(executed)
            if T > 1:
                prev[1:] = executed[:-1]
            # per-step stuck flag (same rule as evaluate.stuck_steps)
            stuck_flag = np.zeros(T, bool)
            for t in range(17, T):
                if any(enemy[i] or first[i] for i in range(t - 16, t + 1)):
                    continue
                if np.hypot(*(pose[t, :2] - pose[t - 17, :2])) < 32.0:
                    stuck_flag[t] = True
            preds = np.zeros((T, 4), np.int64)
            st = None
            for start in range(0, T, seg):
                e = min(start + seg, T)
                n = e - start
                B = 1
                z = torch.zeros((B, seg, 96, 6, 8), device=dev)
                m = torch.zeros((B, seg, 32, 6, 8), device=dev)
                hh = torch.zeros((B, seg, 384), device=dev)
                pdd = torch.zeros((B, seg, 16), device=dev)
                pcc = torch.zeros((B, seg, 16), device=dev)
                prv = torch.zeros((B, seg, 4), dtype=torch.long, device=dev)
                fst = torch.zeros((B, seg), dtype=torch.bool, device=dev)
                mf = torch.zeros((B, seg), dtype=torch.bool, device=dev)
                z[0, :n] = z0[start:e]; m[0, :n] = m0[start:e]; hh[0, :n] = h[start:e]
                pdd[0, :n] = pd[start:e]; pcc[0, :n] = pc[start:e]
                prv[0, :n] = torch.from_numpy(prev[start:e]).long().to(dev)
                fst[0, :n] = torch.from_numpy(first[start:e]).bool().to(dev)
                mf[0, 0] = (start == 0)
                p_pre, st, *_ = model.encode_s2_from_cache(
                    z, m, state=st, prev_actions=prv, first=fst, match_first=mf,
                    collect_diag=False, prox=(pdd, pcc))
                st = st.detach()
                lg = model.decode_logits(hh, p_pre=p_pre, zero_plan=False)
                lg_np = lg[0, :n].cpu().numpy()
                preds[start:e, 0] = lg_np[:, :9].argmax(-1)
                preds[start:e, 1] = lg_np[:, 9:24].argmax(-1)
                preds[start:e, 2] = lg_np[:, 24:26].argmax(-1)
                preds[start:e, 3] = lg_np[:, 26:28].argmax(-1)
            pm, pt, pf, pw = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
            tm, tt, tf, tw = teacher[:, 0], teacher[:, 1], teacher[:, 2], teacher[:, 3]
            for name, sel in [(None, np.ones(T, bool))] + [(MODES[i], modes == i) for i in range(len(MODES))]:
                if not sel.any():
                    continue
                d = overall if name is None else agg[name]
                n = int(sel.sum())
                d['n'] += n
                d['move_ok'] += int((pm[sel] == tm[sel]).sum())
                d['turn_ok'] += int((pt[sel] == tt[sel]).sum())
                ft, fp = tf[sel] == 1, pf[sel] == 1
                d['fire_tp'] += int((ft & fp).sum()); d['fire_pred'] += int(fp.sum()); d['fire_true'] += int(ft.sum())
                wt, wp = tw[sel] == 1, pw[sel] == 1
                d['w_tp'] += int((wt & wp).sum()); d['w_pred'] += int(wp.sum()); d['w_true'] += int(wt.sum())
                d['ag_move'] += int((executed[sel, 0] == tm[sel]).sum())
                d['ag_turn'] += int((executed[sel, 1] == tt[sel]).sum())
                d['ag_fire'] += int((executed[sel, 2] == tf[sel]).sum())
                d['ag_weapon'] += int((executed[sel, 3] == tw[sel]).sum())
            if stuck_flag.any():
                sel = stuck_flag
                stuck['n'] += int(sel.sum())
                stuck['move_ok'] += int((pm[sel] == tm[sel]).sum())
                stuck['turn_ok'] += int((pt[sel] == tt[sel]).sum())
                stuck['turn_true'] += int((tt[sel] != 0).sum())
                stuck['fire_true'] += int((tf[sel] == 1).sum())
                for k, arr in (('teacher_moves', tm[sel]), ('teacher_turns', tt[sel]),
                               ('exec_moves', executed[sel, 0]), ('exec_turns', executed[sel, 1])):
                    vals, cnts = np.unique(arr, return_counts=True)
                    dd = stuck[k]
                    for v, c in zip(vals.tolist(), cnts.tolist()):
                        dd[int(v)] = dd.get(int(v), 0) + int(c)

    def fmt(d):
        n = max(d['n'], 1)
        return dict(n=d['n'], move_acc=round(d['move_ok'] / n, 4), turn_acc=round(d['turn_ok'] / n, 4),
                    fire=prf(d['fire_tp'], d['fire_pred'], d['fire_true']),
                    weapon=prf(d['w_tp'], d['w_pred'], d['w_true']),
                    teacher_agreement=dict(
                        move=round(d['ag_move'] / n, 4), turn=round(d['ag_turn'] / n, 4),
                        fire=round(d['ag_fire'] / n, 4), weapon=round(d['ag_weapon'] / n, 4)))

    out = dict(n_eps=len(items), overall=fmt(overall), by_mode={m: fmt(agg[m]) for m in MODES if agg[m]['n']},
               stuck=stuck)
    os.makedirs(os.path.dirname(a.report), exist_ok=True)
    json.dump(out, open(a.report, 'w'), indent=1)
    print(json.dumps(out, indent=1), flush=True)


if __name__ == '__main__':
    main()

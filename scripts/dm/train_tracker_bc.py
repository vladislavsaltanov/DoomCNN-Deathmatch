"""Stage-1 tracker training: supervised heads + BC escape residual, parent frozen.

Loads the 401k parent, enables the tracker (zero-init residual => identical policy at start),
freezes every non-trk_* parameter, and trains on DAgger cache chunks (seg 32, sequential state):
  CE(move)+CE(turn) vs teacher actions (blocked windows weighted x3)
  + BCE(trk_stuck, pos_stuck) + BCE(trk_bot, bot_visible) + MSE(trk_disp, log1p disp17, within-life masked)
Gate metrics are computed on held-out episodes (ep_idx % 3 == 2) for --folds 01 runs.
"""
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import glob
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import r2_score, roc_auc_score

from doomagent.dm.corticalloop import HEAD_SIZES
from doomagent.dm.corticalloop_s3 import _pad_chunk, load_cached_episode
from doomagent.dm.model import load_model, save_model

SEG = 32


def episode_targets(it, ep):
    """Per-episode bot_visible + within-life log1p disp17 targets/ok from the recording npz."""
    with np.load(it['npz']) as z:
        pose = np.asarray(z['pose'], dtype=np.float64)
        bot = np.asarray(z['bot_visible'], dtype=bool)
    T = len(pose)
    reset = np.asarray(ep['respawn'], dtype=bool) | np.asarray(ep['match_first'], dtype=bool)
    age = np.zeros(T, dtype=np.int64)
    last = 0
    for t in range(T):
        if reset[t]:
            last = t
        age[t] = t - last
    disp = np.zeros(T, dtype=np.float64)
    if T > 17:
        disp[17:] = np.hypot(pose[17:, 0] - pose[:-17, 0], pose[17:, 1] - pose[:-17, 1])
    ok = age >= 17
    return bot, np.log1p(disp).astype(np.float32), ok


def slice_pad(arr, s, fill):
    out = np.full(SEG, fill, dtype=arr.dtype)
    seg = arr[s:s + SEG]
    out[:len(seg)] = seg
    return out


def chunk_tensors(ch, dev):
    t = lambda k: torch.from_numpy(np.asarray(ch[k]))[None].to(dev)
    return (t('z0'), t('m0'), t('h_s1'), t('prev_action'), t('respawn'), t('match_first'),
            torch.from_numpy(np.asarray(ch['action'])).to(dev),
            torch.from_numpy(np.asarray(ch['valid'])).to(dev),
            torch.from_numpy(np.asarray(ch['pos_stuck'])).to(dev),
            torch.from_numpy(np.asarray(ch['sample_weight'], dtype=np.float32)).to(dev))


@torch.no_grad()
def forward_chunk(model, ch, st, bot_t, dev, with_delta=True):
    z0, m0, h_s1, pa, rsp, mf, act, valid, pos_stuck, _w = chunk_tensors(ch, dev)
    p_pre, st, _diag, dm, dt, aux = model.encode_s2_from_cache(
        z0, m0, state=st, prev_actions=pa, first=rsp, match_first=mf,
        num_loops=4, collect_diag=False)
    if not with_delta:
        dm = dt = None
    logits = model.decode_logits(h_s1, p_pre=p_pre, move_actions=act[None, :, 0].long(),
                                  trk_dmove=dm, trk_dturn=dt)
    return logits[0], aux, dm, dt, st


def evaluate_gates(model, items_idx, items, eps_cache, targets_cache, dev):
    model.eval()
    stuck_l, bot_l, disp_p = [], [], []
    y_stuck, y_bot, y_disp, disp_ok = [], [], [], []
    agree_b_trk = agree_b_par = agree_nb_trk = agree_nb_par = 0
    cnt_b = cnt_nb = 0
    res_bot, res_blocked = [], []
    for ei in items_idx:
        ep = eps_cache[ei]
        bot, disp_tgt, disp_ok_ep = targets_cache[ei]
        st = model.init_state(1, device=dev)
        for s in range(0, len(ep['z0']), SEG):
            ch = _pad_chunk(ep, s, SEG, is_chunk0=(s == 0))
            valid = np.asarray(ch['valid'], dtype=bool)
            if not valid.any():
                continue
            bot_c = slice_pad(bot, s, False)
            lg_trk, aux, dm, dt, st = forward_chunk(model, ch, st, bot_c, dev, with_delta=True)
            st = st.detach()
            stuck_l.append(aux['trk_stuck'][0][valid].cpu().numpy())
            bot_l.append(aux['trk_bot'][0][valid].cpu().numpy())
            disp_p.append(aux['trk_disp'][0][valid].cpu().numpy())
            y_stuck.append(np.asarray(ch['pos_stuck'])[valid].astype(int))
            y_bot.append(bot_c[valid].astype(int))
            y_disp.append(slice_pad(disp_tgt, s, 0.0)[valid])
            disp_ok.append(slice_pad(disp_ok_ep, s, False)[valid])
            act_np = np.asarray(ch['action'])
            pred_trk_m = lg_trk[:, :HEAD_SIZES[0]].argmax(-1).cpu().numpy()
            pred_trk_t = lg_trk[:, HEAD_SIZES[0]:HEAD_SIZES[0] + HEAD_SIZES[1]].argmax(-1).cpu().numpy()
            agree_trk = (pred_trk_m == act_np[:, 0]) & (pred_trk_t == act_np[:, 1])
            res_mag = (dm[0].abs().sum(-1) + dt[0].abs().sum(-1)).cpu().numpy()
            blk = np.asarray(ch['pos_stuck'], dtype=bool) & valid
            nb = (~np.asarray(ch['pos_stuck'], dtype=bool)) & valid
            cnt_b += int(blk.sum()); cnt_nb += int(nb.sum())
            agree_b_trk += int((agree_trk & blk).sum())
            agree_nb_trk += int((agree_trk & nb).sum())
            res_bot.append(res_mag[valid & bot_c])
            res_blocked.append(res_mag[blk])
    stuck_l = np.concatenate(stuck_l); y_stuck = np.concatenate(y_stuck)
    bot_l = np.concatenate(bot_l); y_bot = np.concatenate(y_bot)
    disp_p = np.concatenate(disp_p); y_disp = np.concatenate(y_disp); disp_ok = np.concatenate(disp_ok)
    out = dict(
        stuck_auc=float(roc_auc_score(y_stuck, stuck_l)) if len(np.unique(y_stuck)) > 1 else None,
        bot_auc=float(roc_auc_score(y_bot, bot_l)) if len(np.unique(y_bot)) > 1 else None,
        disp_r2=float(r2_score(y_disp[disp_ok], disp_p[disp_ok])) if disp_ok.sum() > 100 else None,
        agree_blocked_tracker=agree_b_trk / max(cnt_b, 1),
        agree_nonblocked_tracker=agree_nb_trk / max(cnt_nb, 1),
        n_blocked=cnt_b, n_nonblocked=cnt_nb,
        res_mag_bot_visible=float(np.concatenate(res_bot).mean()) if res_bot and sum(len(x) for x in res_bot) else None,
        res_mag_blocked=float(np.concatenate(res_blocked).mean()) if res_blocked and sum(len(x) for x in res_blocked) else None,
    )
    return out


def parent_agreements(model, items_idx, eps_cache, dev):
    """Teacher move+turn agreement of the parent decode (deltas zeroed) on the same windows."""
    model.eval()
    agree_b = agree_nb = cnt_b = cnt_nb = 0
    with torch.no_grad():
        for ei in items_idx:
            ep = eps_cache[ei]
            st = model.init_state(1, device=dev)
            for s in range(0, len(ep['z0']), SEG):
                ch = _pad_chunk(ep, s, SEG, is_chunk0=(s == 0))
                valid = np.asarray(ch['valid'], dtype=bool)
                if not valid.any():
                    continue
                lg, _aux, _dm, _dt, st = forward_chunk(model, ch, st, None, dev, with_delta=False)
                st = st.detach()
                act_np = np.asarray(ch['action'])
                agree = (lg[:, :HEAD_SIZES[0]].argmax(-1).cpu().numpy() == act_np[:, 0]) & \
                        (lg[:, HEAD_SIZES[0]:HEAD_SIZES[0] + HEAD_SIZES[1]].argmax(-1).cpu().numpy() == act_np[:, 1])
                blk = np.asarray(ch['pos_stuck'], dtype=bool) & valid
                nb = (~np.asarray(ch['pos_stuck'], dtype=bool)) & valid
                cnt_b += int(blk.sum()); cnt_nb += int(nb.sum())
                agree_b += int((agree & blk).sum()); agree_nb += int((agree & nb).sum())
    return dict(agree_blocked_parent=agree_b / max(cnt_b, 1), agree_nonblocked_parent=agree_nb / max(cnt_nb, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='runs/dm/stage4_v1_ppo2/best.pt')
    ap.add_argument('--data-dir', default='data/dm/dagger_v1')
    ap.add_argument('--cache-dir', default='data/dm_cache_cl_fp16/dagger_v1')
    ap.add_argument('--folds', choices=['01', 'all'], default='01')
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--out', default='runs/dm/stage4_v1_ppo2_tracker/bc_tracker.pt')
    ap.add_argument('--report', default='reports/dm/corticalloop_tracker_bc_report.json')
    a = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.benchmark = False
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    items = []
    for p in sorted(glob.glob(os.path.join(a.data_dir, 'ep_*.npz'))):
        items.append({'npz': p, 'cache': os.path.join(a.cache_dir, os.path.basename(p)),
                      'dir': 'dagger_v1', 'weight': 1.0})
    eps_cache = [load_cached_episode(it) for it in items]
    targets_cache = [episode_targets(it, ep) for it, ep in zip(items, eps_cache)]
    held = [i for i in range(len(items)) if i % 3 == 2]
    train_idx = list(range(len(items))) if a.folds == 'all' else [i for i in range(len(items)) if i % 3 != 2]
    gate_idx = held if a.folds == '01' else list(range(len(items)))

    model = load_model(a.ckpt, map_location='cpu').to(dev)
    model.tracker_on = True
    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith('trk_'))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)

    hist = []
    t0 = time.time()
    for epoch in range(a.epochs):
        model.train()
        order = np.random.default_rng(epoch).permutation(train_idx)
        tot = {'ce': 0.0, 'bce_stuck': 0.0, 'bce_bot': 0.0, 'mse_disp': 0.0, 'n': 0}
        for ei in order:
            ep = eps_cache[int(ei)]
            bot, disp_tgt, disp_ok_ep = targets_cache[int(ei)]
            st = model.init_state(1, device=dev)
            for s in range(0, len(ep['z0']), SEG):
                ch = _pad_chunk(ep, s, SEG, is_chunk0=(s == 0))
                valid_t = torch.from_numpy(np.asarray(ch['valid'])).to(dev)
                if not valid_t.any():
                    continue
                z0, m0, h_s1, pa, rsp, mf, act, _v, pos_t, sw_t = chunk_tensors(ch, dev)
                p_pre, st, _diag, dm, dt, aux = model.encode_s2_from_cache(
                    z0, m0, state=st, prev_actions=pa, first=rsp, match_first=mf,
                    num_loops=4, collect_diag=False)
                st = st.detach()
                logits = model.decode_logits(h_s1, p_pre=p_pre, move_actions=act[None, :, 0].long(),
                                              trk_dmove=dm, trk_dturn=dt)[0]
                bot_c = torch.from_numpy(slice_pad(bot, s, False)).to(dev)
                disp_c = torch.from_numpy(slice_pad(disp_tgt, s, 0.0)).to(dev)
                disp_ok_c = torch.from_numpy(slice_pad(disp_ok_ep, s, False)).to(dev)
                w = sw_t * (1.0 + 2.0 * pos_t.float()) * valid_t.float()
                wsum = w.sum().clamp_min(1.0)
                ce_m = F.cross_entropy(logits[:, :HEAD_SIZES[0]][valid_t], act[valid_t, 0].long(), reduction='none')
                ce_t = F.cross_entropy(logits[:, HEAD_SIZES[0]:HEAD_SIZES[0] + HEAD_SIZES[1]][valid_t],
                                       act[valid_t, 1].long(), reduction='none')
                ce = ((ce_m + ce_t) * w[valid_t]).sum() / wsum
                bce_s = F.binary_cross_entropy_with_logits(aux['trk_stuck'][0][valid_t], pos_t[valid_t].float())
                bce_b = F.binary_cross_entropy_with_logits(aux['trk_bot'][0][valid_t], bot_c[valid_t].float())
                m_d = valid_t & disp_ok_c
                mse_d = F.mse_loss(aux['trk_disp'][0][m_d], disp_c[m_d]) if m_d.any() else logits.new_zeros(())
                loss = ce + bce_s + bce_b + mse_d
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                tot['ce'] += float(ce.detach()); tot['bce_stuck'] += float(bce_s.detach())
                tot['bce_bot'] += float(bce_b.detach()); tot['mse_disp'] += float(mse_d.detach()); tot['n'] += 1
        row = {k: (v / max(tot['n'], 1)) for k, v in tot.items()}
        row['epoch'] = epoch + 1
        hist.append(row)
        print(json.dumps(row), flush=True)

    gates = evaluate_gates(model, gate_idx, items, eps_cache, targets_cache, dev)
    gates.update(parent_agreements(model, gate_idx, eps_cache, dev))
    gates['agree_blocked_delta'] = gates['agree_blocked_tracker'] - gates['agree_blocked_parent']
    gates['agree_nonblocked_delta'] = gates['agree_nonblocked_tracker'] - gates['agree_nonblocked_parent']

    # equivalence: trained model with tracker off vs fresh parent load, same first chunk
    parent = load_model(a.ckpt, map_location='cpu').to(dev).eval()
    model.tracker_on = False
    ep0 = eps_cache[0]
    ch0 = _pad_chunk(ep0, 0, SEG, is_chunk0=True)
    with torch.no_grad():
        lg_trained, _a, _dm, _dt, _st = forward_chunk(model, ch0, model.init_state(1, device=dev), None, dev, with_delta=False)
        lg_parent, _a2, _dm2, _dt2, _st2 = forward_chunk(parent, ch0, parent.init_state(1, device=dev), None, dev, with_delta=False)
    equiv_diff = float((lg_trained - lg_parent).abs().max())
    model.tracker_on = True

    report = dict(folds=a.folds, epochs=a.epochs, lr=a.lr, ckpt=a.ckpt,
                  history=hist, gates=gates, equiv_max_diff=equiv_diff,
                  elapsed_s=round(time.time() - t0, 1),
                  gate_pass=bool(gates['stuck_auc'] is not None and gates['stuck_auc'] >= 0.85
                                 and gates['agree_blocked_delta'] >= 0.03
                                 and gates['agree_nonblocked_delta'] >= -0.01
                                 and equiv_diff == 0.0))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    save_model(model, a.out)
    os.makedirs(os.path.dirname(os.path.abspath(a.report)), exist_ok=True)
    json.dump(report, open(a.report, 'w'), indent=2)
    print(json.dumps({'gates': gates, 'equiv_max_diff': equiv_diff, 'gate_pass': report['gate_pass']}, indent=1), flush=True)
    print('saved', a.out, a.report, flush=True)


if __name__ == '__main__':
    main()

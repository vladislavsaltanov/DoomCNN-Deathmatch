"""H2 vision tract: standalone System-1 (backbone+L1+nav+aim+SWA+heads) trained on
RAW FRAMES with teacher action CE + small depth aux (plan §3 H2, round 0).
Replaces the defective cached-feature regime: gradients flow through the tract itself.
System-2 modules exist in the host CorticalLoop but are frozen and unused here."""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from doomagent.dm.auxtargets import AUX_SIZES
from doomagent.dm.config import DM
from doomagent.dm.corticalloop import CorticalLoop
from doomagent.dm.data import MatchSegments

S1_PREFIXES = ('backbone.', 'l1.', 'u_nav_conv.', 'u_nav_norm.', 'aim_strip.', 'vis_proj.',
               'prev_act_proj.', 'vec_proj.', 'swa.', 'head_move.', 'move_embed.',
               'head_turn.', 'head_fire.', 'head_weapon.', 'aux.')
DEPTH_OFF = sum(v for k, v in AUX_SIZES.items() if k != 'depth')
AUX_W = 0.1


def build_tract():
    m = CorticalLoop(DM, aux=True)
    for n, p in m.named_parameters():
        p.requires_grad = n.startswith(S1_PREFIXES)
    return m


def tract_loss(model, batch, aux_w=AUX_W):
    frames, B, T = batch['frames'], *batch['frames'].shape[:2]
    dev = frames.device
    st = model.init_state(B, device=dev)
    life_reset, _ = model._resolve_resets(B, T, dev, st.ep_counter, batch['first'], None, None)
    h_s1 = model._encode_s1(frames, batch['vec'], st, life_reset, batch['prev_action'], False)[2]
    act = batch['action']
    lg_move = model.head_move(h_s1)
    lg_turn = model.head_turn(torch.cat([h_s1, model.move_embed(act[..., 0])], dim=-1))
    lg_fire = model.head_fire(h_s1)
    lg_weapon = model.head_weapon(h_s1)
    mask = batch['loss'].float().reshape(-1)
    wsum = mask.sum().clamp_min(1.0)

    def ce(lg, tgt):
        return (F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1),
                                 reduction='none') * mask).sum() / wsum

    losses = dict(move=ce(lg_move, act[..., 0]), turn=ce(lg_turn, act[..., 1]),
                  fire=ce(lg_fire, act[..., 2]), weapon=ce(lg_weapon, act[..., 3]))
    aux = model.aux(h_s1)[..., DEPTH_OFF:DEPTH_OFF + AUX_SIZES['depth']]
    aux = aux.view(B, T, 8, 16)
    dok = batch['aux_depth_ok'].view(B, 1).float()
    amask = mask.view(B, T) * dok
    aux_loss = (((aux - batch['aux_depth'].view(B, T, 8, 16)) ** 2).mean(dim=(-1, -2)) * amask).sum() / amask.sum().clamp_min(1.0)
    losses['aux_depth'] = aux_loss
    total = losses['move'] + losses['turn'] + losses['fire'] + losses['weapon'] + aux_w * aux_loss
    return total, {k: float(v.detach()) for k, v in losses.items()} | {'total': float(total.detach())}


def collect_files():
    r0 = sorted(glob.glob('data/dm/r0/ep_*.npz'))
    r1 = sorted(glob.glob('data/dm/r1/ep_*.npz'))
    r0nd = sorted(glob.glob('data/dm/h2_round0/ep_*.npz'))
    held = r0nd[-6:] + r0[-10:]
    train = r0nd[:-6] + r0[:-10] + r1
    return train, held


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--bs', type=int, default=4)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--max-steps', type=int, default=0)
    ap.add_argument('--init-from', default='', help='S1-subset ckpt (runs/dm/h2_vision/last.pt) to continue from')
    ap.add_argument('--out', default='runs/dm/h2_vision')
    ap.add_argument('--report', default='reports/dm/TRILOOP_H2_report.json')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train_files, held_files = collect_files()
    print(f'train eps {len(train_files)} held eps {len(held_files)}', flush=True)
    ds = MatchSegments(train_files, seg_len=DM.seg_len, burn_in=DM.burn_in, stack=DM.stack)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=2)
    model = build_tract().to(device)
    if args.init_from:
        ck = torch.load(args.init_from, map_location='cpu')
        missing, unexpected = model.load_state_dict(ck['state'], strict=False)
        print(f'init-from {args.init_from}: {len(missing)} missing, {len(unexpected)} unexpected', flush=True)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    print(f'trainable params {sum(p.numel() for p in params)/1e6:.2f}M / {sum(p.numel() for p in model.parameters())/1e6:.2f}M', flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr,
                                                total_steps=args.epochs * len(dl))
    t0 = time.time()
    for ep in range(args.epochs):
        run, nb = {}, 0
        for bi, batch in enumerate(dl):
            if args.max_steps and bi >= args.max_steps:
                break
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            loss, met = tract_loss(model, batch)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step(); sched.step()
            for k, v in met.items():
                run[k] = run.get(k, 0.0) + v
            nb += 1
            if bi % 200 == 0:
                print(f"ep{ep} step{bi} " + ' '.join(f'{k}={met[k]:.3f}' for k in met) +
                      f" t={time.time()-t0:.0f}s", flush=True)
        print(f"epoch {ep} " + ' '.join(f'{k}={v/max(nb,1):.3f}' for k, v in run.items()) +
              f" ({time.time()-t0:.0f}s)", flush=True)
        s1 = {k: v.cpu() for k, v in model.state_dict().items() if k.startswith(S1_PREFIXES)}
        torch.save(dict(state=s1, config=vars(args), epoch=ep), os.path.join(args.out, 'last.pt'))
    # held-out BC agreement (per head) on held episodes
    model.eval()
    held_ds = MatchSegments(held_files, seg_len=DM.seg_len, burn_in=DM.burn_in, stack=DM.stack)
    held_dl = DataLoader(held_ds, batch_size=args.bs, shuffle=False, num_workers=0)
    agree = {h: [0, 0] for h in ('move', 'turn', 'fire', 'weapon')}
    with torch.no_grad():
        for batch in held_dl:
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            frames, B, T = batch['frames'], *batch['frames'].shape[:2]
            st = model.init_state(B, device=device)
            life_reset, _ = model._resolve_resets(B, T, device, st.ep_counter, batch['first'], None, None)
            h = model._encode_s1(frames, batch['vec'], st, life_reset, batch['prev_action'], False)[2]
            act = batch['action']
            preds = dict(move=model.head_move(h).argmax(-1),
                         turn=model.head_turn(torch.cat(
                             [h, model.move_embed(act[..., 0])], dim=-1)).argmax(-1),
                         fire=model.head_fire(h).argmax(-1), weapon=model.head_weapon(h).argmax(-1))
            ok = batch['loss']
            for i, hname in enumerate(agree):
                agree[hname][0] += int((preds[hname] == act[..., i])[ok].sum())
                agree[hname][1] += int(ok.sum())
    agreement = {k: v[0] / max(v[1], 1) for k, v in agree.items()}
    report = dict(config=vars(args), device=device, n_train_eps=len(train_files),
                  held_files=[os.path.basename(f) for f in held_files],
                  held_agreement=agreement,
                  note='live gate at Stage A smoke per R2 ruling; probe parity computed in eval script if run')
    with open(args.report, 'w') as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report, indent=1), flush=True)


if __name__ == '__main__':
    main()

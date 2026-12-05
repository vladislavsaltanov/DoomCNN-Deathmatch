import argparse
import json
import os
import time
from dataclasses import replace

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from doomagent.dm.agent import DMChooser, pick_device
from doomagent.dm.augment import frame_augment, window_jitter, window_shift
from doomagent.dm.actions import HEAD_SIZES, HEADS
from doomagent.dm.config import DM, VAL_SEEDS, val_plan
from doomagent.dm.data import (MatchSegments, MatchSteps, dir_weights as dir_weights_of, expand_frames, mirror_batch,
                               split_holdout)
from doomagent.dm.evaluate import evaluate_plan, summarize
from doomagent.dm.model import (DMNet, POOLS, aux_loss, ego_loss, bc_loss, fut_input, init_from, load_conv, load_model, save_model,
                                spatial_loss, split_logits)
from doomagent.dm.rnn import KINDS
from doomagent.evaluate import val_score
from doomagent.variants import BASE

EVERY = 25  # live charts: one point per this many batches


def write_json_atomic(path, obj):
    # rewritten in one move so a reader never sees half a file
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(obj, fh)
    try:
        os.replace(tmp, path)
    except OSError:  # Windows: the dashboard is reading the file; the next update retries
        pass


def _confusions():
    return {h: np.zeros((k, k), np.int64) for h, k in zip(HEADS, HEAD_SIZES)}


def _add_conf(conf, act, pred):
    # act, pred: (N, 4) teacher and network values
    for k, h in enumerate(HEADS):
        np.add.at(conf[h], (act[:, k], pred[:, k]), 1)


def _acc_per_value(conf):
    out = {}
    for h, m in conf.items():
        rows = m.sum(1)
        out[h] = [float(m[i, i] / rows[i]) if rows[i] else None for i in range(len(m))]
    return out


class Live:
    # the dashboard's training charts: loss and accuracy points, confusion of the recent batches per head
    def __init__(self, out, n_batches, epochs=None, keep=4000):
        self.out, self.n_batches, self.epochs, self.keep = str(out), n_batches, epochs, keep
        self.start = time.time()
        self.points, self.total, self.holdout_confusion = [], 0, None
        self._clear()

    def _clear(self):
        self.sum_ce = self.sum_acc = 0.0
        self.sum_head = {h: 0.0 for h in HEADS}
        self.n = 0
        self.conf = _confusions()

    def add(self, epoch, batch, parts, pred, act):
        self.total += 1
        self.sum_ce, self.sum_acc, self.n = self.sum_ce + parts['ce'], self.sum_acc + parts['acc'], self.n + 1
        for h in HEADS:
            self.sum_head[h] += parts[f'acc_{h}']
        _add_conf(self.conf, act, pred)
        if batch % EVERY and batch != self.n_batches:
            return
        self.points = (self.points + [dict(batch=self.total, epoch=epoch, ce=self.sum_ce / self.n,
                                           acc=self.sum_acc / self.n,
                                           **{f'acc_{h}': self.sum_head[h] / self.n for h in HEADS})])[-self.keep:]
        write_json_atomic(self.out + '.progress.json',
                          dict(epoch=epoch, batch=batch, n_batches=self.n_batches, epochs=self.epochs,
                               start=self.start, t=time.time(),
                               points=self.points))
        write_json_atomic(self.out + '.live.json', dict(
            confusion={h: m.tolist() for h, m in self.conf.items()}, acc_per_value=_acc_per_value(self.conf),
            holdout_confusion=self.holdout_confusion, t=time.time()))
        self._clear()


def _aux_targets(batch, dev):
    return {k: v.to(dev) for k, v in batch.items() if k.startswith(('aux_', 'sp_', 'ego_'))}


def _fut(model, batch, memory, dev):
    # the forward model's input: the moves and turns played next, (B, T, FUT_IN) like the frames
    if not model.spatial_on:
        return None
    x = fut_input(batch['sp_fut_move'].to(dev), batch['sp_fut_turn'].to(dev))
    return x if memory else x[:, None]


def _extra_losses(model, out, batch, mask, dev, aux_w, spatial_w, no_map_pose=False, ego_w=0.0):
    # weighted auxiliary and spatial losses and their parts
    loss, parts = 0.0, {}
    if out is None:
        return loss, parts
    b = _aux_targets(batch, dev)
    if model.aux_on:
        la, ap = aux_loss(out, b, mask, no_map_pose)
        loss, parts = loss + aux_w * la, dict(parts, **ap)
    if model.spatial_on:
        ls, sp = spatial_loss(out, b, mask)
        loss, parts = loss + spatial_w * ls, dict(parts, **sp)
    if model.ego_on and ego_w > 0:
        le, ep = ego_loss(out, b, mask)
        loss, parts = loss + ego_w * le, dict(parts, **ep)
    return loss, parts


def _device(batch, dev):
    # the batch's tensors on the device; pinned ones are copied without waiting
    return {k: v.to(dev, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def _augment(batch):
    # frame_augment on the frames as they come: a compact M1 window's distinct frames, so its stacks change together
    key = 'uframes' if 'uframes' in batch else 'frames'
    x = batch[key].float() / 255.0
    return dict(batch, **{key: frame_augment(x.reshape(x.shape[0], -1, *x.shape[-2:])).reshape(x.shape)})


def _window_aug(batch, shift, jitter):
    # one random shift (and brightness / contrast) per window, the same for all its frames, on the frames as they come
    key = 'uframes' if 'uframes' in batch else 'frames'
    x = batch[key]
    if shift:
        x = window_shift(x, shift)
    if jitter:
        x = window_jitter(x, jitter)
    return dict(batch, **{key: x})


def _to_model(batch, memory, dev):
    # (frames (B, T, S, H, W), vec (B, T, V), action (B, T, 4), mask (B, T)) on the device
    f, v, a = expand_frames(batch).to(dev), batch['vec'].to(dev), batch['action'].to(dev)
    if memory:
        return f, v, a, (batch['loss'] & batch['valid']).to(dev)
    return f[:, None], v[:, None], a[:, None], torch.ones(a.shape[0], 1, dtype=torch.bool, device=dev)


@torch.no_grad()
def holdout_metrics(model, ds, memory, dev, batch_size):
    model.eval()
    is_fl = getattr(model, 'arch', 'dmnet') == 'fastloop'
    conf, ce_sum, n, all_ok, aux_sum = _confusions(), 0.0, 0, 0, {}
    for batch in DataLoader(ds, batch_size=batch_size, num_workers=0):
        f, v, a, m = _to_model(_device(batch, dev), memory, dev)
        pa = None
        if is_fl:
            pa = torch.zeros_like(a)
            pa[:, 1:] = a[:, :-1]
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=is_fl and dev == 'cuda'):
            logits, _, aux = (model.forward_aux(f, v, fut=_fut(model, batch, memory, dev), prev_actions=pa)
                              if is_fl else model.forward_aux(f, v, fut=_fut(model, batch, memory, dev)))
            logits = logits.float()
        _, ap = _extra_losses(model, aux, batch, m, dev, 1.0, 1.0, ego_w=1.0)
        for k, x in ap.items():
            aux_sum.setdefault(k, []).append(x)
        loss, _ = bc_loss(logits, a, m)
        k = int(m.sum())
        ce_sum, n = ce_sum + loss.item() * k, n + k
        sel = m.reshape(-1)
        act = a.reshape(-1, a.shape[-1])[sel].cpu().numpy()
        pred = np.stack([lg.argmax(-1).reshape(-1)[sel].cpu().numpy() for lg in split_logits(logits)], 1)
        _add_conf(conf, act, pred)
        all_ok += int((act == pred).all(1).sum())
    model.train()
    out = dict(holdout_ce=ce_sum / max(n, 1), holdout_acc=all_ok / max(n, 1),
               holdout_acc_per_value=_acc_per_value(conf))
    out.update({f'holdout_acc_{h}': float(np.trace(m) / max(m.sum(), 1)) for h, m in conf.items()})
    out.update({f'holdout_{k}': float(np.mean(x)) for k, x in aux_sum.items() if k not in ('aux', 'spatial')})
    return out, conf


def train(kind, dirs, out, epochs, lr=3e-4, batch_steps=256, hflip=True, aug=True, eval_every=2,
          val=None, init=None, conv_init=None, seed=0, workers=2, eval_workers=4, max_minutes=None,
          holdout=0.05, clip=1.0, cfg=DM, live_dir=None, aux_w=0.0, spatial_w=0.0, dir_weights=None,
          rnn='gru', hidden=512, rnn_residual=False, memory_dropout=0.0, no_map_pose=False, pool='flatten',
          aug_shift=0, aug_jitter=0.0, ego_w=0.0, arch='dmnet', fastloop_loops=4, plan_drop=0.0, plan_gate=False):
    assert kind in ('m0', 'm1')
    torch.manual_seed(seed)
    dev, memory = pick_device(), kind == 'm1'
    if init and memory:  # a start model brings its own recurrent core (kind, units): it wins over rnn/hidden
        ref = load_model(init, cfg)
        arch = getattr(ref, 'arch', arch)
        if ref.memory:
            rnn, hidden, rnn_residual, pool = ref.rnn_kind, ref.hidden, ref.residual, ref.pool_kind
    torch.backends.cudnn.benchmark = True  # the frame shapes are fixed
    train_files, hold_files = split_holdout(dirs, holdout)
    make = (lambda fs: MatchSegments(fs, cfg.seg_len, cfg.burn_in, cfg.stack, compact=True, ego=ego_w > 0)) if memory else \
        (lambda fs: MatchSteps(fs, cfg.stack))
    bs = max(1, batch_steps // cfg.seg_len) if memory else batch_steps
    # workers live through all epochs: on Windows each new one would re-import and get the labels again
    ds = make(train_files)
    sampler = WeightedRandomSampler(dir_weights_of(ds, dir_weights), len(ds)) if dir_weights else None
    dl = DataLoader(ds, batch_size=bs, shuffle=sampler is None, sampler=sampler, num_workers=workers,
                    pin_memory=dev == 'cuda', persistent_workers=workers > 0,
                    prefetch_factor=4 if workers else None)
    hold = make(hold_files) if hold_files else None
    if ego_w > 0 and not memory:
        raise ValueError('the egocentric targets are for M1 (windows)')
    if memory_dropout and not (rnn_residual and 0 < memory_dropout < 1):
        raise ValueError('memory_dropout is in (0, 1) and needs rnn_residual')
    if arch == 'fastloop':
        from doomagent.dm.fastloop import FastLoopNet
        if not memory:
            raise ValueError('fastloop requires m1 (sequential windows)')
        model = FastLoopNet(cfg, aux=aux_w > 0, spatial=spatial_w > 0, hidden=hidden,
                            num_loops=fastloop_loops, pool=pool, ego=ego_w > 0,
                            plan_gate_on=plan_gate).to(dev)
    else:
        model = DMNet(cfg, memory, aux=aux_w > 0, spatial=spatial_w > 0, rnn=rnn, hidden=hidden,
                      residual=rnn_residual, pool=pool, ego=ego_w > 0).to(dev)
        model.memory_dropout = memory_dropout
    is_fl = arch == 'fastloop'
    if is_fl:
        model.plan_drop = plan_drop
    if init:
        init_from(model, load_model(init, cfg).state_dict())  # a start without spatial heads gets fresh ones
    if conv_init:
        load_conv(model, conv_init)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(dl)))
    val = val_plan() if val is None else val
    config = dict(kind=kind, arch=arch, dirs=list(dirs), epochs=epochs, lr=lr, batch_steps=batch_steps, hflip=hflip,
                  aug=aug, init=init, conv_init=conv_init, seed=seed, clip=clip, aux_w=aux_w, spatial_w=spatial_w,
                  dir_weights=dir_weights, rnn=rnn, hidden=hidden, seg_len=cfg.seg_len, burn_in=cfg.burn_in,
                  rnn_residual=rnn_residual, memory_dropout=memory_dropout, no_map_pose=no_map_pose, pool=pool,
                  aug_shift=aug_shift, aug_jitter=aug_jitter, ego_w=ego_w, fastloop_loops=fastloop_loops,
                  plan_drop=plan_drop, plan_gate=plan_gate,
                  val=[(v.name, len(s)) for v, s in val], train_files=train_files,
                  holdout_files=hold_files)
    live, log, best, t0, stop = Live(out, len(dl), epochs), [], -float('inf'), time.time(), False
    for epoch in range(1, epochs + 1):
        sums, n = dict(ce=0.0, acc=0.0, aux=0.0, spatial=0.0, ego=0.0), 0
        fl_sums = dict(ttt_loss=0.0, w_norm=0.0, plan_std=0.0, grad_W0=0.0, grad_proj_k=0.0, grad_planner=0.0)
        for i, batch in enumerate(dl, 1):
            batch = _device(batch, dev)
            if hflip and torch.rand(()) < 0.5:
                batch = mirror_batch(batch)
            if aug_shift or aug_jitter:
                batch = _window_aug(batch, aug_shift, aug_jitter)
            if aug:
                batch = _augment(batch)
            f, v, a, m = _to_model(batch, memory, dev)
            pa = None
            if is_fl:
                pa = torch.zeros_like(a)
                pa[:, 1:] = a[:, :-1]
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=is_fl and dev == 'cuda'):
                logits, _, aux = (model.forward_aux(f, v, fut=_fut(model, batch, memory, dev), prev_actions=pa)
                                  if is_fl else model.forward_aux(f, v, fut=_fut(model, batch, memory, dev)))
                logits = logits.float()
                loss, parts = bc_loss(logits, a, m)
                le, ep = _extra_losses(model, aux, batch, m, dev, aux_w, spatial_w, no_map_pose, ego_w)
                loss = loss + le
            parts['aux'], parts['spatial'], parts['ego'] = ep.get('aux', 0.0), ep.get('spatial', 0.0), ep.get('ego', 0.0)
            opt.zero_grad()
            loss.backward()
            if is_fl:
                fl_sums['ttt_loss'] += model.last_diag.get('ttt_loss', 0.0)
                fl_sums['w_norm'] += model.last_diag.get('w_norm', 0.0)
                fl_sums['plan_std'] += model.last_diag.get('plan_std', 0.0)
                if model.fast_mem.W0.grad is not None:
                    fl_sums['grad_W0'] += float(model.fast_mem.W0.grad.norm().item())
                if model.fast_mem.proj_k.weight.grad is not None:
                    fl_sums['grad_proj_k'] += float(model.fast_mem.proj_k.weight.grad.norm().item())
                p_grads = [p.grad.detach().float().pow(2).sum() for p in model.planner.parameters() if p.grad is not None]
                if p_grads:
                    fl_sums['grad_planner'] += float(torch.sqrt(sum(p_grads)).item())
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            sched.step()
            sel = m.reshape(-1)
            pred = np.stack([lg.argmax(-1).reshape(-1)[sel].cpu().numpy() for lg in split_logits(logits)], 1)
            live.add(epoch, i, parts, pred, a.reshape(-1, a.shape[-1])[sel].cpu().numpy())
            sums = {k: sums[k] + parts[k] for k in sums}
            n += 1
            if max_minutes and time.time() - t0 > 60 * max_minutes:
                stop = True
                break
        if epoch % eval_every and epoch != epochs and not stop:
            continue
        row = dict(epoch=epoch, batches=live.total, minutes=(time.time() - t0) / 60,
                   lr=opt.param_groups[0]['lr'], train_ce=sums['ce'] / max(n, 1),
                   train_acc=sums['acc'] / max(n, 1), train_aux=sums['aux'] / max(n, 1),
                   train_spatial=sums['spatial'] / max(n, 1), train_ego=sums['ego'] / max(n, 1))
        if is_fl and n > 0:
            row.update({k: val / n for k, val in fl_sums.items()})
        if hold is not None:
            metrics, conf = holdout_metrics(model, hold, memory, dev, bs)
            row.update(metrics)
            live.holdout_confusion = {h: c.tolist() for h, c in conf.items()}
        if val:
            state = {k: t.detach().cpu() for k, t in model.state_dict().items()}
            if live_dir:
                from doomagent.dm.livetap import write_plan
                name = os.path.basename(str(out)).split('.pt')[0]
                write_plan(f'{name} · сеть на val · эпоха {epoch}', '', sum(len(s) for _, s in val), live_dir, 'eval')
            res = evaluate_plan(val, DMChooser(state, memory, cfg), cfg, workers=eval_workers, live=live_dir)
            score, per = val_score(res)
            s = summarize(res)
            row.update(val_score=score, per_variant=per, frags=s['frags'], kd_total=s['kd_total'],
                       stuck_share=s['stuck_share']['mean'])
            if score > best:
                best = score
                save_model(model, out)
        else:
            save_model(model, out)
        log.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != 'holdout_acc_per_value'}), flush=True)
        with open(str(out) + '.log.json', 'w') as fh:
            json.dump(dict(config=config, log=log), fh, indent=1)
        if stop:
            break
    return best


if __name__ == '__main__':  # loader and evaluation processes re-import this file
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['m0', 'm1'])
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--eval-every', type=int, default=2)
    ap.add_argument('--val', choices=['full', 'base', 'base10', 'none'], default='full')
    ap.add_argument('--init')
    ap.add_argument('--conv-init')
    ap.add_argument('--max-minutes', type=float)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--eval-workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-live', action='store_true', help='no val match frames for the dashboard')
    ap.add_argument('--aux', type=float, default=0.0, help='weight of the auxiliary heads loss (0: none)')
    ap.add_argument('--spatial', type=float, default=0.0, help='weight of the spatial heads loss (0: none)')
    ap.add_argument('--weight', action='append', default=[], metavar='DIR=W',
                    help='draw the windows of the matches in DIR W times as often (repeatable)')
    ap.add_argument('--rnn', choices=KINDS, default='gru', help='recurrent core of an M1 network')
    ap.add_argument('--hidden', type=int, default=512, help='units of the recurrent core')
    ap.add_argument('--rnn-residual', action='store_true',
                    help='heads read LN(features) + alpha * LN(core output); hidden 512, M1 only')
    ap.add_argument('--memory-dropout', type=float, default=0.0,
                    help='probability of dropping the core branch for a window (needs --rnn-residual)')
    ap.add_argument('--pool', choices=POOLS, default='flatten',
                    help='how the last conv map becomes a vector (flatten is the original)')
    ap.add_argument('--aug-shift', type=int, default=0,
                    help='shift every window by one random (dx, dy) up to this many pixels (all its frames alike)')
    ap.add_argument('--aug-jitter', type=float, default=0.0,
                    help='scale the brightness and contrast of every window by up to this share (all frames alike)')
    ap.add_argument('--ego', type=float, default=0.0,
                    help='weight of the egocentric memory targets (visited cells, path integration; 0: none; M1)')
    ap.add_argument('--no-map-pose', action='store_true',
                    help='no auxiliary loss on the absolute map cell and heading (on every map)')
    ap.add_argument('--seg-len', type=int, default=DM.seg_len, help='M1 training window; burn-in is a quarter of it')
    ap.add_argument('--batch-steps', type=int, default=256, help='steps per optimizer batch')
    ap.add_argument('--arch', choices=['dmnet', 'fastloop'], default='dmnet')
    ap.add_argument('--fastloop-loops', type=int, default=4)
    ap.add_argument('--plan-drop', type=float, default=0.0,
                    help='training only: chance to zero the FastLoop planner path for a whole window')
    ap.add_argument('--plan-gate', action='store_true',
                    help='FastLoop v4: gated plan residual (gate starts near zero)')
    a = ap.parse_args()
    cfg = replace(DM, seg_len=a.seg_len, burn_in=a.seg_len // 4) if a.seg_len != DM.seg_len else DM
    val = {'full': None, 'base': [(BASE, VAL_SEEDS)], 'base10': [(BASE, VAL_SEEDS[:10])], 'none': []}[a.val]
    print('best val_score:', train(a.kind, a.dirs, a.out, a.epochs, a.lr, batch_steps=a.batch_steps, eval_every=a.eval_every,
                                   val=val, init=a.init, conv_init=a.conv_init, seed=a.seed, cfg=cfg,
                                   rnn=a.rnn, hidden=a.hidden, rnn_residual=a.rnn_residual,
                                   memory_dropout=a.memory_dropout, no_map_pose=a.no_map_pose, pool=a.pool,
                                   aug_shift=a.aug_shift, aug_jitter=a.aug_jitter, ego_w=a.ego,
                                   arch=a.arch, fastloop_loops=a.fastloop_loops,
                                   plan_drop=a.plan_drop, plan_gate=a.plan_gate,
                                   workers=a.workers, eval_workers=a.eval_workers,
                                   max_minutes=a.max_minutes, live_dir=None if a.no_live else 'runs/dm/live',
                                   aux_w=a.aux, spatial_w=a.spatial,
                                   dir_weights={d: float(w) for d, w in (x.rsplit('=', 1) for x in a.weight)} or None))

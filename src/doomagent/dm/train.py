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
from doomagent.dm.corticalloop_ops import aux_chunk_loss, filter_top_episodes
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


def _bc_worker_init(_worker_id: int) -> None:
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    torch.set_num_threads(1)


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
    is_cl = getattr(model, 'arch', 'dmnet') == 'corticalloop'
    conf, ce_sum, n, all_ok, aux_sum = _confusions(), 0.0, 0, 0, {}
    for batch in DataLoader(ds, batch_size=batch_size, num_workers=0):
        b = _device(batch, dev)
        f, v, a, m = _to_model(b, memory, dev)
        pa = None
        if is_fl or is_cl:
            if 'prev_action' in b:
                pa = b['prev_action'].to(dev)
            else:
                pa = torch.zeros_like(a)
                pa[:, 1:] = a[:, :-1]
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=is_fl and dev == 'cuda'):
            if is_cl:
                logits, _, aux = model.forward_aux(
                    f, v, fut=_fut(model, batch, memory, dev), prev_actions=pa,
                    first=b['first'].to(dev), move_actions=a[..., 0],
                )
            elif is_fl:
                logits, _, aux = model.forward_aux(f, v, fut=_fut(model, batch, memory, dev), prev_actions=pa)
            else:
                logits, _, aux = model.forward_aux(f, v, fut=_fut(model, batch, memory, dev))
            logits = logits.float()
        _, ap = _extra_losses(model, aux, batch, m, dev, 1.0, 1.0, ego_w=1.0)
        if is_cl and aux and 'aux_chunk' in aux and 'fut_act' in b:
            _, chk_acc = aux_chunk_loss(aux['aux_chunk'], b['fut_act'].to(dev), b['fut_ok'].to(dev), m)
            ap['aux_chunk_acc'] = chk_acc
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
          aug_shift=0, aug_jitter=0.0, ego_w=0.0, arch='dmnet', fastloop_loops=4, plan_drop=0.0, plan_gate=False,
          decoupled_plan=False, reflex_w=0.0, ttt_w=0.0, d_fast=None, seq_matches=False, fastloop_v6=False,
          freeze_system1=False, plan_gate_lr_mult=1.0, save_each=False, eta_cold_max=None, reset_cold_eta=False,
          no_plan_bias=False, plan_var_w=0.0, plan_var_gamma=0.75, plan_dc_w=0.0, xray_every=0,
          drop_bottom=0.0, event_weights=False, aux_chunk_w=0.0, label_smoothing=0.0, weight_decay=0.0,
          warmup_frac=0.0, action_drop_p=0.0, swa_key_dropout=0.0, grad_checkpoint=False, grad_accum=1,
          val_cfg=None):
    assert kind in ('m0', 'm1')
    torch.manual_seed(seed)
    dev, memory = pick_device(), kind == 'm1'
    ref = None
    if init and memory:  # a start model brings its own recurrent core (kind, units): it wins over rnn/hidden
        ref = load_model(init, cfg)
        arch = getattr(ref, 'arch', arch)
        if ref.memory and arch not in ('corticalloop',):
            rnn, hidden, rnn_residual, pool = ref.rnn_kind, ref.hidden, ref.residual, ref.pool_kind
        if getattr(ref, 'arch', '') == 'fastloop':
            decoupled_plan = decoupled_plan or getattr(ref, 'decoupled_plan', False)
            d_fast = d_fast or getattr(ref, 'd_fast', 64)
            fastloop_v6 = fastloop_v6 or getattr(ref, 'arch_version', 0) == 6
            no_plan_bias = no_plan_bias or getattr(ref, 'no_plan_bias', False)
    d_fast = d_fast or 64
    is_cl = arch == 'corticalloop'
    if decoupled_plan and arch != 'fastloop':
        raise ValueError('--decoupled-plan needs --arch fastloop (or a fastloop --init)')
    if seq_matches and ego_w > 0:
        raise ValueError('--seq-matches does not build ego targets')
    if is_cl:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
    else:
        torch.backends.cudnn.benchmark = True  # the frame shapes are fixed
    train_files, hold_files = split_holdout(dirs, holdout)
    if drop_bottom > 0.0:
        keep_files = []
        by_dir = {}
        for p in train_files:
            by_dir.setdefault(os.path.normpath(os.path.dirname(p)), []).append(p)
        for d_path, flist in by_dir.items():
            if os.path.basename(d_path) in ('r0', 'r1'):
                keep_files.extend(filter_top_episodes(flist, drop_bottom_share=drop_bottom))
            else:
                keep_files.extend(flist)
        train_files = keep_files
    data_cfg = replace(cfg, stack=1) if is_cl else cfg
    k_future = 4 if (is_cl and aux_chunk_w > 0.0) else 0
    make = (lambda fs: MatchSegments(fs, data_cfg.seg_len, data_cfg.burn_in, data_cfg.stack, compact=True,
                                     ego=ego_w > 0, k_future=k_future, event_weights=event_weights)) if memory else \
        (lambda fs: MatchSteps(fs, data_cfg.stack))
    bs = max(1, batch_steps // data_cfg.seg_len) if memory else batch_steps
    # workers live through all epochs: on Windows each new one would re-import and get the labels again
    ds = None if seq_matches else make(train_files)
    seq = None
    if seq_matches:
        if not memory:
            raise ValueError('--seq-matches is for M1 windows')
        from doomagent.dm.data import SequentialMatchLoader
        seq = SequentialMatchLoader(train_files, data_cfg.seg_len, data_cfg.stack, bs=bs, dir_weights=dir_weights,
                                    seed=seed, k_future=k_future, event_weights=event_weights, hflip=hflip)
        n_batches = seq.n_batches
        dl = None
    else:
        dl_workers = min(int(workers), 2) if is_cl else int(workers)
        sampler = WeightedRandomSampler(dir_weights_of(ds, dir_weights), len(ds)) if dir_weights else None
        dl = DataLoader(ds, batch_size=bs, shuffle=sampler is None, sampler=sampler, num_workers=dl_workers,
                        pin_memory=dev == 'cuda', persistent_workers=dl_workers > 0,
                        prefetch_factor=(2 if is_cl else 4) if dl_workers else None,
                        worker_init_fn=_bc_worker_init if dl_workers else None)
        n_batches = len(dl)
    hold = make(hold_files) if hold_files else None
    if ego_w > 0 and not memory:
        raise ValueError('the egocentric targets are for M1 (windows)')
    if memory_dropout and not (rnn_residual and 0 < memory_dropout < 1):
        raise ValueError('memory_dropout is in (0, 1) and needs rnn_residual')
    if arch == 'corticalloop':
        if not memory:
            raise ValueError('corticalloop requires m1 (sequential windows)')
        from doomagent.dm.corticalloop import CorticalLoop
        model = CorticalLoop(cfg, in_channels=1, aux=aux_w > 0, aux_chunk=aux_chunk_w > 0.0,
                             grad_checkpoint=grad_checkpoint, action_drop_p=action_drop_p,
                             swa_key_dropout=swa_key_dropout).to(dev)
    elif arch == 'fastloop':
        if not memory:
            raise ValueError('fastloop requires m1 (sequential windows)')
        if fastloop_v6 or getattr(ref, 'arch_version', 0) == 6:
            from doomagent.dm.fastloop_v6 import FastLoopNetV6
            model = FastLoopNetV6(cfg, aux=aux_w > 0, spatial=spatial_w > 0, hidden=hidden,
                                  d_hot=getattr(ref, 'd_hot', 64), d_cold=getattr(ref, 'd_cold', 128),
                                  d_plan=getattr(ref, 'd_plan', 128),
                                  n_branches=ref.planner.n_branches if ref is not None else 8,
                                  num_loops=fastloop_loops, pool=pool, ego=ego_w > 0,
                                  no_plan_bias=no_plan_bias).to(dev)
        else:
            from doomagent.dm.fastloop import FastLoopNet
            model = FastLoopNet(cfg, aux=aux_w > 0, spatial=spatial_w > 0, hidden=hidden,
                                d_fast=d_fast, n_branches=ref.planner.n_branches if ref is not None else 8,
                                num_loops=fastloop_loops, pool=pool, ego=ego_w > 0,
                                plan_gate_on=plan_gate, decoupled_plan=decoupled_plan).to(dev)
    else:
        model = DMNet(cfg, memory, aux=aux_w > 0, spatial=spatial_w > 0, rnn=rnn, hidden=hidden,
                      residual=rnn_residual, pool=pool, ego=ego_w > 0).to(dev)
        model.memory_dropout = memory_dropout
    is_fl = arch == 'fastloop'
    if is_fl:
        model.plan_drop = plan_drop
        # v5/v6 BC/DAgger: K in {2,3,4,5}; PPO switches this off
        model.random_loops = decoupled_plan or getattr(model, 'arch_version', 0) == 6
    if init:
        init_from(model, load_model(init, cfg).state_dict())  # a start without spatial heads gets fresh ones
    if conv_init:
        load_conv(model, conv_init)
    if eta_cold_max is not None:
        if not hasattr(model, 'mem') or not hasattr(model.mem, 'eta_cold_max'):
            raise ValueError('--eta-cold-max is for FastLoopNet v6')
        model.mem.eta_cold_max = float(eta_cold_max)
        model.mem.eta_cold_max_buf.fill_(float(eta_cold_max))
    if reset_cold_eta:
        if not hasattr(model, 'reset_cold_eta'):
            raise ValueError('--reset-cold-eta is for FastLoopNet v6')
        model.reset_cold_eta()
    if freeze_system1:
        if not hasattr(model, 'freeze_system1'):
            raise ValueError('--freeze-system1 is for FastLoopNet v6')
        model.freeze_system1()
    trainable = [p for p in model.parameters() if p.requires_grad]
    gate = [p for n, p in model.named_parameters() if n == 'plan_gate' and p.requires_grad]
    if plan_gate_lr_mult != 1.0 and gate:
        groups = [dict(params=[p for n, p in model.named_parameters()
                               if p.requires_grad and n != 'plan_gate']),
                  dict(params=gate, lr=lr * plan_gate_lr_mult)]
        opt = torch.optim.Adam(groups, lr=lr)
    elif is_cl or weight_decay > 0.0:
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    else:  # BC default: the plan gate trains at the same lr as everything else
        opt = torch.optim.Adam(trainable, lr=lr)
    grad_accum = max(1, int(grad_accum))
    opt_steps_per_epoch = max(1, -(-n_batches // grad_accum))
    total_opt_steps = max(1, epochs * opt_steps_per_epoch)
    if warmup_frac > 0.0:
        import math
        w_steps = max(1, int(round(total_opt_steps * float(warmup_frac))))

        def _lr_lambda(step_idx):
            if step_idx < w_steps:
                return float(step_idx + 1) / float(w_steps)
            prog = float(step_idx - w_steps) / float(max(1, total_opt_steps - w_steps))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * n_batches))
    val = val_plan() if val is None else val
    config = dict(kind=kind, arch=arch, dirs=list(dirs), epochs=epochs, lr=lr, batch_steps=batch_steps, hflip=hflip,
                  aug=aug, init=init, conv_init=conv_init, seed=seed, clip=clip, aux_w=aux_w, spatial_w=spatial_w,
                  dir_weights=dir_weights, rnn=rnn, hidden=hidden, seg_len=cfg.seg_len, burn_in=cfg.burn_in,
                  rnn_residual=rnn_residual, memory_dropout=memory_dropout, no_map_pose=no_map_pose, pool=pool,
                  aug_shift=aug_shift, aug_jitter=aug_jitter, ego_w=ego_w, fastloop_loops=fastloop_loops,
                  plan_drop=plan_drop, plan_gate=plan_gate, decoupled_plan=decoupled_plan, reflex_w=reflex_w,
                  ttt_w=ttt_w, d_fast=d_fast, seq_matches=seq_matches, fastloop_v6=fastloop_v6,
                  freeze_system1=freeze_system1, plan_gate_lr_mult=plan_gate_lr_mult, save_each=save_each,
                  eta_cold_max=eta_cold_max, reset_cold_eta=reset_cold_eta, no_plan_bias=no_plan_bias,
                  plan_var_w=plan_var_w, plan_var_gamma=plan_var_gamma, plan_dc_w=plan_dc_w, xray_every=xray_every,
                  val=[(v.name, len(s)) for v, s in val], train_files=train_files,
                  holdout_files=hold_files)
    live, log, best, t0, stop = Live(out, n_batches, epochs), [], -float('inf'), time.time(), False
    probe = None
    if xray_every and is_fl:
        from doomagent.dm.xray import Probe
        probe = Probe(model)
    for epoch in range(1, epochs + 1):
        sums, n = dict(ce=0.0, acc=0.0, ce_move=0.0, ce_turn=0.0, aux=0.0, spatial=0.0, ego=0.0,
                       aux_chunk=0.0, swa_o_ratio=0.0, swa_gate_mean=0.0), 0
        fl_sums = dict(ttt_loss=0.0, w_norm=0.0, plan_std=0.0, grad_W0=0.0, grad_proj_k=0.0, grad_planner=0.0,
                       grad_s2=0.0, ttt_hot=0.0, ttt_cold=0.0, w_hot_norm=0.0, w_cold_norm=0.0, s_cold_norm=0.0,
                       alpha_hot=0.0, alpha_cold=0.0, eta_hot=0.0, eta_cold=0.0, beta_cold=0.0,
                       plan_gate_sigmoid=0.0, plan_pre_std=0.0, plan_dc_ratio=0.0, plan_var=0.0, plan_dc=0.0)
        h_seq = None
        it = seq.epoch(seed + epoch) if seq is not None else dl
        opt.zero_grad()
        for i, batch in enumerate(it, 1):
            batch = _device(batch, dev)
            if seq is None and hflip and torch.rand(()) < 0.5:
                batch = mirror_batch(batch)
            if aug_shift or aug_jitter:
                batch = _window_aug(batch, aug_shift, aug_jitter)
            if aug and not is_cl:
                batch = _augment(batch)
            f, v, a, m = _to_model(batch, memory, dev)
            snap = probe is not None and i % xray_every == 0
            if snap:
                probe.begin(f.shape[1] - 1, f.shape[1])  # env 0, the last step; the whole window for std/dead
            pa, first_b, mfirst_b, h_in = None, None, None, None
            if is_fl or is_cl:
                if seq is not None:
                    pa, first_b, mfirst_b = batch['prev_action'].to(dev), batch['first'].to(dev), batch['match_first'].to(dev)
                    cur_b = h_seq.l1_cache.shape[0] if (is_cl and h_seq is not None) else (h_seq.shape[1] if h_seq is not None else 0)
                    if h_seq is not None and (cur_b != f.shape[0] or bool(mfirst_b[:, 0].all())):
                        h_seq = None
                    h_in = h_seq
                else:
                    if 'prev_action' in batch:  # executed action beats the teacher label for W_t's k_prev
                        pa = batch['prev_action'].to(dev)
                    else:
                        pa = torch.zeros_like(a)
                        pa[:, 1:] = a[:, :-1]
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=is_fl and dev == 'cuda'):
                if is_cl:
                    logits, h_out, aux = model.forward_aux(
                        f, v, h_in, fut=_fut(model, batch, memory, dev),
                        first=first_b, match_first=mfirst_b, prev_actions=pa, move_actions=a[..., 0],
                        collect_diag=bool(snap or i == n_batches),
                    )
                elif is_fl:
                    logits, h_out, aux = model.forward_aux(f, v, h_in, fut=_fut(model, batch, memory, dev),
                                                           first=first_b, match_first=mfirst_b, prev_actions=pa)
                else:
                    logits, h_out, aux = model.forward_aux(f, v, fut=_fut(model, batch, memory, dev))
                logits = logits.float()
                sw = batch['sample_weight'].to(dev) if (is_cl and 'sample_weight' in batch) else None
                loss, parts = bc_loss(logits, a, m, label_smoothing=label_smoothing, sample_weight=sw)
                if aux_chunk_w > 0.0 and aux is not None and 'aux_chunk' in aux and 'fut_act' in batch:
                    l_chk, _ = aux_chunk_loss(aux['aux_chunk'], batch['fut_act'].to(dev), batch['fut_ok'].to(dev),
                                              m, label_smoothing=label_smoothing)
                    loss = loss + aux_chunk_w * l_chk
                    parts['aux_chunk'] = float(l_chk.detach())
                if reflex_w > 0 and getattr(model, 'decoupled_plan', False):
                    lr_loss, _ = bc_loss(model.last_logits_reflex, a, m)  # v5: the reflex head on every step
                    loss = loss + reflex_w * lr_loss
                if ttt_w > 0 and getattr(model, 'last_ttt_loss', None) is not None:
                    loss = loss + ttt_w * model.last_ttt_loss  # v5: W0/proj_k/gates learn transitions
                le, ep = _extra_losses(model, aux, batch, m, dev, aux_w, spatial_w, no_map_pose, ego_w)
                loss = loss + le
            if snap:
                probe.capture_plan(model)
            if is_fl and (plan_var_w > 0 or plan_dc_w > 0) and getattr(model, 'last_plan_pre', None) is not None:
                from doomagent.dm.fastloop_v6 import plan_vicreg_loss
                pre = model.last_plan_pre
                sel = m.reshape(-1)
                pre = pre[sel] if sel.shape[0] == pre.shape[0] else pre
                if pre.shape[0] > 1:  # a variance needs at least two steps
                    lv, ldc = plan_vicreg_loss(pre, plan_var_gamma)
                    loss = loss + plan_var_w * lv + plan_dc_w * ldc
                    parts['loss_var'], parts['loss_dc'] = float(lv.detach()), float(ldc.detach())
            if seq is not None:
                h_seq = h_out.detach()
            parts['aux'], parts['spatial'], parts['ego'] = ep.get('aux', 0.0), ep.get('spatial', 0.0), ep.get('ego', 0.0)
            parts.setdefault('aux_chunk', 0.0)
            parts['swa_o_ratio'] = model.last_diag.get('swa_o_ratio', 0.0) if is_cl else 0.0
            parts['swa_gate_mean'] = model.last_diag.get('swa_gate_mean', 0.0) if is_cl else 0.0
            (loss / grad_accum).backward()
            if is_fl:
                fl_sums['ttt_loss'] += model.last_diag.get('ttt_loss', 0.0)
                fl_sums['w_norm'] += model.last_diag.get('w_norm', 0.0)
                fl_sums['plan_std'] += model.last_diag.get('plan_std', 0.0)
                mem = getattr(model, 'fast_mem', None) or getattr(model, 'mem', None)
                w0 = getattr(mem, 'W0', None) if mem is not None else None
                if w0 is None:
                    w0 = getattr(mem, 'W0_hot', None) if mem is not None else None
                proj_k = getattr(mem, 'proj_k', None) if mem is not None else None
                if proj_k is None:
                    proj_k = getattr(mem, 'proj_k_hot', None) if mem is not None else None
                if w0 is not None and w0.grad is not None:
                    fl_sums['grad_W0'] += float(w0.grad.norm().item())
                if proj_k is not None and proj_k.weight.grad is not None:
                    fl_sums['grad_proj_k'] += float(proj_k.weight.grad.norm().item())
                p_grads = [p.grad.detach().float().pow(2).sum() for p in model.planner.parameters() if p.grad is not None]
                if p_grads:
                    fl_sums['grad_planner'] += float(torch.sqrt(sum(p_grads)).item())
                for key in ('ttt_hot', 'ttt_cold', 'w_hot_norm', 'w_cold_norm', 's_cold_norm', 'alpha_hot',
                            'alpha_cold', 'eta_hot', 'eta_cold', 'beta_cold', 'plan_gate_sigmoid',
                            'plan_pre_std', 'plan_dc_ratio'):
                    fl_sums[key] += model.last_diag.get(key, 0.0)
                fl_sums['plan_var'] += parts.get('loss_var', 0.0)
                fl_sums['plan_dc'] += parts.get('loss_dc', 0.0)
                s2_prefixes = ('mem.', 'planner.', 'l1.', 'proj_z.', 'proj_l1.', 'plan_nav_head.', 'plan_gate')
                s2 = [p.grad.detach().float().pow(2).sum() for n_, p in model.named_parameters()
                      if p.requires_grad and p.grad is not None and n_.startswith(s2_prefixes)]
                if s2:
                    fl_sums['grad_s2'] += float(torch.sqrt(sum(s2)).item())
            if snap:
                from doomagent.dm.xray import save_train_snapshot
                save_train_snapshot(out, model, probe, f, epoch * n_batches + i, parts, h=h_out,
                                    mode='BC TRAIN')
                probe.end()
            if i % grad_accum == 0 or i == n_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                opt.step()
                sched.step()
                opt.zero_grad()
            sel = m.reshape(-1)
            pred = np.stack([lg.argmax(-1).reshape(-1)[sel].cpu().numpy() for lg in split_logits(logits)], 1)
            live.add(epoch, i, parts, pred, a.reshape(-1, a.shape[-1])[sel].cpu().numpy())
            sums = {k: sums[k] + parts[k] for k in sums}
            n += 1
            if max_minutes and time.time() - t0 > 60 * max_minutes:
                stop = True
                break
        if seq is not None:
            seq.release()  # free the frame maps between epochs; the next epoch reopens them lazily
        if epoch % eval_every and epoch != epochs and not stop:
            continue
        row = dict(epoch=epoch, batches=live.total, minutes=(time.time() - t0) / 60,
                   lr=opt.param_groups[0]['lr'], train_ce=sums['ce'] / max(n, 1),
                   train_ce_move=sums['ce_move'] / max(n, 1), train_ce_turn=sums['ce_turn'] / max(n, 1),
                   train_acc=sums['acc'] / max(n, 1), train_aux=sums['aux'] / max(n, 1),
                   train_spatial=sums['spatial'] / max(n, 1), train_ego=sums['ego'] / max(n, 1))
        if is_cl and n > 0:
            row.update(train_aux_chunk=sums['aux_chunk'] / n, swa_o_ratio=sums['swa_o_ratio'] / n,
                       swa_gate_mean=sums['swa_gate_mean'] / n)
        if is_fl and n > 0:
            row.update({k: val / n for k, val in fl_sums.items()})
        if is_fl:
            w = model.plan_nav_head.weight.detach()
            b = model.plan_nav_head.bias.detach()
            m9 = HEAD_SIZES[0]
            row.update(nav_w_move=float(w[:m9].norm()), nav_w_turn=float(w[m9:].norm()),
                       nav_b_move=float(b[:m9].norm()), nav_b_turn=float(b[m9:].norm()),
                       freeze_system1=bool(freeze_system1))
        if (is_fl or is_cl) and dev == 'cuda':
            row['vram_gb'] = torch.cuda.max_memory_allocated() / 1e9
        if hold is not None:
            metrics, conf = holdout_metrics(model, hold, memory, dev, bs)
            row.update(metrics)
            live.holdout_confusion = {h: c.tolist() for h, c in conf.items()}
        if val:
            state = {k: t.detach().cpu() for k, t in model.state_dict().items()}
            eval_cfg = cfg if val_cfg is None else val_cfg
            if live_dir:
                from doomagent.dm.livetap import write_plan
                name = os.path.basename(str(out)).split('.pt')[0]
                write_plan(f'{name} · сеть на val · эпоха {epoch}', '', sum(len(s) for _, s in val), live_dir, 'eval')
            res = evaluate_plan(val, DMChooser(state, memory, eval_cfg), eval_cfg, workers=eval_workers, live=live_dir)
            score, per = val_score(res)
            s = summarize(res)
            row.update(val_score=score, per_variant=per, frags=s['frags'], kd_total=s['kd_total'],
                       stuck_share=s['stuck_share']['mean'])
            if score > best:
                best = score
                save_model(model, out)
        else:
            save_model(model, out)
        if save_each:
            stem = str(out)[:-3] if str(out).endswith('.pt') else str(out)
            save_model(model, f'{stem}_ep{epoch}.pt')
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
    ap.add_argument('--val', choices=['full', 'base', 'base10', 'obs_map01', 'none'], default='full')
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
    ap.add_argument('--arch', choices=['dmnet', 'fastloop', 'corticalloop'], default='dmnet')
    ap.add_argument('--corticalloop', action='store_true', help='CorticalLoop System 1 (implies --arch corticalloop --seq-matches)')
    ap.add_argument('--no-hflip', action='store_true', help='disable horizontal flip augmentation')
    ap.add_argument('--drop-bottom', type=float, default=0.0, help='drop bottom fraction of r0/r1 episodes by net_frags')
    ap.add_argument('--event-weights', action='store_true', help='downweight stuck and boost pre-combat/switch/damage windows')
    ap.add_argument('--aux-chunk-w', type=float, default=0.0, help='BC-only k=4 future action-chunking loss weight')
    ap.add_argument('--label-smoothing', type=float, default=0.0, help='Cross-entropy label smoothing')
    ap.add_argument('--weight-decay', type=float, default=0.0, help='AdamW weight decay')
    ap.add_argument('--warmup-frac', type=float, default=0.0, help='Linear LR warmup fraction before cosine decay')
    ap.add_argument('--action-drop-p', type=float, default=0.0, help='BC-only dropout on previous action embedding')
    ap.add_argument('--swa-key-dropout', type=float, default=0.0, help='BC-only dropout on past SWA keys inside W=16')
    ap.add_argument('--grad-checkpoint', action='store_true', help='Gradient checkpointing in CorticalLoop backbone')
    ap.add_argument('--grad-accum', type=int, default=1, help='Gradient accumulation steps')
    ap.add_argument('--fastloop-loops', type=int, default=4)
    ap.add_argument('--plan-drop', type=float, default=0.0,
                    help='training only: chance to zero the FastLoop planner path for a whole window')
    ap.add_argument('--plan-gate', action='store_true',
                    help='FastLoop v4: gated plan residual (gate starts near zero)')
    ap.add_argument('--fastloop-v6', action='store_true',
                    help='FastLoopNet v6: L1 window + hot/cold fast-weight memory')
    ap.add_argument('--freeze-system1', action='store_true',
                    help='v6: freeze body/fc/gru/head/aux, train only System 2')
    ap.add_argument('--plan-gate-lr-mult', type=float, default=1.0,
                    help='v6 BC: plan_gate lr multiplier (default 1.0; PPO uses its own flag)')
    ap.add_argument('--save-each', action='store_true',
                    help='save <out>_ep<epoch>.pt at every logged epoch')
    ap.add_argument('--eta-cold-max', type=float, default=None,
                    help='v6: override the cold update-rate cap (old checkpoints keep their 0.5)')
    ap.add_argument('--reset-cold-eta', action='store_true',
                    help='v6: reset gate_eta_cold to its fresh init (eta_cold = eta_cold_max / 2)')
    ap.add_argument('--no-plan-bias', action='store_true',
                    help='v6.1: no bias in plan_nav_head and the planner readout (anti-collapse)')
    ap.add_argument('--plan-var-w', type=float, default=0.0,
                    help='v6.1: weight of the VICReg variance hinge on plan_pre (0.10 for v6.1)')
    ap.add_argument('--plan-var-gamma', type=float, default=0.75, help='v6.1: variance target std (default 0.75)')
    ap.add_argument('--plan-dc-w', type=float, default=0.0,
                    help='v6.1: weight of the DC mean penalty on plan_pre (0.10 for v6.1)')
    ap.add_argument('--xray-every', type=int, default=0,
                    help='write xray_latest.* every N batches for scripts/dm/xray_server.py --mode watch')
    ap.add_argument('--decoupled-plan', action='store_true',
                    help='FastLoop v5: reflex heads + loop residual only on move/turn, stop-grad to the CNN')
    ap.add_argument('--seq-matches', action='store_true',
                    help='v5: whole matches in order, carrying h/W_t across seg_len chunks')
    ap.add_argument('--reflex-w', type=float, default=None,
                    help='v5: BC weight of the pure reflex logits (default 0.3 with --decoupled-plan)')
    ap.add_argument('--ttt-w', type=float, default=None,
                    help='v5: weight of the TTT next-state loss (default 0.2 with --decoupled-plan)')
    ap.add_argument('--d-fast', type=int, default=None, help='FastLoop memory width (default 64)')
    a = ap.parse_args()
    if a.corticalloop:
        a.arch, a.seq_matches = 'corticalloop', True
    if a.fastloop_v6:
        a.decoupled_plan, a.arch = True, 'fastloop'
    if a.reflex_w is None:
        a.reflex_w = 0.3 if a.decoupled_plan else 0.0
    if a.ttt_w is None:
        a.ttt_w = 0.2 if a.decoupled_plan else 0.0
    cfg = replace(DM, seg_len=a.seg_len, burn_in=a.seg_len // 4) if a.seg_len != DM.seg_len else DM
    val_cfg = None
    if a.val == 'obs_map01':
        from doomagent.variants import Variant
        val = [(Variant('newmap_map01', pwads=('data/dm/obsidian_dm_v1.wad',), split='newmap', kind='map'),
                tuple(range(50000, 50008)))]
        val_cfg = replace(cfg, map='map01')
    else:
        val = {'full': None, 'base': [(BASE, VAL_SEEDS)], 'base10': [(BASE, VAL_SEEDS[:10])], 'none': []}[a.val]
    print('best val_score:', train(a.kind, a.dirs, a.out, a.epochs, a.lr, batch_steps=a.batch_steps,
                                   hflip=not a.no_hflip, eval_every=a.eval_every,
                                   val=val, init=a.init, conv_init=a.conv_init, seed=a.seed, cfg=cfg,
                                   rnn=a.rnn, hidden=a.hidden, rnn_residual=a.rnn_residual,
                                   memory_dropout=a.memory_dropout, no_map_pose=a.no_map_pose, pool=a.pool,
                                   aug_shift=a.aug_shift, aug_jitter=a.aug_jitter, ego_w=a.ego,
                                   arch=a.arch, fastloop_loops=a.fastloop_loops,
                                   plan_drop=a.plan_drop, plan_gate=a.plan_gate,
                                   decoupled_plan=a.decoupled_plan, reflex_w=a.reflex_w, ttt_w=a.ttt_w,
                                   d_fast=a.d_fast, seq_matches=a.seq_matches, fastloop_v6=a.fastloop_v6,
                                   freeze_system1=a.freeze_system1, plan_gate_lr_mult=a.plan_gate_lr_mult,
                                   save_each=a.save_each, eta_cold_max=a.eta_cold_max,
                                   reset_cold_eta=a.reset_cold_eta, no_plan_bias=a.no_plan_bias,
                                   plan_var_w=a.plan_var_w, plan_var_gamma=a.plan_var_gamma, plan_dc_w=a.plan_dc_w,
                                   xray_every=a.xray_every, drop_bottom=a.drop_bottom,
                                   event_weights=a.event_weights, aux_chunk_w=a.aux_chunk_w,
                                   label_smoothing=a.label_smoothing, weight_decay=a.weight_decay,
                                   warmup_frac=a.warmup_frac, action_drop_p=a.action_drop_p,
                                   swa_key_dropout=a.swa_key_dropout, grad_checkpoint=a.grad_checkpoint,
                                   grad_accum=a.grad_accum, val_cfg=val_cfg,
                                   workers=a.workers, eval_workers=a.eval_workers,
                                   max_minutes=a.max_minutes, live_dir=None if a.no_live else 'runs/dm/live',
                                   aux_w=a.aux, spatial_w=a.spatial,
                                   dir_weights={d: float(w) for d, w in (x.rsplit('=', 1) for x in a.weight)} or None))

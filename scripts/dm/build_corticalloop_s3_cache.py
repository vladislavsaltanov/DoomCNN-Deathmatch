"""Precompute fp16 System 1 feature cache (z0, m0, h_s1) on E: for Stage 3 CorticalLoop BC.

Safety invariants:
- Loads frozen System 1 checkpoint (e.g. runs/dm/corticalloop_s1/bc_s1.pt) with deterministic fp32 rules.
- Verifies output path stays on E: and keeps >= 20 GB free before writing (~6.5 GB uncompressed fp16).
- Runs single-GPU B=1 chunked inference sequentially per episode, carrying L1/SWA state cleanly.
"""
import argparse
import glob
import json
import os
import shutil
import time

import numpy as np
import torch

from doomagent.dm.config import DM
from doomagent.dm.model import load_model


def _discover_dirs(data_root: str) -> list[str]:
    dirs = [os.path.join(data_root, 'r0'), os.path.join(data_root, 'r1')]
    dirs.extend(sorted(glob.glob(os.path.join(data_root, 'obs_v4_demo_*'))))
    return [d for d in dirs if os.path.isdir(d)]


@torch.no_grad()
def encode_episode_fp16(model, npz_path: str, dev: torch.device, chunk_len: int = 64) -> dict[str, np.ndarray]:
    """[Query] Run frozen System 1 across an episode cleanly in chunk_len steps -> fp16 numpy dict."""
    frames_mm = np.load(npz_path[:-4] + '.frames.npy', mmap_mode='r')
    with np.load(npz_path) as z:
        vec = z['vec'].astype(np.float32)
        first = z['first'].astype(bool)
        act_src = z['executed'] if 'executed' in z.files else z['actions']
        T = int(len(act_src))
        prev = np.zeros_like(act_src, dtype=np.int64)
        if T > 1:
            prev[1:] = act_src[:-1]

    first_in = first.copy()
    first_in[0] = True
    state = None
    z0_list, m0_list, h_list = [], [], []
    for s in range(0, T, chunk_len):
        e = min(s + chunk_len, T)
        fr_t = torch.from_numpy(np.array(frames_mm[s:e], copy=True)).to(dev, non_blocking=False)
        fr_t = fr_t.unsqueeze(0).unsqueeze(2)  # (1, L, 1, 240, 320)
        vec_t = torch.from_numpy(vec[s:e]).unsqueeze(0).to(dev)
        pa_t = torch.from_numpy(prev[s:e]).unsqueeze(0).to(dev)
        f_t = torch.from_numpy(first_in[s:e]).unsqueeze(0).to(dev)
        z0, m0, h_s1, state = model.encode_s1(fr_t, vec_t, state=state, prev_actions=pa_t, first=f_t)
        state = state.detach()
        z0_list.append(z0[0].to(torch.float16).cpu().numpy())
        m0_list.append(m0[0].to(torch.float16).cpu().numpy())
        h_list.append(h_s1[0].to(torch.float16).cpu().numpy())

    return {
        'z0': np.concatenate(z0_list, axis=0),
        'm0': np.concatenate(m0_list, axis=0),
        'h_s1': np.concatenate(h_list, axis=0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='runs/dm/corticalloop_s1/bc_s1.pt')
    ap.add_argument('--data-root', default='E:/OtherProjects/DoomCNN/DoomCNN/data/dm')
    ap.add_argument('--out-dir', default='E:/OtherProjects/DoomCNN/DoomCNN/data/dm_cache_cl_fp16')
    ap.add_argument('--chunk-len', type=int, default=64)
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    out_abs = os.path.abspath(args.out_dir)
    drive = os.path.splitdrive(out_abs)[0].upper()
    assert drive == 'E:', f'Stage 3 cache must reside on E: drive, got {out_abs}'
    free_gb = shutil.disk_usage('E:/').free / (1024 ** 3)
    assert free_gb >= 20.0, f'Need >= 20 GB free on E:, found {free_gb:.2f} GB'

    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(args.ckpt, DM).to(dev).eval()
    assert getattr(model, 'arch', '') == 'corticalloop', 'Checkpoint must be CorticalLoop'

    dirs = _discover_dirs(args.data_root)
    files = []
    for d in dirs:
        ds_name = os.path.basename(os.path.normpath(d))
        for p in sorted(glob.glob(os.path.join(d, 'ep_*.npz'))):
            files.append((ds_name, p))
    assert files, f'No episode .npz files found under {args.data_root}'

    os.makedirs(out_abs, exist_ok=True)
    t0 = time.perf_counter()
    total_steps = 0
    total_bytes = 0
    per_ds = {}
    sample_check = None

    for idx, (ds_name, npz_path) in enumerate(files, 1):
        ds_out = os.path.join(out_abs, ds_name)
        os.makedirs(ds_out, exist_ok=True)
        out_npz = os.path.join(ds_out, os.path.basename(npz_path))
        if os.path.exists(out_npz) and not args.overwrite:
            with np.load(out_npz) as c:
                steps = int(c['h_s1'].shape[0])
            size_b = os.path.getsize(out_npz)
        else:
            cached = encode_episode_fp16(model, npz_path, dev, chunk_len=args.chunk_len)
            tmp_path = out_npz[:-4] + '.tmp.npz'
            np.savez(tmp_path, **cached)
            os.replace(tmp_path, out_npz)
            steps = int(cached['h_s1'].shape[0])
            size_b = os.path.getsize(out_npz)
            if sample_check is None:
                # Verify first encoded episode matches fp32 encode_trunk first chunk within fp16 rounding tolerance.
                frames_mm = np.load(npz_path[:-4] + '.frames.npy', mmap_mode='r')
                with np.load(npz_path) as z:
                    v0 = torch.from_numpy(z['vec'][:32].astype(np.float32)).unsqueeze(0).to(dev)
                    f0 = torch.from_numpy(z['first'][:32].astype(bool)).unsqueeze(0).to(dev)
                    f0[:, 0] = True
                    act0 = z['executed'] if 'executed' in z.files else z['actions']
                    pa0 = np.zeros_like(act0[:32], dtype=np.int64)
                    pa0[1:] = act0[:31]
                    pa0_t = torch.from_numpy(pa0).unsqueeze(0).to(dev)
                fr0 = torch.from_numpy(np.array(frames_mm[:32], copy=True)).unsqueeze(0).unsqueeze(2).to(dev)
                with torch.no_grad():
                    h_ref, _, _, z0_ref, m0_ref = model.encode_trunk(fr0, v0, prev_actions=pa0_t, first=f0)
                sample_check = {
                    'episode': os.path.join(ds_name, os.path.basename(npz_path)),
                    'max_diff_z0': round(float((torch.from_numpy(cached['z0'][:32]).float().to(dev) - z0_ref[0]).abs().max()), 5),
                    'max_diff_m0': round(float((torch.from_numpy(cached['m0'][:32]).float().to(dev) - m0_ref[0]).abs().max()), 5),
                    'max_diff_hs1': round(float((torch.from_numpy(cached['h_s1'][:32]).float().to(dev) - h_ref[0]).abs().max()), 5),
                }

        total_steps += steps
        total_bytes += size_b
        st_ds = per_ds.setdefault(ds_name, {'episodes': 0, 'steps': 0, 'mb': 0.0})
        st_ds['episodes'] += 1
        st_ds['steps'] += steps
        st_ds['mb'] = round(st_ds['mb'] + size_b / (1024 ** 2), 2)
        if idx % 50 == 0 or idx == len(files):
            dt = time.perf_counter() - t0
            print(f'[{idx}/{len(files)}] steps={total_steps} size_gb={total_bytes / (1024 ** 3):.2f} '
                  f'rate={total_steps / max(dt, 1e-6):.0f} steps/s', flush=True)

    manifest = {
        'ckpt': args.ckpt,
        'chunk_len': args.chunk_len,
        'total_episodes': len(files),
        'total_steps': total_steps,
        'total_gb': round(total_bytes / (1024 ** 3), 3),
        'free_e_after_gb': round(shutil.disk_usage('E:/').free / (1024 ** 3), 2),
        'elapsed_s': round(time.perf_counter() - t0, 1),
        'sample_fp16_check': sample_check,
        'datasets': per_ds,
    }
    with open(os.path.join(out_abs, 'manifest.json'), 'w', encoding='utf-8') as fh:
        json.dump(manifest, fh, indent=2)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    main()

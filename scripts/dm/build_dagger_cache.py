"""Build Stage 3 fp16 cache + teacher-forced memory-error traces for DAgger episodes.

Per episode (student-executed frames from record_dagger):
- S1 cache (z0/m0/h_s1) via the existing encode_episode_fp16 (prev_action = student executed).
- Mem trace targets (e_hot_t/e_cold_t): run the student's own mem module over the same cached
  features but conditioned on the TEACHER's action history (counterfactual correct encoding).
  Chunked through encode_s2_from_cache so resets/state carry match training exactly.
Output mirrors data/dm_cache_cl_fp16 layout under --cache-out (default .../dagger_v1).
"""
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import glob
import shutil

import numpy as np
import torch

from doomagent.dm.config import DM
from doomagent.dm.model import load_model
from build_corticalloop_s3_cache import encode_episode_fp16


@torch.no_grad()
def mem_trace_teacher(model, z0, m0, teacher_actions, first, dev, chunk_len=32):
    """[Query] e_hot/e_cold trace (T,D) if the student's mem saw the teacher's action history."""
    T = len(teacher_actions)
    prev_t = np.zeros_like(teacher_actions)
    if T > 1:
        prev_t[1:] = teacher_actions[:-1]
    respawn = first.copy()
    respawn[0] = False
    match_first = np.zeros(T, dtype=bool)
    match_first[0] = True
    model.every_depth = False
    st, eh_list, ec_list = None, [], []
    for s in range(0, T, chunk_len):
        e = min(s + chunk_len, T)
        prev_chunk = torch.from_numpy(prev_t[s:e][None]).to(dev)
        _, st, _ = model.encode_s2_from_cache(
            torch.from_numpy(z0[s:e][None].astype(np.float32)).to(dev),
            torch.from_numpy(m0[s:e][None].astype(np.float32)).to(dev),
            state=st, prev_actions=prev_chunk,
            first=torch.from_numpy(respawn[s:e][None]).to(dev),
            match_first=torch.from_numpy(match_first[s:e][None]).to(dev),
            num_loops=1, collect_diag=False)
        eh_list.append(model.last_e_hot[0].float().cpu().numpy())
        ec_list.append(model.last_e_cold[0].float().cpu().numpy())
    return np.concatenate(eh_list, 0), np.concatenate(ec_list, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default='data/dm/dagger_v1')
    ap.add_argument('--cache-out', default='E:/OtherProjects/DoomCNN/DoomCNN/data/dm_cache_cl_fp16/dagger_v1')
    ap.add_argument('--model', required=True, help='student ckpt whose mem module defines the trace')
    args = ap.parse_args()

    assert shutil.disk_usage('C:/').free >= 8 * (1024 ** 3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(args.model, DM).to(dev).eval()
    os.makedirs(args.cache_out, exist_ok=True)
    eps = sorted(glob.glob(os.path.join(args.data_dir, 'ep_*.npz')))
    print(f'dagger cache: {len(eps)} episodes, model={args.model}', flush=True)
    total = 0
    for npz_path in eps:
        base = os.path.basename(npz_path)
        out_path = os.path.join(args.cache_out, base)
        if os.path.exists(out_path):
            print('skip done', base, flush=True)
            continue
        cached = encode_episode_fp16(model, npz_path, dev)
        with np.load(npz_path) as z:
            teacher_actions = np.asarray(z['actions'], dtype=np.int64)
            first = np.asarray(z['first'], dtype=bool)
        eh, ec = mem_trace_teacher(model, cached['z0'].astype(np.float32), cached['m0'].astype(np.float32),
                                   teacher_actions, first, dev)
        np.savez(out_path, **cached, e_hot_t=eh.astype(np.float16), e_cold_t=ec.astype(np.float16))
        total += len(teacher_actions)
        print(f'done {base} T={len(teacher_actions)}', flush=True)
    print(f'total steps {total} -> {args.cache_out}', flush=True)


if __name__ == '__main__':
    main()

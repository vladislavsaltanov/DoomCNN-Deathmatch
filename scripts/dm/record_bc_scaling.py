"""V7 scaling stage 1: teacher demo recording on expanded train maps (configs/dm/train_packs.json).

Batches per pack: record_dataset(teacher labels, warp diversity) -> encode z0/m0/h_s1/prox
into data/dm_cache_scaling_fp16/<ds>/ -> delete .frames.npy (disk-safe; frames ~77MB/ep).
Source npz stays in data/dm_scaling/<ds>/ (small, no frames).
"""
import argparse
import glob
import json
import os
import shutil
import sys
import time
from dataclasses import replace

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch

from doomagent.dm.config import DM
from doomagent.dm.corticalloop import CorticalLoop
from doomagent.dm.record import record_dataset
from doomagent.variants import Variant

sys.path.insert(0, os.path.join('scripts', 'dm'))
from build_triloop_cache import H1_CKPT, H2_CKPT, encode_episode  # noqa: E402

TEACHER_EXEC_PLACEHOLDER = None


class TeacherExecutor:
    """Executor adapter: executes the privileged teacher label (same as teacher_ceiling)."""

    def reset(self, seed=None):
        pass

    def __call__(self, obs, priv, label=None):
        return label


def load_host_model(dev):
    model = CorticalLoop(DM, aux=True, loop_variant='triloop')
    h2 = torch.load(H2_CKPT, map_location='cpu')
    miss, unexp = model.load_state_dict(h2['state'], strict=False)
    assert not unexp, unexp[:5]
    h1 = torch.load(H1_CKPT, map_location='cpu')
    model.proximity.load_state_dict(h1['state'], strict=True)
    return model.to(dev).eval()


def encode_new(model, dev, src_dir, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    n_new = 0
    for src in sorted(glob.glob(os.path.join(src_dir, 'ep_*.npz'))):
        name = os.path.basename(src)
        out_npz = os.path.join(cache_dir, name)
        frames = src[:-4] + '.frames.npy'
        if os.path.exists(out_npz):
            if os.path.exists(frames):
                os.remove(frames)
            continue
        if not os.path.exists(frames):
            continue
        cached = encode_episode(model, src, dev)
        tmp = out_npz[:-4] + '.tmp.npz'
        np.savez(tmp, **cached)
        os.replace(tmp, out_npz)
        os.remove(frames)
        n_new += 1
    return n_new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--maps-file', default='configs/dm/train_packs.json')
    ap.add_argument('--matches-per-map', type=int, default=45)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--batch-matches', type=int, default=80)
    ap.add_argument('--out-root', default='data/dm_scaling')
    ap.add_argument('--cache-root', default='data/dm_cache_scaling_fp16')
    ap.add_argument('--seed-base', type=int, default=90000)
    ap.add_argument('--warp-p', type=float, default=0.5)
    ap.add_argument('--packs', default='', help='comma subset of prefixes (obs,obs215,...)')
    ap.add_argument('--max-batches', type=int, default=0, help='stop after N batches (smoke/testing)')
    a = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_host_model(dev)

    man = json.load(open(a.maps_file))
    packs = man['packs']
    if a.packs:
        keep = {p.strip() for p in a.packs.split(',') if p.strip()}
        packs = [p for p in packs if p['prefix'] in keep]
    cfg = replace(DM, depth=True, cheats=True)
    executor = TeacherExecutor()
    batches_done = 0
    for pack in packs:
        ds = pack['prefix']
        wad = pack['pwad']
        maps = pack['maps']
        print(f'=== pack {ds}: {len(maps)} maps x {a.matches_per_map} matches ===', flush=True)
        jobs = []
        for mi, m in enumerate(maps):
            ml = m.lower()
            v = Variant(f'{ds}_{ml}', pwads=(wad,), split='train', kind='map', doom_map=ml)
            seeds = tuple(a.seed_base + mi * 100 + j for j in range(a.matches_per_map))
            jobs.append((v, seeds))
        out_dir = os.path.join(a.out_root, ds)
        cache_dir = os.path.join(a.cache_root, ds)
        # pending matches only
        todo = []
        for v, seeds in jobs:
            rem = [s for s in seeds if not os.path.exists(os.path.join(out_dir, f'ep_{v.name}_{s}.npz'))]
            if rem:
                todo.append((v, rem))
        pending = sum(len(s) for _, s in todo)
        print(f'pack {ds}: pending {pending} matches', flush=True)
        idx = 0
        while idx < len(todo):
            batch, cnt = [], 0
            while idx < len(todo) and cnt < a.batch_matches:
                v, seeds = todo[idx]
                take = seeds[: max(1, a.batch_matches - cnt)]
                batch.append((v, take))
                if len(take) == len(seeds):
                    idx += 1
                else:
                    todo[idx] = (v, seeds[len(take):])
                cnt += len(take)
            t0 = time.time()
            record_dataset(out_dir, batch, executor, cfg, workers=a.workers, warp_p=a.warp_p)
            t1 = time.time()
            n_new = encode_new(model, dev, out_dir, cache_dir)
            print(f'[{ds}] batch {batches_done+1}: {cnt} matches in {t1-t0:.0f}s, encoded {n_new} '
                  f'({time.time()-t1:.0f}s) -> {cache_dir}', flush=True)
            batches_done += 1
            if a.max_batches and batches_done >= a.max_batches:
                print('max_batches reached, stopping', flush=True)
                return
    print('DONE all packs', flush=True)


if __name__ == '__main__':
    main()

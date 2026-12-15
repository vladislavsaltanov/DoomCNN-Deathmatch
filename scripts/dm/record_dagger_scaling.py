"""V7 scaling stage 2 (DAgger rounds): student rollouts + teacher labels on expanded train maps.

Reuses DMChooser as executor (student plays, teacher labels every step via record_match),
batches per pack, encodes z0/m0/h_s1/prox to cache dir, deletes frames (disk-safe).
"""
import argparse
import glob
import json
import os
import sys
import time
from dataclasses import replace

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch

from doomagent.dm.agent import DMChooser
from doomagent.dm.config import DM
from doomagent.dm.model import load_model
from doomagent.dm.record import record_dataset
from doomagent.variants import Variant

sys.path.insert(0, os.path.join('scripts', 'dm'))
from build_triloop_cache import encode_episode  # noqa: E402
from record_bc_scaling import load_host_model  # noqa: E402


class StudentExecutor:
    def __init__(self, chooser):
        self.chooser = chooser

    def reset(self, seed=None):
        self.chooser.reset()

    def __call__(self, obs, priv, label=None):
        return self.chooser(obs, priv)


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
    ap.add_argument('--ckpt', required=True, help='student checkpoint for this DAgger round')
    ap.add_argument('--maps-file', default='configs/dm/train_packs.json')
    ap.add_argument('--matches-per-map', type=int, default=30)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--batch-matches', type=int, default=40)
    ap.add_argument('--out-root', default='data/dm_dagger_scaling')
    ap.add_argument('--cache-root', default='data/dm_cache_dagger_scaling_fp16')
    ap.add_argument('--seed-base', type=int, default=95000)
    ap.add_argument('--warp-p', type=float, default=0.0)
    ap.add_argument('--packs', default='')
    ap.add_argument('--maps', default='', help='comma map names subset (e.g. map03,map06)')
    ap.add_argument('--mode', choices=['baseline', 'stay_latch', 'stay_latch_osc'], default='baseline')
    ap.add_argument('--osc-latch-k', type=int, default=24)
    ap.add_argument('--num-loops', type=int, default=4)
    ap.add_argument('--max-batches', type=int, default=0)
    a = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    cfg = replace(DM, depth=True, cheats=True)
    model = load_model(a.ckpt, cfg)
    state, mem = model.state_dict(), model.memory
    del model
    chooser_kw = {}
    if a.mode in ('stay_latch', 'stay_latch_osc'):
        chooser_kw.update(stay_latch_k=12, escape=True)
    if a.mode == 'stay_latch_osc':
        chooser_kw['osc_latch_k'] = int(a.osc_latch_k)
    chooser = DMChooser(state, mem, cfg, num_loops=int(a.num_loops), **chooser_kw)
    executor = StudentExecutor(chooser)
    host = load_host_model(dev)

    man = json.load(open(a.maps_file))
    packs = man['packs']
    if a.packs:
        keep = {p.strip() for p in a.packs.split(',') if p.strip()}
        packs = [p for p in packs if p['prefix'] in keep]
    batches_done = 0
    for pack in packs:
        ds = pack['prefix']
        wad = pack['pwad']
        maps = pack['maps']
        if a.maps:
            keep_maps = {m.strip().lower() for m in a.maps.split(',') if m.strip()}
            maps = [m for m in maps if m.lower() in keep_maps]
            if not maps:
                continue
        print(f'=== dagger pack {ds}: {len(maps)} maps x {a.matches_per_map} ===', flush=True)
        todo = []
        for mi, m in enumerate(maps):
            ml = m.lower()
            v = Variant(f'{ds}_{ml}', pwads=(wad,), split='train', kind='map', doom_map=ml)
            seeds = [a.seed_base + mi * 100 + j for j in range(a.matches_per_map)]
            out_dir = os.path.join(a.out_root, ds)
            rem = [s for s in seeds if not os.path.exists(os.path.join(out_dir, f'ep_{v.name}_{s}.npz'))]
            if rem:
                todo.append((v, rem))
        out_dir = os.path.join(a.out_root, ds)
        cache_dir = os.path.join(a.cache_root, ds)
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
            n_new = encode_new(host, dev, out_dir, cache_dir)
            print(f'[{ds}] batch {batches_done+1}: {cnt} matches {t1-t0:.0f}s, encoded {n_new} '
                  f'({time.time()-t1:.0f}s) -> {cache_dir}', flush=True)
            batches_done += 1
            if a.max_batches and batches_done >= a.max_batches:
                print('max_batches reached, stopping', flush=True)
                return
    print('DONE all packs', flush=True)


if __name__ == '__main__':
    main()

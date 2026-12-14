"""Stage A cache: fp16 z0/m0/h_s1 (new H2 vision tract) + prox depth/conf (H1 run3
encoder) per episode, mirroring build_corticalloop_s3_cache format plus prox arrays.
Dirs: r0, r1, obs_v4_demo_*, h2_round0 under data/dm. Out: data/dm_cache_triloop_fp16."""
import glob
import os
import shutil
import time

import numpy as np
import torch

from doomagent.dm.config import DM
from doomagent.dm.corticalloop import CorticalLoop

DATA_ROOT = 'data/dm'
OUT = 'E:/OtherProjects/DoomCNN/DoomCNN/data/dm_cache_triloop_fp16'
H2_CKPT = 'runs/dm/h2_vision/last.pt'
H1_CKPT = 'runs/dm/h1_proximity/last.pt'


def discover():
    dirs = [os.path.join(DATA_ROOT, d) for d in ('r0', 'r1', 'h2_round0', 'dagger_v1', 'dagger_triloop', 'wedgeexec')]
    dirs += sorted(glob.glob(os.path.join(DATA_ROOT, 'obs_v4_demo_*')))
    files = []
    for d in dirs:
        if os.path.isdir(d):
            ds = os.path.basename(os.path.normpath(d))
            files += [(ds, p) for p in sorted(glob.glob(os.path.join(d, 'ep_*.npz')))]
    return files


@torch.no_grad()
def encode_episode(model, npz_path, dev, chunk_len=64):
    mm = np.load(npz_path[:-4] + '.frames.npy', mmap_mode='r')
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
    z0s, m0s, hs, pds, pcs = [], [], [], [], []
    for s in range(0, T, chunk_len):
        e = min(s + chunk_len, T)
        fr = torch.from_numpy(np.array(mm[s:e], copy=True)).to(dev)
        fr_t = fr.unsqueeze(0).unsqueeze(2)  # (1,L,1,240,320) stack=1 (backbone reads last frame)
        z0, m0, h, state = model.encode_s1(fr_t, torch.from_numpy(vec[s:e]).unsqueeze(0).to(dev),
                                           state=state,
                                           prev_actions=torch.from_numpy(prev[s:e]).unsqueeze(0).to(dev),
                                           first=torch.from_numpy(first_in[s:e]).unsqueeze(0).to(dev))
        state = state.detach()
        z0s.append(z0[0].half().cpu().numpy()); m0s.append(m0[0].half().cpu().numpy())
        hs.append(h[0].half().cpu().numpy())
        po = model.proximity((fr.float() / 255.0).unsqueeze(1))
        pds.append(po['depth'].half().cpu().numpy()); pcs.append(po['conf_logit'].half().cpu().numpy())
    return dict(z0=np.concatenate(z0s), m0=np.concatenate(m0s), h_s1=np.concatenate(hs),
                prox_depth=np.concatenate(pds), prox_conf=np.concatenate(pcs))


def main():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    free_gb = shutil.disk_usage('E:/').free / (1024 ** 3)
    assert free_gb >= 20.0, f'need >=20GB free on E:, have {free_gb:.1f}'
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CorticalLoop(DM, aux=True, loop_variant='triloop')
    h2 = torch.load(H2_CKPT, map_location='cpu')
    miss, unexp = model.load_state_dict(h2['state'], strict=False)
    assert not unexp, unexp[:5]
    h1 = torch.load(H1_CKPT, map_location='cpu')
    model.proximity.load_state_dict(h1['state'], strict=True)
    model = model.to(dev).eval()
    print(f'host loaded: {len(miss)} missing (fresh S2/prox-tokenizer as designed)', flush=True)
    files = discover()
    print(f'{len(files)} episodes', flush=True)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    tot = 0
    for idx, (ds, p) in enumerate(files, 1):
        out_dir = os.path.join(OUT, ds)
        os.makedirs(out_dir, exist_ok=True)
        out_npz = os.path.join(out_dir, os.path.basename(p))
        if os.path.exists(out_npz):
            with np.load(out_npz) as c:
                tot += int(c['h_s1'].shape[0])
            continue
        cached = encode_episode(model, p, dev)
        tmp = out_npz[:-4] + '.tmp.npz'
        np.savez(tmp, **cached)
        os.replace(tmp, out_npz)
        tot += int(cached['h_s1'].shape[0])
        if idx % 100 == 0:
            print(f'{idx}/{len(files)} eps, {tot} steps, {time.time()-t0:.0f}s', flush=True)
    print(f'DONE {len(files)} eps {tot} steps in {time.time()-t0:.0f}s -> {OUT}', flush=True)


if __name__ == '__main__':
    main()

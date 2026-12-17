"""Align an expanded SpatialMapMemory checkpoint's w_map to the base policy's map contribution.

The offline-trained expanded map_mem has a different 128-d readout basis than the old 16x16 map.
This fits a ridge-regularised linear w_map so that w_map @ feat_new reproduces w_map_old @ feat_old
on cached train episodes (no labels): the expanded model starts behaviourally close to --base while
the offline map features stay intact for PPO. Reads --expanded-ckpt (built by build_spatial_map_init.py,
w_map=0) and saves the aligned checkpoint to --out.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_triloop_bc import CACHE_ROOT, SRC_ROOT, discover_items, iter_groups  # noqa: E402

from doomagent.dm.config import DM  # noqa: E402
from doomagent.dm.corticalloop_s3 import preload_labels  # noqa: E402
from doomagent.dm.model import load_model, save_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='runs/dm/triloop_ppo/step_00204k.pt')
    ap.add_argument('--expanded-ckpt', default='runs/dm/triloop_204k_map32.pt')
    ap.add_argument('--out', default='runs/dm/triloop_204k_map32_align.pt')
    ap.add_argument('--datasets', default='obs,dagger_triloop,dagger_v1')
    ap.add_argument('--limit', type=int, default=40)
    ap.add_argument('--groups', type=int, default=32)
    ap.add_argument('--seg-len', type=int, default=64)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--seed', type=int, default=4242)
    ap.add_argument('--lambda', dest='ridge', type=float, default=10.0)
    a = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    old = load_model(a.base, DM).to(dev).eval()
    new = load_model(a.expanded_ckpt, DM).to(dev).eval()
    assert new.spatial_map_on and new.w_map.weight.abs().max() == 0.0
    keep = {d.strip() for d in a.datasets.split(',') if d.strip()}
    roots = [(CACHE_ROOT, SRC_ROOT), ('data/dm_cache_scaling_fp16', 'data/dm_scaling')]
    items = [it for it in discover_items(roots) if it['ds'] in keep][:a.limit]
    label_cache = preload_labels(items)
    d = old.map_mem.d_loop
    XtX = torch.zeros(d, d, dtype=torch.float64)
    XtY = torch.zeros(d, d, dtype=torch.float64)
    y2 = 0.0
    rows = 0
    with torch.no_grad():
        for gi, b in enumerate(iter_groups(items, a.bs, a.seg_len, a.seed, label_cache)):
            if gi >= a.groups or b['z0'].shape[1] < a.seg_len:
                break
            z0, m0 = b['z0'].to(dev), b['m0'].to(dev)
            prox = (b['prox_depth'].to(dev), b['prox_conf'].to(dev))
            pa, first, mf = b['prev_action'].to(dev), b['respawn'].to(dev), b['match_first'].to(dev)
            old.encode_s2_from_cache(z0, m0, prev_actions=pa, first=first, match_first=mf,
                                     prox=prox, collect_diag=False)
            fo = old.last_map_feat.float().reshape(-1, d)
            new.encode_s2_from_cache(z0, m0, prev_actions=pa, first=first, match_first=mf,
                                     prox=prox, collect_diag=False)
            fn = new.last_map_feat.float().reshape(-1, d)
            y = old.w_map(fo)
            fn64, y64 = fn.double().cpu(), y.double().cpu()
            XtX += fn64.T @ fn64
            XtY += fn64.T @ y64
            y2 += float((y64 ** 2).sum())
            rows += fn64.shape[0]
    Wt = torch.linalg.solve(XtX + a.ridge * torch.eye(d, dtype=torch.float64), XtY)  # (in, out)
    W = Wt.T.float()
    fit = y2 - 2.0 * float((Wt * XtY).sum()) + float((Wt.T @ XtX * Wt.T).sum())
    print(f'aligned rows={rows} R2={1.0 - fit / y2:.4f} Wnorm={float(W.norm()):.4f} '
          f'Wmax={float(W.abs().max()):.4f} y_rms={float((y2 / max(rows, 1)) ** 0.5):.4f}', flush=True)
    with torch.no_grad():
        new.w_map.weight.copy_(W.to(dev))
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    save_model(new, a.out)
    back = load_model(a.out, DM).to(dev).eval()
    assert (back.map_mem.map_n, back.map_mem.hidden) == (new.map_mem.map_n, new.map_mem.hidden)
    assert float((back.w_map.weight.cpu() - W).abs().max()) < 1e-6
    print('saved', a.out, flush=True)


if __name__ == '__main__':
    main()

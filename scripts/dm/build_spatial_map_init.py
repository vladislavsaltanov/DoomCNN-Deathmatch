"""Install an offline-trained expanded SpatialMapMemory into a CorticalLoop checkpoint.

Keeps every other weight of --base (frozen trunk/S1, S2, heads), replaces map_mem with the
offline checkpoint (--map-init) and zero-initialises w_map, so at init the policy output is
bit-identical to --base (the map path multiplies by w_map=0). Saves the SpatialMapMemory config
in the checkpoint so load_model/net_from_state rebuild the expanded shapes.
Usage: build_spatial_map_init.py --base runs/dm/triloop_ppo/step_00204k.pt \
  --map-init runs/dm/spatial_memory32/last.pt --out runs/dm/triloop_204k_map32.pt
"""
import argparse
import os

import torch

from doomagent.dm.config import DM
from doomagent.dm.model import init_from, load_model, net_from_state, save_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='runs/dm/triloop_ppo/step_00204k.pt')
    ap.add_argument('--map-init', default='runs/dm/spatial_memory32/last.pt')
    ap.add_argument('--map-n', type=int, default=32)
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--cell', type=float, default=32.0)
    ap.add_argument('--vin-iters', type=int, default=8)
    ap.add_argument('--out', default='runs/dm/triloop_204k_map32.pt')
    a = ap.parse_args()

    base = load_model(a.base, DM)
    assert getattr(base, 'spatial_map_on', False), f'{a.base} has no spatial map'
    old = base.map_mem
    print(f'base {a.base}: map_n={old.map_n} hidden={old.hidden} cell={old.cell} vin={old.vin_iters}', flush=True)
    model = net_from_state(base.state_dict(), DM, spatial_meta=dict(
        map_n=a.map_n, hidden=a.hidden, cell=a.cell, vin_iters=a.vin_iters))
    init_from(model, base.state_dict())
    with torch.no_grad():
        model.w_map.weight.zero_()  # new map features are not in the old w_map basis
    mi = torch.load(a.map_init, map_location='cpu', weights_only=False)
    mm_sd = mi['state'] if isinstance(mi, dict) and 'state' in mi else mi
    model.map_mem.load_state_dict(mm_sd, strict=True)
    mm = model.map_mem
    print(f'expanded: map_n={mm.map_n} hidden={mm.hidden} cell={mm.cell} vin={mm.vin_iters} '
          f'params={sum(p.numel() for p in mm.parameters())} w_map_zero='
          f'{float(model.w_map.weight.abs().max())}', flush=True)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    save_model(model, a.out)
    back = load_model(a.out, DM)
    bmm = back.map_mem
    assert (bmm.map_n, bmm.hidden, bmm.cell, bmm.vin_iters) == (a.map_n, a.hidden, a.cell, a.vin_iters)
    assert back.w_map.weight.abs().max() == 0.0
    print('saved', a.out, flush=True)


if __name__ == '__main__':
    main()

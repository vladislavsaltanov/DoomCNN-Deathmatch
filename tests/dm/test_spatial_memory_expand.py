"""Expanded SpatialMapMemory (wider grid / hidden) integration checks."""
import torch

from doomagent.dm.config import DM
from doomagent.dm.corticalloop import CorticalLoop
from doomagent.dm.model import init_from, load_model, net_from_state, save_model


def test_spatial_map_expand_autodetect_and_roundtrip(tmp_path):
    torch.manual_seed(0)
    m = CorticalLoop(DM, loop_variant='triloop', spatial_map_on=True,
                     spatial_map_n=32, spatial_map_hidden=64, spatial_map_cell=32.0,
                     spatial_map_vin_iters=8)
    mm = m.map_mem
    assert (mm.map_n, mm.hidden, mm.vin_iters) == (32, 64, 8)
    assert len(mm.cell_rng) == 32 and mm.shift_valid.shape[-1] == 32
    m_infer = net_from_state(m.state_dict(), DM)
    assert (m_infer.map_mem.map_n, m_infer.map_mem.hidden) == (32, 64)
    p = tmp_path / 'expanded.pt'
    save_model(m, str(p))
    m2 = load_model(str(p), DM)
    assert (m2.map_mem.map_n, m2.map_mem.hidden, m2.map_mem.cell, m2.map_mem.vin_iters) == (32, 64, 32.0, 8)


def test_spatial_map_expanded_state_and_zero_w_map_parity():
    torch.manual_seed(0)
    old = CorticalLoop(DM, loop_variant='triloop', spatial_map_on=True).eval()
    new = CorticalLoop(DM, loop_variant='triloop', spatial_map_on=True, spatial_map_n=32,
                       spatial_map_hidden=64, spatial_map_vin_iters=8).eval()
    init_from(new, old.state_dict())
    assert new.w_map.weight.abs().max() == 0.0
    B, T = 1, 4
    z0 = torch.zeros(B, T, 96, 6, 8)
    m0 = torch.zeros(B, T, 32, 6, 8)
    prox = (torch.full((B, T, 16), 300.0), torch.zeros(B, T, 16))
    acts = torch.zeros(B, T, 4, dtype=torch.int64)
    with torch.no_grad():
        p_old, st_old, *_ = old.encode_s2_from_cache(z0, m0, prev_actions=acts, prox=prox)
        p_new, st_new, *_ = new.encode_s2_from_cache(z0, m0, prev_actions=acts, prox=prox)
    assert st_old.map_state.shape == (B, 32, 16, 16)
    assert st_new.map_state.shape == (B, 64, 32, 32)
    assert torch.equal(p_old, p_new)  # zero w_map: map expansion is inert at init

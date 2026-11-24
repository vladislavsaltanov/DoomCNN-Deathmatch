import json

import numpy as np
import pytest
import torch

from dmfiles import make_match
from doomagent.dm.augment import window_jitter, window_shift
from doomagent.dm.config import DM
from doomagent.dm.data import MatchSegments, mirror_batch
from doomagent.dm.model import DMNet, ego_loss, init_from, load_model, net_from_state, save_model
from doomagent.dm.spatial import EGO_OUT, EGO_VISITED, MAP_N, ego_horizons, ego_targets
from doomagent.dm.train import train


def shifted(img, dx, dy):
    # the picture moves by (-dx, -dy): out[y, x] = img[y + dy, x + dx], the border repeated
    H, W = img.shape[-2:]
    r = (torch.arange(H) + dy).clamp(0, H - 1)
    c = (torch.arange(W) + dx).clamp(0, W - 1)
    return img[..., r[:, None], c[None, :]]


def draws(seed, B, s):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(-s, s + 1, (B,), generator=g), torch.randint(-s, s + 1, (B,), generator=g)


def test_window_shift_zero_is_the_identity():
    x = torch.randint(0, 255, (2, 3, 4, 8, 10), dtype=torch.uint8)
    assert torch.equal(window_shift(x, 0), x)


@pytest.mark.parametrize('shape', [(5, 6, 4, 9, 13), (5, 7, 9, 13), (5, 4, 9, 13)])
def test_window_shift_moves_every_frame_of_a_window_by_the_same_amount(shape):
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, 255, shape, generator=g, dtype=torch.uint8)
    out = window_shift(x, 3, torch.Generator().manual_seed(7))
    dx, dy = draws(7, shape[0], 3)
    assert out.dtype == torch.uint8 and out.shape == x.shape
    for b in range(shape[0]):
        assert torch.equal(out[b], shifted(x[b], int(dx[b]), int(dy[b])))


def test_window_shift_differs_between_windows():
    img = torch.randint(0, 255, (1, 1, 9, 13), dtype=torch.uint8)
    out = window_shift(img.repeat(32, 1, 1, 1), 4, torch.Generator().manual_seed(1))
    assert len({out[b].numpy().tobytes() for b in range(32)}) > 5


def test_window_shift_keeps_a_motionless_window_motionless():
    img = torch.randint(0, 255, (3, 1, 1, 9, 13), dtype=torch.uint8)
    x = img.expand(3, 6, 4, 9, 13).contiguous()
    out = window_shift(x, 4)
    assert all(torch.equal(out[b, i, j], out[b, 0, 0]) for b in range(3) for i in range(6) for j in range(4))


def test_window_jitter_is_per_window_and_keeps_uint8():
    img = torch.randint(0, 255, (1, 1, 6, 8), dtype=torch.uint8)
    x = img.expand(8, 5, 6, 8).contiguous()
    assert torch.equal(window_jitter(x, 0.0), x)
    out = window_jitter(x, 0.1, torch.Generator().manual_seed(2))
    assert out.dtype == torch.uint8 and out.shape == x.shape
    assert all(torch.equal(out[b, i], out[b, 0]) for b in range(8) for i in range(5))
    assert len({out[b].numpy().tobytes() for b in range(8)}) > 1


def walk(n, angle=0.0, step=32.0):
    a = np.radians(angle)
    t = np.arange(n) * step
    return np.stack([t * np.cos(a), t * np.sin(a), np.full(n, angle)], 1)


def test_ego_horizons_stay_inside_the_window():
    assert ego_horizons(32, 8) == (24, 4, (8, 16, 24))
    assert ego_horizons(128, 32) == (96, 10, (16, 48, 96))
    with pytest.raises(ValueError):
        ego_horizons(16, 4)


def test_ego_visited_names_the_cells_walked_through_behind_the_player():
    t = ego_targets(walk(32), 32, 8)
    assert t['ego_visited'].shape == (32, EGO_VISITED) and t['ego_visited_ok'].tolist() == [i >= 4 for i in range(32)]
    cells = set(np.flatnonzero(t['ego_visited'][10]))
    assert cells == {r * MAP_N + 7 for r in range(11, 16)}
    assert not t['ego_visited'][:4].any()


def test_ego_path_is_where_the_player_was_k_steps_ago_and_only_inside_the_window():
    t = ego_targets(walk(32), 32, 8)
    assert t['ego_path'].shape == (32, 6) and t['ego_path_ok'].shape == (32, 3)
    assert t['ego_path_ok'][20].tolist() == [True, True, False] and t['ego_path_ok'][7].tolist() == [False] * 3
    assert np.allclose(t['ego_path'][20, :4], [-1.0, 0.0, -1.0, 0.0])
    assert t['ego_path'][7].tolist() == [0.0] * 6


def test_ego_targets_do_not_depend_on_where_or_how_the_player_faces():
    pose = walk(32, step=31.3) + np.stack([np.zeros(32), 3.1 * np.arange(32), np.zeros(32)], 1)  # off every cell border
    turned = np.stack([-pose[:, 1], pose[:, 0], pose[:, 2] + 90.0], 1) + [500.0, -300.0, 0.0]  # the same walk, rotated
    base, turned = ego_targets(pose, 32, 8), ego_targets(turned, 32, 8)
    for k in base:
        assert np.allclose(base[k], turned[k], atol=1e-6), k


def test_mirroring_a_world_matches_mirror_batch_on_the_targets():
    rng = np.random.default_rng(0)
    pose = np.cumsum(rng.normal(0, 20, (32, 3)), 0) + [100.0, 50.0, 10.0]
    flipped = pose * [1.0, -1.0, -1.0]
    a, b = ego_targets(pose, 32, 8), ego_targets(flipped, 32, 8)
    batch = dict(frames=torch.zeros(1, 32, 4, 2, 3, dtype=torch.uint8), action=torch.zeros(1, 32, 4, dtype=torch.long),
                 ego_visited=torch.from_numpy(a['ego_visited'])[None], ego_path=torch.from_numpy(a['ego_path'])[None])
    m = mirror_batch(batch)
    assert np.array_equal(m['ego_visited'][0].numpy(), b['ego_visited'])
    assert np.allclose(m['ego_path'][0].numpy(), b['ego_path'], atol=1e-5)


def test_match_segments_carry_the_ego_targets_only_when_asked(tmp_path):
    make_match(tmp_path, 0, T=70, first_at=(0, 30))
    files = sorted(str(p) for p in tmp_path.glob('*.npz'))
    plain = MatchSegments(files, 32, 8, compact=True)[0]
    assert not any(k.startswith('ego_') for k in plain)
    ds = MatchSegments(files, 32, 8, compact=True, ego=True)
    it = ds[0]
    assert it['ego_visited'].shape == (32, EGO_VISITED) and it['ego_path'].shape == (32, 6)
    ok = it['ego_visited_ok'].numpy()
    assert ok.tolist() == [i >= 4 and bool(it['valid'][i]) for i in range(32)]
    assert it['ego_path_ok'].shape == (32, 3) and not it['ego_path_ok'][:8].any()
    with pytest.raises(ValueError):
        MatchSegments(files, 16, 4, compact=True, ego=True)


def test_ego_head_shapes_detection_and_checkpoint_compatibility(tmp_path):
    torch.manual_seed(0)
    m = DMNet(DM, memory=True, ego=True).eval()
    f = torch.randint(0, 255, (1, 3, DM.stack, DM.height, DM.width), dtype=torch.uint8)
    v = torch.rand(1, 3, 22)
    _, _, out = m.forward_aux(f, v)
    assert out['ego_visited'].shape == (1, 3, EGO_VISITED) and out['ego_path'].shape == (1, 3, EGO_OUT - EGO_VISITED)
    assert m.forward_aux(f, v, aux=False)[2] is None
    save_model(m, tmp_path / 'e.pt')
    assert load_model(tmp_path / 'e.pt').ego_on
    old = DMNet(DM, memory=True).state_dict()
    assert not net_from_state(old).ego_on and not any(k.startswith('ego.') for k in old)
    init_from(DMNet(DM, memory=True, ego=True), old)
    with pytest.raises(RuntimeError):
        init_from(DMNet(DM, memory=True), m.state_dict())


def test_ego_loss_is_off_without_targets_and_small_on_the_right_ones():
    out = dict(ego_visited=torch.zeros(1, 32, EGO_VISITED), ego_path=torch.zeros(1, 32, 6))
    mask = torch.ones(1, 32, dtype=torch.bool)
    assert ego_loss(out, {}, mask) == (0.0, {})
    t = {k: torch.from_numpy(v)[None] for k, v in ego_targets(walk(32), 32, 8).items()}
    out = dict(ego_visited=(t['ego_visited'] * 2 - 1) * 20, ego_path=t['ego_path'].clone())
    loss, parts = ego_loss(out, t, mask)
    assert float(loss) < 1e-3 and parts['ego_visited_f1'] == 1.0 and parts['ego_path_err'] == 0.0
    bad, _ = ego_loss(dict(ego_visited=-out['ego_visited'], ego_path=-t['ego_path']), t, mask)
    assert float(bad) > 1.0


def test_train_with_shift_jitter_and_ego_targets_and_the_next_round_keeps_the_head(tmp_path):
    for s in range(3):
        make_match(tmp_path / 'd', s, T=70, first_at=(0, 30), aux=True, spatial=True)
    d, out = str(tmp_path / 'd'), str(tmp_path / 'e.pt')
    train('m1', [d], out, epochs=1, val=[], workers=0, batch_steps=64, aux_w=1.0, spatial_w=1.0, rnn_residual=True,
          memory_dropout=0.15, no_map_pose=True, aug_shift=4, aug_jitter=0.1, ego_w=1.0)
    log = json.load(open(out + '.log.json'))
    cfg = log['config']
    assert (cfg['aug_shift'], cfg['aug_jitter'], cfg['ego_w']) == (4, 0.1, 1.0)
    assert log['log'][-1]['train_ego'] > 0
    assert load_model(out).ego_on
    out2 = str(tmp_path / 'e2.pt')
    train('m1', [d], out2, epochs=1, val=[], workers=0, batch_steps=64, aux_w=1.0, spatial_w=1.0, init=out, ego_w=1.0)
    assert load_model(out2).ego_on
    with pytest.raises(RuntimeError):
        train('m1', [d], str(tmp_path / 'e3.pt'), epochs=1, val=[], workers=0, batch_steps=64, init=out)
    with pytest.raises(ValueError):
        train('m0', [d], str(tmp_path / 'e4.pt'), epochs=1, val=[], workers=0, ego_w=1.0)

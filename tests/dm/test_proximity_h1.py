"""H1 proximity tract contracts (TRILOOP plan §3 H1): raycast labels vs nav geometry,
encoder output shape, repeatability metric on perfect predictions."""
import numpy as np
import torch

from doomagent.dm.nav import NavGrid, walls_from_sectors
from doomagent.dm.proximity import (MAX_D, ProximityEncoder, bearing_offsets, bearing_pool_matrix,
                                    flip_sample, labels_for_episode, raycast_depths,
                                    raycast_depths_seg, repeatability_detail, repeatability_errors)

# square room 0..100, floor 0 ceil 128, no openings: every side is a wall
ROOM = [(0.0, 128.0, (
    (0.0, 0.0, 100.0, 0.0, True), (100.0, 0.0, 100.0, 100.0, True),
    (100.0, 100.0, 0.0, 100.0, True), (0.0, 100.0, 0.0, 0.0, True)))]


def test_flip_sample_mirrors_labels_exactly():
    # asymmetric fixture: room plus one extra wall block on the east side
    sectors = ROOM + [(0.0, 128.0, ((70.0, 40.0, 70.0, 60.0, True),))]
    walls = walls_from_sectors(sectors)
    pose = np.array([[50.0, 50.0, 10.0]])
    lab = labels_for_episode(pose, walls)[0]
    fr = np.arange(240 * 320, dtype=np.float32).reshape(240, 320)
    ffr, flab = flip_sample(fr, lab)
    assert np.array_equal(ffr, fr[:, ::-1])
    # mirrored world: x -> -x, heading -> 180-heading; labels must equal lab reversed
    mwalls = walls * np.array([-1.0, 1.0, -1.0, 1.0])
    mlab = labels_for_episode(np.array([[-50.0, 50.0, 170.0]]), mwalls)[0]
    assert np.allclose(flab, mlab, atol=1e-4)


def test_bearing_pool_geometry_aligned_and_flip_symmetric():
    W = bearing_pool_matrix()  # (16, 40) over conv columns (stride 8, width 320)
    assert W.shape == (16, 40)
    assert np.allclose(W.sum(axis=1), 1.0)
    cols = np.arange(40)
    for i, off in enumerate(bearing_offsets()):
        cx = float((W[i] * (cols * 8 + 4)).sum())  # centroid in image px
        ang = np.degrees(np.arctan2(160.0 - cx, 160.0))
        assert abs(ang - off) < 0.2, (i, ang, off)
    # no two bearings share a pooling row; flip augmentation stays exact
    assert len({tuple(np.round(r, 6)) for r in W}) == 16
    assert np.allclose(W[::-1], W[:, ::-1])


def test_bearing_offsets_span_fov_left_to_right():
    o = bearing_offsets()
    assert o.shape == (16,)
    assert np.allclose(np.diff(o), -5.625)  # image left = heading+ (teacher: left = angle+90)
    assert abs(o[0] + o[-1]) < 1e-9 and abs(o[0] - 42.1875) < 1e-9


def test_raycast_square_room_center():
    d = raycast_depths(walls_from_sectors(ROOM), 50.0, 50.0, 0.0)
    assert d.shape == (16,)
    # nearest-centre bearings at +-2.8125deg hit the east wall x=100
    assert abs(d[7] - 50.0 / np.cos(np.radians(2.8125))) < 0.5
    assert abs(d[8] - 50.0 / np.cos(np.radians(2.8125))) < 0.5
    # leftmost bearing +42.1875deg: east wall first (67.6 < 74.4 to north wall)
    assert abs(d[0] - 50.0 / np.cos(np.radians(42.1875))) < 0.5


def test_labels_agree_with_navgrid_wall_dist():
    nav = NavGrid(ROOM)
    pose = np.array([[30.0, 70.0, 40.0], [50.0, 50.0, 0.0], [80.0, 20.0, 200.0]], np.float64)
    lab = labels_for_episode(pose, nav.walls)
    for t, (x, y, a) in enumerate(pose):
        for i, off in enumerate(bearing_offsets()):
            assert abs(lab[t, i] - nav.wall_dist(x, y, a + off)) < 1e-6


def test_labels_cap_at_max_d():
    pose = np.array([[50.0, 50.0, 0.0]])
    lab = labels_for_episode(pose, np.zeros((0, 4)))
    assert np.allclose(lab, MAX_D)


def test_encoder_output_shape_and_positive_depth():
    enc = ProximityEncoder()
    out = enc(torch.zeros(2, 1, 240, 320))
    assert out['depth'].shape == (2, 16) and out['conf_logit'].shape == (2, 16)
    assert torch.all(out['depth'] > 0) and torch.all(out['depth'] <= MAX_D)


def test_seg_ids_match_wall_geometry():
    walls = walls_from_sectors(ROOM)
    d, seg = raycast_depths_seg(walls, 50.0, 50.0, 0.0)
    east = int(np.where((walls == [100.0, 0.0, 100.0, 100.0]).all(axis=1))[0][0])
    assert seg[7] == east and seg[8] == east  # centre bearings hit the east wall
    assert np.allclose(d, raycast_depths(walls, 50.0, 50.0, 0.0))
    d2, seg2 = raycast_depths_seg(np.zeros((0, 4)), 50.0, 50.0, 0.0)
    assert np.allclose(d2, MAX_D) and np.all(seg2 == -1)


def _room_walk():
    poses = np.array([[20.0 + 2 * t, 50.0, 90.0] for t in range(15)] +
                     [[48.0, 50.0 + 2 * t, 0.0] for t in range(15)], np.float64)
    first = np.zeros(len(poses), bool); first[0] = True
    return poses, first


def test_repeatability_detail_modes_and_segments():
    walls = walls_from_sectors(ROOM)
    poses, first = _room_walk()
    preds = labels_for_episode(poses, walls).astype(np.float64)
    segs = np.array([raycast_depths_seg(walls, x, y, a)[1] for x, y, a in poses])
    det = repeatability_detail(poses, first, preds, segs)
    assert len(det['err_interp']) == len(det['err_nearest']) == len(det['same_seg']) > 20
    assert np.median(det['err_interp']) < 0.5
    assert np.median(det['err_nearest']) < 32.0  # D1 floor estimator: below the bar
    assert det['same_seg'].mean() > 0.5  # most pairs in a square room see the same wall


def test_repeatability_zero_for_perfect_predictions():
    # walk a small L-shaped path in the room, preds = true labels
    nav = NavGrid(ROOM)
    poses = np.array([[20.0 + 2 * t, 50.0, 90.0] for t in range(15)] +
                     [[48.0, 50.0 + 2 * t, 0.0] for t in range(15)], np.float64)
    first = np.zeros(len(poses), bool); first[0] = True
    preds = labels_for_episode(poses, nav.walls).astype(np.float64)
    errs = repeatability_errors(poses, first, preds)
    assert len(errs) > 20
    assert np.median(errs) < 0.5  # interpolation of perfect preds ~ exact (bar is 32u)

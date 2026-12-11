"""H1 proximity tract contracts (TRILOOP plan §3 H1): raycast labels vs nav geometry,
encoder output shape, repeatability metric on perfect predictions."""
import numpy as np
import torch

from doomagent.dm.nav import NavGrid, walls_from_sectors
from doomagent.dm.proximity import (MAX_D, ProximityEncoder, bearing_offsets,
                                    labels_for_episode, raycast_depths,
                                    repeatability_errors)

# square room 0..100, floor 0 ceil 128, no openings: every side is a wall
ROOM = [(0.0, 128.0, (
    (0.0, 0.0, 100.0, 0.0, True), (100.0, 0.0, 100.0, 100.0, True),
    (100.0, 100.0, 0.0, 100.0, True), (0.0, 100.0, 0.0, 0.0, True)))]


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

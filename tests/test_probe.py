import numpy as np
import pytest

from sandbox.env.car import CarParams
from sandbox.env.room import load_room
from sandbox.probe import N_RAYS, front_points, labels, make_dataset, prepare

torch = pytest.importorskip("torch")


def test_labels_match_geometry():
    room, car = load_room("corridor"), CarParams()
    # corridor: facing +x mid-corridor, the side walls are ~0.7 m away and the view ahead is long
    y = labels(room, np.array([1.0, 0.8, 0.0, 0, 0]), car)
    assert y[N_RAYS // 2] > 1.0 and y[N_RAYS] == pytest.approx(0.5)  # 0.6 m to the walls, clipped at 0.5
    # nose 2 cm from the south wall while facing it: front clearance ~2 cm
    s = np.array([0.6, 0.35, -np.pi / 2, 0, 0])
    front_y = front_points(s, car)[:, 1].min()
    s[1] += 0.02 - front_y
    assert abs(labels(room, s, car)[N_RAYS] - 0.02) < 0.005


def test_dataset_and_model_shapes():
    from sandbox.probe import build_model

    X, Y = make_dataset(8, seed=0)
    assert X.shape == (8, 96, 160, 3) and Y.shape == (8, N_RAYS + 1)
    out = build_model()(torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255)
    assert out.shape == (8, N_RAYS + 1)
    assert prepare(np.zeros((2, 3, 480, 832, 3), np.uint8)).shape == (2, 3, 96, 160, 3)

"""NuRec client geometry (EXPERIMENTS #7): no renderer needed."""

import numpy as np
import pytest

pytest.importorskip("grpc_tools")
pytest.importorskip("scipy")

from sandbox.nurec.client import camera_mount, local_offset, matrix_to_pose, pinhole, pose_to_matrix  # noqa: E402


def test_pose_round_trip():
    T = local_offset(dx=3.0, dy=-1.5, dz=0.2, dyaw=0.7) @ camera_mount(2.8, 1.2, pitch=0.1)
    np.testing.assert_allclose(pose_to_matrix(matrix_to_pose(T)), T, atol=1e-6)


def test_camera_mount_is_a_forward_opencv_camera():
    T = camera_mount(2.8, 1.2)
    R = T[:3, :3]
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(R), 1.0)
    np.testing.assert_allclose(R[:, 2], [1, 0, 0])   # looks along the rig's +x (forward)
    np.testing.assert_allclose(R[:, 1], [0, 0, -1])  # image down = world down
    np.testing.assert_allclose(R[:, 0], [0, -1, 0])  # image right = the rig's right (-y)
    np.testing.assert_allclose(T[:3, 3], [2.8, 0, 1.2])
    assert camera_mount(2.8, 1.2, pitch=0.2)[2, 2] < 0  # pitched down: forward axis points below horizon


def test_local_offset_moves_left_and_turns_left():
    T = local_offset(dy=2.0, dyaw=np.radians(90))
    np.testing.assert_allclose(T[:3, 3], [0, 2, 0])
    np.testing.assert_allclose(T[:3, :3] @ [1, 0, 0], [0, 1, 0], atol=1e-12)


def test_pinhole_matches_the_cosmos_canvas():
    spec = pinhole(832, 480, 90.0)
    p = spec.opencv_pinhole_param
    assert (spec.resolution_w, spec.resolution_h) == (832, 480)
    assert np.isclose(p.focal_length_x, 416.0) and p.principal_point_x == 416.0

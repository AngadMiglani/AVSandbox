import numpy as np

from sandbox.env.camera import Camera
from sandbox.env.car import CarState
from sandbox.env.room import COLORS, Box, Circle, Room


def room_with(objects):
    return Room("t", (6.0, 4.0), [], list(objects), (1.0, 2.0, 0.0))


def center_col(img):
    return img[:, img.shape[1] // 2]


def dominant(rgb):
    """Which palette color a shaded pixel came from (shading only scales brightness)."""
    rgb = np.asarray(rgb, float)
    best, best_err = None, 1e9
    for name, c in COLORS.items():
        c = np.asarray(c, float)
        k = rgb @ c / (c @ c)
        err = np.linalg.norm(rgb - k * c)
        if err < best_err:
            best, best_err = name, err
    return best


def test_facing_wall_depth_and_symmetry():
    cam = Camera(room_with([]))
    img, depth = cam.render(CarState(1.0, 2.0, 0.0), return_depth=True)
    h, w = depth.shape
    expected = 6.0 - (1.0 + cam.p.mount_forward)
    assert abs(depth[h // 2, w // 2] - expected) < 0.02
    assert dominant(img[h // 2, w // 2]) == "wall"
    # wall span is symmetric around the vertical center line
    wall_rows = np.isfinite(depth[:, w // 2])
    assert wall_rows.sum() > 0
    np.testing.assert_array_equal(np.isfinite(depth[:, 5]), np.isfinite(depth[:, w - 6]))


def test_object_ahead_occludes_wall():
    cam = Camera(room_with([Circle("red_backpack", (2.5, 2.0), 0.2, "red", 0.35)]))
    img, depth = cam.render(CarState(1.0, 2.0, 0.0), return_depth=True)
    h, w = depth.shape
    col = center_col(img)
    assert dominant(col[h // 2 + 2]) == "red"
    assert abs(depth[h // 2 + 2, w // 2] - (2.5 - 0.2 - 1.28)) < 0.02
    # near backpack (1 m) projects taller than the far wall (4.7 m), so above it is ceiling
    top = cam.p.focal * (cam.p.mount_height - 0.35) / 1.02
    assert dominant(col[int(h / 2 + top) + 2]) == "red"
    assert not np.isfinite(depth[int(h / 2 + top) - 3, w // 2])
    # beside the backpack the wall is visible just above the horizon
    assert dominant(img[h // 2 - 4, 10]) == "wall"


def test_left_right_and_painter_order():
    # blue box to the left (higher y), green box to the right; red circle in front of a far box
    cam = Camera(room_with([
        Box("blue_box", (3.0, 3.2), (0.4, 0.4), color="blue"),
        Box("green_box", (3.0, 0.8), (0.4, 0.4), color="green"),
        Circle("near", (2.2, 2.0), 0.15, "red", 0.4),
        Box("far", (4.0, 2.0), (0.4, 0.8), color="yellow", height=0.3),
    ]))
    img = cam.render(CarState(1.0, 2.0, 0.0))
    h, w, _ = img.shape
    left = [dominant(p) for p in img[h // 2 + 3, : w // 2]]
    right = [dominant(p) for p in img[h // 2 + 3, w // 2:]]
    assert "blue" in left and "blue" not in right
    assert "green" in right and "green" not in left
    assert dominant(img[h // 2 + 3, w // 2]) == "red"


def test_render_shape_dtype():
    cam = Camera(room_with([]))
    img = cam.render(CarState(1.0, 2.0, 1.0))
    assert img.shape == (96, 160, 3) and img.dtype == np.uint8

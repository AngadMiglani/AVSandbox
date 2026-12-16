"""EgoWalk: 50 h of real walking video with camera poses and (for some recordings) depth. MIT licence. (EXPERIMENTS #22)

Real people, parks, malls, corridors, metro and parking garages, filmed at ~1.3 m height by somebody walking. Layout
under ROOT (see /usr/xtmp/$USER/egowalk on the cluster):
    video/rgb/<rec>__rgb.mp4     960x600, 5 frames a second (the file's own metadata says 100)
    video/depth/<rec>__depth.mkv lossless uint16 millimetres, 0 = no reading, same frames as the RGB
    data/<rec>.parquet           one row per frame: camera position and quaternion (z up; camera axes x forward, y left, z up)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

FPS = 5
K = np.array([367.5, 367.5, 483.3, 298.6])          # fx, fy, cx, cy of the 960x600 frames
# What Cosmos sees: the middle 554 rows, scaled to 832x480 (the same 1.733 aspect ratio).
CROP_TOP, CROP_H, SCALE = 23, 554, 832 / 960
K_COSMOS = np.array([K[0] * SCALE, K[1] * SCALE, K[2] * SCALE, (K[3] - CROP_TOP) * SCALE])
# Whole recording days kept for testing only, so that neither the place nor the people were seen in training.
HELDOUT_DAYS = ("2024_07_13", "2024_07_15", "2024_08_20", "2024_10_25", "2024_11_26", "2024_12_03", "2024_12_27", "2025_01_04")


class Recording:
    def __init__(self, root: str | Path, name: str):
        self.root, self.name = Path(root), name
        self.rgb_path = self.root / "video/rgb" / f"{name}__rgb.mp4"
        self.depth_path = self.root / "video/depth" / f"{name}__depth.mkv"
        self._poses = None

    @property
    def poses(self) -> np.ndarray:
        """(T, 4, 4) camera-to-world, OpenCV camera axes (x right, y down, z forward), meters. NaN where odometry failed."""
        if self._poses is None:
            import pandas as pd
            from scipy.spatial.transform import Rotation

            d = pd.read_parquet(self.root / "data" / f"{self.name}.parquet")
            p = d[["cart_x", "cart_y", "cart_z"]].to_numpy(float)
            q = d[["quat_x", "quat_y", "quat_z", "quat_w"]].to_numpy(float)
            ok = ~(np.isnan(p).any(1) | np.isnan(q).any(1))
            T = np.full((len(d), 4, 4), np.nan)
            R = Rotation.from_quat(q[ok]).as_matrix()            # columns: forward, left, up in the world
            T[ok] = np.eye(4)
            T[ok, :3, :3] = np.stack([-R[..., 1], -R[..., 2], R[..., 0]], -1)
            T[ok, :3, 3] = p[ok]
            self._poses = T
        return self._poses

    def good_poses(self, a: int, b: int, max_step: float = 0.8) -> bool:
        """Frames a..b-1 all have a pose and no jump (the odometry sometimes restarts at zero)."""
        T = self.poses[a:b]
        return len(T) == b - a and not np.isnan(T).any() and \
            float(np.linalg.norm(np.diff(T[:, :3, 3], axis=0), axis=1).max(initial=0)) < max_step

    def frames(self, start: int = 0, stop: int | None = None, kind: str = "rgb"):
        """Yield (index, frame) for start <= index < stop; RGB (600, 960, 3) uint8 or depth (600, 960) in meters, 0 = none."""
        import av

        path = self.rgb_path if kind == "rgb" else self.depth_path
        with av.open(str(path)) as c:
            s = c.streams.video[0]
            s.thread_type = "AUTO"
            step = float(1 / s.average_rate / s.time_base)
            if start > 60:
                c.seek(int((start - 5) * step), stream=s, backward=True)
            for f in c.decode(s):
                i = int(round(f.pts / step))
                if i < start:
                    continue
                if stop is not None and i >= stop:
                    return
                yield i, f.to_ndarray(format="rgb24") if kind == "rgb" else f.to_ndarray().astype(np.float32) / 1000


def recordings(root: str | Path, depth: bool = False) -> list[Recording]:
    kind = "depth/*__depth.mkv" if depth else "rgb/*__rgb.mp4"
    return [Recording(root, f.name.split("__depth")[0].split("__rgb")[0])
            for f in sorted((Path(root) / "video").glob(kind))]


def to_cosmos(frame: np.ndarray) -> np.ndarray:
    """(600, 960, 3) -> (480, 832, 3), see K_COSMOS."""
    from PIL import Image

    return np.asarray(Image.fromarray(frame[CROP_TOP:CROP_TOP + CROP_H]).resize((832, 480), Image.LANCZOS))


def project(T_wc: np.ndarray, points: np.ndarray, k: np.ndarray = K) -> tuple[np.ndarray, np.ndarray]:
    """World points (..., 3) -> pixels (..., 2) and depth (...) in the camera with pose T_wc."""
    c = (points - T_wc[:3, 3]) @ T_wc[:3, :3]
    z = c[..., 2]
    zs = np.where(np.abs(z) < 1e-6, 1e-6, z)
    return np.stack([k[0] * c[..., 0] / zs + k[2], k[1] * c[..., 1] / zs + k[3]], -1), z


def unproject(T_wc: np.ndarray, uv: np.ndarray, z: np.ndarray, k: np.ndarray = K) -> np.ndarray:
    c = np.stack([(uv[..., 0] - k[2]) / k[0] * z, (uv[..., 1] - k[3]) / k[1] * z, z], -1)
    return c @ T_wc[:3, :3].T + T_wc[:3, 3]

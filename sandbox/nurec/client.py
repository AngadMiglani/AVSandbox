"""Client for NVIDIA's NuRec renderer (NRE `serve-grpc`): real reconstructed scenes, any camera pose.

EXPERIMENTS #7, docs/NUREC.md. The renderer runs in NVIDIA's container (scripts/slurm/nurec_render_test.sbatch);
this module talks to it over gRPC with AlpaSim's protocol files (sandbox/nurec/proto/).

Frames and conventions (same as AlpaSim):
  - Poses are rigid transforms "child -> parent" as 4x4 matrices: p_parent = R @ p_child + t.
  - The scene's ego trajectory gives rig_to_world poses; the rig frame is x forward, y left, z up.
  - Each camera has a camera_to_rig mount (AlpaSim calls it `rig_to_camera`), and the render pose is
    rig_to_world @ camera_to_rig. Camera axes are OpenCV (x right, y down, z forward); our own
    pinhole mount (`camera_mount`) uses that assumption, checked by rendering (docs/NUREC.md).
"""

from __future__ import annotations

import importlib
import io
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROTO_DIR = Path(__file__).parent / "proto"


def _protos():
    """Compile the protos once into a temp folder and import them."""
    out = Path(tempfile.gettempdir()) / f"avsandbox_nurec_pb_{hash(str(PROTO_DIR)) & 0xFFFF:04x}"
    if not (out / "alpasim_grpc" / "v0" / "sensorsim_pb2_grpc.py").exists():
        import grpc_tools
        from grpc_tools import protoc

        out.mkdir(parents=True, exist_ok=True)
        include = Path(grpc_tools.__file__).parent / "_proto"
        for name in ["common", "sensorsim"]:
            rc = protoc.main(["protoc", f"-I{PROTO_DIR}", f"-I{include}", f"--python_out={out}",
                              f"--grpc_python_out={out}", f"alpasim_grpc/v0/{name}.proto"])
            if rc:
                raise RuntimeError(f"protoc failed on {name}.proto")
    if str(out) not in sys.path:
        sys.path.insert(0, str(out))
    common = importlib.import_module("alpasim_grpc.v0.common_pb2")
    sensorsim = importlib.import_module("alpasim_grpc.v0.sensorsim_pb2")
    stubs = importlib.import_module("alpasim_grpc.v0.sensorsim_pb2_grpc")
    return common, sensorsim, stubs


# ---------- pose helpers ----------

def pose_to_matrix(pose) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    q = pose.quat
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    T[:3, 3] = [pose.vec.x, pose.vec.y, pose.vec.z]
    return T


def matrix_to_pose(T: np.ndarray):
    from scipy.spatial.transform import Rotation

    common, _, _ = _protos()
    x, y, z, w = Rotation.from_matrix(T[:3, :3]).as_quat()
    return common.Pose(vec=common.Vec3(x=T[0, 3], y=T[1, 3], z=T[2, 3]), quat=common.Quat(w=w, x=x, y=y, z=z))


def local_offset(dx: float = 0.0, dy: float = 0.0, dz: float = 0.0, dyaw: float = 0.0) -> np.ndarray:
    """A transform in the rig frame (x forward, y left, z up): right-multiply a rig pose by it."""
    c, s = np.cos(dyaw), np.sin(dyaw)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = [dx, dy, dz]
    return T


def camera_mount(forward: float, height: float, left: float = 0.0, pitch: float = 0.0) -> np.ndarray:
    """camera_to_rig for a forward-looking OpenCV camera (x right, y down, z forward); +pitch looks down."""
    c, s = np.cos(pitch), np.sin(pitch)
    fwd = np.array([c, 0.0, -s])
    down = np.array([-s, 0.0, -c])
    right = np.cross(down, fwd)  # (0, -1, 0): the rig's -y
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = right, down, fwd
    T[:3, 3] = [forward, left, height]
    return T


# ---------- renderer client ----------

@dataclass
class SceneCamera:
    logical_id: str
    spec: object  # sensorsim.CameraSpec
    camera_to_rig: np.ndarray
    width: int
    height: int


def pinhole(width: int = 832, height: int = 480, hfov_deg: float = 90.0,
            logical_id: str = "camera_front_wide_120fov"):
    """A distortion-free pinhole CameraSpec (default: the Cosmos 480p canvas with the sandbox's 90° view).

    NRE only knows the scene's own cameras by name (others fail with NOT_FOUND), so a custom camera reuses
    one of their `logical_id`s (picks that camera's appearance) with its own intrinsics and resolution,
    like AlpaSim's camera overrides."""
    _, sensorsim, _ = _protos()
    f = (width / 2) / np.tan(np.radians(hfov_deg) / 2)
    return sensorsim.CameraSpec(
        opencv_pinhole_param=sensorsim.OpenCVPinholeCameraParam(
            principal_point_x=width / 2, principal_point_y=height / 2, focal_length_x=f, focal_length_y=f,
            radial_coeffs=[0.0] * 6, tangential_coeffs=[0.0] * 2, thin_prism_coeffs=[0.0] * 4),
        logical_id=logical_id, resolution_h=height, resolution_w=width,
        shutter_type=sensorsim.ShutterType.GLOBAL)


class NurecRenderer:
    def __init__(self, address: str = "localhost:50300", timeout_s: float = 120.0):
        import grpc

        self.common, self.ss, stubs = _protos()
        opts = [("grpc.max_receive_message_length", 256 * 2**20), ("grpc.max_send_message_length", 64 * 2**20)]
        self.channel = grpc.insecure_channel(address, options=opts)
        self.stub = stubs.SensorsimServiceStub(self.channel)
        self.timeout_s = timeout_s
        self.last_seconds = 0.0

    def wait_ready(self, timeout_s: float = 900.0):
        import grpc

        grpc.channel_ready_future(self.channel).result(timeout=timeout_s)

    def version(self) -> str:
        v = self.stub.get_version(self.common.Empty(), timeout=self.timeout_s)
        return f"{v.version_id} ({v.git_hash})"

    def scenes(self) -> list[str]:
        return list(self.stub.get_available_scenes(self.common.Empty(), timeout=self.timeout_s).scene_ids)

    def cameras(self, scene: str) -> list[SceneCamera]:
        ret = self.stub.get_available_cameras(self.ss.AvailableCamerasRequest(scene_id=scene), timeout=self.timeout_s)
        return [SceneCamera(c.logical_id, c.intrinsics, pose_to_matrix(c.rig_to_camera),
                            c.intrinsics.resolution_w, c.intrinsics.resolution_h) for c in ret.available_cameras]

    def trajectories(self, scene: str) -> list[tuple[np.ndarray, np.ndarray]]:
        """[(timestamps_us (N,), rig_to_world (N, 4, 4))]; the first is the ego's recorded drive."""
        ret = self.stub.get_available_trajectories(self.ss.AvailableTrajectoriesRequest(scene_id=scene),
                                                   timeout=self.timeout_s)
        out = []
        for t in ret.available_trajectories:
            ts = np.array([p.timestamp_us for p in t.trajectory.poses], dtype=np.int64)
            out.append((ts, np.stack([pose_to_matrix(p.pose) for p in t.trajectory.poses])))
        return out

    def render(self, scene: str, camera_to_world: np.ndarray, spec, t_us: int, t_end_us: int | None = None,
               camera_to_world_end: np.ndarray | None = None, jpeg: bool = False) -> np.ndarray:
        """One RGB frame (H, W, 3) uint8 from `camera_to_world` (end pose = start pose unless given)."""
        from PIL import Image

        end = camera_to_world if camera_to_world_end is None else camera_to_world_end
        req = self.ss.RGBRenderRequest(
            scene_id=scene, resolution_h=spec.resolution_h, resolution_w=spec.resolution_w, camera_intrinsics=spec,
            # NRE takes [start, end); an instant t is [t, t + 1)
            frame_start_us=int(t_us), frame_end_us=int(t_us + 1 if t_end_us is None else t_end_us),
            sensor_pose=self.ss.PosePair(start_pose=matrix_to_pose(camera_to_world), end_pose=matrix_to_pose(end)),
            image_format=self.ss.ImageFormat.JPEG if jpeg else self.ss.ImageFormat.PNG, image_quality=95.0,
            insert_ego_mask=False)
        t0 = time.perf_counter()
        ret = self.stub.render_rgb(req, timeout=self.timeout_s)
        self.last_seconds = time.perf_counter() - t0
        return np.asarray(Image.open(io.BytesIO(ret.image_bytes)).convert("RGB"))

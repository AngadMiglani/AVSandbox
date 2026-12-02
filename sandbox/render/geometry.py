"""Pure-Python geometry for the 3D renders (docs/RENDER.md): no Blender import, so it is unit-tested.

Frames: Blender's world = the sim's world lifted to 3D, meters, x right, y up (sim) -> Blender x, y on the floor,
z up. The car's local frame matches the sim's state reference: origin at the rear-axle center on the floor,
+x forward, +y left, z up. A sim state (x, y, heading) is the car object at (x, y, 0) rotated `heading` about z.

The sim has no track width or wheel radius (the physics is a bicycle model), so RenderDims adds render-only
values chosen to stay inside the collision rectangle (outer wheel faces at +-width/2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sandbox.env.car import CarParams


@dataclass(frozen=True)
class RenderDims:
    wheelbase: float = 0.26
    length: float = 0.40
    width: float = 0.20
    rear_overhang: float = 0.07
    max_steer: float = 0.5
    camera_forward: float = 0.28  # sandbox.env.camera.CameraParams.mount_forward
    camera_height: float = 0.12  # ... .mount_height
    # render-only (not in the physics)
    wheel_radius: float = 0.05
    wheel_width: float = 0.04
    track: float = 0.16  # wheel center to wheel center; outer faces at track/2 + wheel_width/2 = width/2

    @classmethod
    def from_car(cls, car: CarParams | None = None, **render_only) -> "RenderDims":
        car = car or CarParams()
        return cls(wheelbase=car.wheelbase, length=car.length, width=car.width, rear_overhang=car.rear_overhang,
                   max_steer=car.max_steer, **render_only)

    @property
    def front_x(self) -> float:
        """Front bumper, ahead of the rear axle."""
        return self.length - self.rear_overhang

    @property
    def rear_x(self) -> float:
        return -self.rear_overhang


def wheel_centers(d: RenderDims) -> dict[str, tuple[float, float, float]]:
    """Wheel centers in the car frame (rear axle at the origin, z up)."""
    y, r = d.track / 2, d.wheel_radius
    return {"front_left": (d.wheelbase, y, r), "front_right": (d.wheelbase, -y, r),
            "rear_left": (0.0, y, r), "rear_right": (0.0, -y, r)}


def state_to_pose(x, y, heading) -> tuple[np.ndarray, np.ndarray]:
    """Sim state(s) -> Blender location (..., 3) and Euler XYZ rotation (..., 3) of the car's root object."""
    x, y, heading = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(heading, float))
    zero = np.zeros_like(x)
    return np.stack([x, y, zero], -1), np.stack([zero, zero, heading], -1)


def car_to_world(local_xyz, x, y, heading) -> np.ndarray:
    """A point given in the car frame -> world coordinates for the car at (x, y, heading)."""
    p = np.asarray(local_xyz, float)
    c, s = np.cos(heading), np.sin(heading)
    return np.array([x + c * p[0] - s * p[1], y + s * p[0] + c * p[1], p[2]])


def wheel_spin(speed: np.ndarray, dt: float, radius: float) -> np.ndarray:
    """Wheel rotation angle (rad) at each logged step: distance rolled / radius, starting at 0.

    Positive = rolling forward. In Blender the wheel spins about the car's +y axis by this angle (a wheel
    rolling toward +x turns about +y: its top moves forward).
    """
    v = np.nan_to_num(np.asarray(speed, float))
    return np.concatenate([[0.0], np.cumsum(v[:-1] * dt)]) / radius

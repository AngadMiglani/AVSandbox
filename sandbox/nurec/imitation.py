"""EXPERIMENTS #8: teach the virtual RC car to drive a real NuRec street by imitation + recovery views.

The idea (NVIDIA's PilotNet, 2016): a car that only ever saw the recorded drive never sees itself drifting
off the path, so once it drifts a little it has no idea how to come back, and small errors compound.
NuRec can render the camera *off* the recorded path, so we can show the network "here's what it looks like
when you're 1 m left and turned 10° right, and here's the steering that brings you back".

Pipeline (each step is a function below; the user writes the TODO parts, with tests in tests/test_imitation.py):
  1. Teacher: pure-pursuit steering toward the recorded path from any pose.        <- you, step 1
  2. Dataset: sample poses near the path (lateral shift, heading error), render the camera there with NuRec,
     label each image with the teacher's steering.                                  <- you, step 2
  3. Student: a small CNN, camera image -> steering in [-1, 1]; train it.           <- you, step 3
  4. Closed loop: the car drives the scene with only the student's steering (RC-car bicycle model at x10,
     re-rendered every step); measure how far it drifts from the path.              <- together
  Ablation: the same student trained without recovery views (on-path images only) should drift more.

Units: everything is in *scene* meters. The RC car at x10 scale: wheelbase 0.26 m -> 2.6 m, its usual
0.5 m/s -> 5 m/s (the recorded drive averages 5.4 m/s), same steering angles. Poses: (x, y, heading)
with heading in radians CCW from +x, on the ground plane of the scene's local frame.
"""

from __future__ import annotations

import numpy as np

WHEELBASE = 2.6  # m: the RC car's 0.26 m at x10
MAX_STEER = 0.5  # rad: same as CarParams.max_steer (angles don't scale)
LOOKAHEAD = 6.0  # m: ~1.1 s ahead at the recorded 5.4 m/s


def wrap_angle(a):
    """Angle(s) to (-pi, pi]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def path_xy_heading(rig_to_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recorded rig poses (N, 4, 4) -> path points (N, 2) and headings (N,) on the ground plane."""
    xy = rig_to_world[:, :2, 3]
    fwd = rig_to_world[:, :3, 0]  # the rig's x axis = forward
    return xy, np.arctan2(fwd[:, 1], fwd[:, 0])


def lateral_error(x: float, y: float, path_xy: np.ndarray) -> float:
    """Signed distance (m) from (x, y) to the path, + = left of the direction of travel.

    TODO (you, step 1a). Hints:
      - find the closest path point i (np.argmin over squared distances is fine; the path has ~200 points
        ~0.5 m apart, so the error from using points instead of segments is small);
      - the path direction there is path_xy[i + 1] - path_xy[i] (use i - 1 -> i at the last point);
      - the sign comes from the 2D cross product of that direction with (x, y) - path_xy[i]:
        cross(a, b) = a_x * b_y - a_y * b_x  is > 0 when b is to the left of a.
    """
    raise NotImplementedError("step 1a: lateral_error")


def pure_pursuit_steer(x: float, y: float, heading: float, path_xy: np.ndarray,
                       lookahead: float = LOOKAHEAD, wheelbase: float = WHEELBASE,
                       max_steer: float = MAX_STEER) -> float:
    """The teacher: steering command in [-1, 1] (+ = left) that drives the car back onto the path.

    Pure pursuit: aim at the point on the path `lookahead` meters ahead and steer along the circle arc
    through it.

    TODO (you, step 1b). Steps:
      1. closest path index i to (x, y);
      2. walk forward along the path from i until you've covered `lookahead` meters (cumulative segment
         lengths); that point is the target (use the last path point if the path ends first);
      3. alpha = angle of (target - car) minus the car's heading, wrapped to (-pi, pi]
         (alpha > 0 means the target is to the left);
      4. curvature of the arc through the target: kappa = 2 * sin(alpha) / (distance to the target);
      5. bicycle model: steering angle delta = arctan(wheelbase * kappa);
      6. command = clip(delta / max_steer, -1, 1).
    """
    raise NotImplementedError("step 1b: pure_pursuit_steer")

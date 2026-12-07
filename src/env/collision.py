"""
Vectorised Collision Detection (Point-to-Segment)
==================================================
Exact geometric collision check — independent of LiDAR rays, so the robot
can never "phase through" a wall via sensor blind spots.

SegmentSet giữ phần chỉ phụ thuộc bản đồ của phép khoảng cách điểm – đoạn (A, B - A, |B - A|^2 đã
kẹp), để RobotNavEnv tính một lần cho mỗi bản đồ thay vì mỗi bước. check_collision,
min_obstacle_distance và _point_to_segments_dist dựng nó tại chỗ: mọi đường dùng chung một chuỗi
phép (SegmentSet.dists), nên kết quả trùng từng bit.

Reference
---------
- brainstorm/01_env/gymnasium_api.md §3.1 (Decision #6)
"""

from __future__ import annotations

import numpy as np

from src.env.kinematics import ROBOT_RADIUS


class SegmentSet:
    """Các đoạn vật cản của một bản đồ cùng phần chỉ phụ thuộc bản đồ của phép khoảng cách điểm – đoạn.

    segments : array-like, shape (M, 2, 2); bản đồ rỗng có thể là mảng shape (0,).
    """

    __slots__ = ("A", "AB", "AB_sq")

    def __init__(self, segments):
        segs = np.asarray(segments).reshape(-1, 2, 2)
        self.A = segs[:, 0, :]                                    # (M, 2)
        self.AB = segs[:, 1, :] - self.A                          # (M, 2)
        # avoid /0 for degenerate segments
        self.AB_sq = np.maximum(np.sum(self.AB ** 2, axis=1), 1e-12)   # (M,)

    def dists(self, p: np.ndarray) -> np.ndarray:
        """Khoảng cách (M,) từ điểm p, shape (2,), tới từng đoạn."""
        t = np.sum((p - self.A) * self.AB, axis=1) / self.AB_sq  # (M,)
        t = np.clip(t, 0.0, 1.0)[:, np.newaxis]                   # (M, 1)
        closest = self.A + t * self.AB                            # (M, 2)
        return np.linalg.norm(p - closest, axis=1)

    def collides(self, p: np.ndarray, radius: float) -> bool:
        """True nếu đĩa tâm p bán kính radius chạm đoạn nào (= check_collision(p, segments, radius))."""
        return self.AB_sq.size > 0 and bool(np.any(self.dists(p) <= radius))


def check_collision(
    robot_pos: np.ndarray,
    segments: np.ndarray,
    robot_radius: float = ROBOT_RADIUS,
) -> bool:
    """Return True if the robot body overlaps any segment.

    Parameters
    ----------
    robot_pos : ndarray, shape (2,)
    segments  : ndarray, shape (M, 2, 2)
    robot_radius : float

    Returns
    -------
    collided : bool
    """
    return SegmentSet(segments).collides(robot_pos, robot_radius)


def min_obstacle_distance(
    robot_pos: np.ndarray,
    segments: np.ndarray,
) -> float:
    """Shortest distance from robot centre to any obstacle edge.

    Useful for safety margin metrics (Obstacle Clearance / OC).
    """
    if segments.shape[0] == 0:
        return float("inf")
    return float(np.min(_point_to_segments_dist(robot_pos, segments)))


# ------------------------------------------------------------------ #
#  Internal vectorised distance computation                            #
# ------------------------------------------------------------------ #

def _point_to_segments_dist(
    p: np.ndarray,
    segments: np.ndarray,
) -> np.ndarray:
    """Compute distance from point *p* to each segment (chuỗi phép của SegmentSet.dists).

    Parameters
    ----------
    p : ndarray, shape (2,)
    segments : ndarray, shape (M, 2, 2)

    Returns
    -------
    dists : ndarray, shape (M,)
    """
    return SegmentSet(segments).dists(p)

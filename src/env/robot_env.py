"""
RobotNavEnv — Gymnasium Environment for 2-D Robot Navigation
==============================================================
A differential-drive robot must navigate from *start* to *goal*
inside a 10 m × 10 m arena cluttered with static obstacles,
using only 12 local LiDAR rays and relative goal bearing.

Observation space (15-D continuous)
-----------------------------------
  0–11 : proximity indices  (0 = safe, 1 = contact)
  12   : normalised distance to goal  ρ ∈ [0, 1]
  13   : sin(φ)  — heading-to-goal angle
  14   : cos(φ)  — heading-to-goal angle

Số hướng N (NEAT_LIDAR_N, mặc định 12) và kiểu cảm biến (NEAT_LIDAR_MODE: tia điểm "rays"
mặc định, hoặc hình quạt "sector") đọc trong src/env/kinematics.py.
Quan sát có N + 3 chiều: 0..N-1 độ gần, N: ρ, N+1: sin(φ), N+2: cos(φ).

Action space (2-D continuous)
------------------------------
  [oL, oR] ∈ [-1, 1]²  →  left / right wheel commands

Episode termination
-------------------
  terminated = collision  OR  goal reached
  truncated  = step_count ≥ MAX_STEPS

Reference
---------
- brainstorm/01_env/gymnasium_api.md  (Decisions #6, #7)
- brainstorm/01_env/ray_casting.md    (Decisions #1–#3)
- brainstorm/02_neat/fitness_design.md (Decisions #8, #9)

Robot Waffle (NEAT_ROBOT=waffle, src/env/kinematics.py)
-------------------------------------------------------
Hành động [o1, o2] là lệnh (tốc độ tiến, tốc độ quay) thay cho hai bánh; động học là
kinematics.waffle_step (cùng hàm với đường theo lô, gọi với lô 1 lượt). Va chạm và gốc LiDAR
ở tâm thân (body_center(): lùi BODY_OFFSET sau tâm quay theo hướng thân), đĩa va chạm bán kính
COLL_RADIUS. Đích, quỹ đạo, độ dài đường đi và phần đuôi quan sát (rho, sin phi, cos phi) tính
từ tâm quay như robot cũ. Robot cũ giữ nguyên từng dòng mã.

Waffle bản 2 (NEAT_WAFFLE_V2=1, src/env/kinematics.py): va chạm = đĩa pha thô (COLL_RADIUS = 0,2078 m ở tâm
thân) rồi, chỉ khi đĩa chạm, thân chữ nhật thật (kinematics.waffle_body_hits, cùng hàm với đường theo lô);
quan sát thêm (v / 0,26; w / 1,82) thật của bước trước (0 lúc reset); info có "near_steps" (số bước suýt chạm
1..T, kinematics.waffle_near_miss trên độ gần LiDAR của quan sát bước đó) và "idle_steps" (số bước 1..T có |v thật|
< 0,02 m/s, kinematics.waffle_idle, cho phạt NEAT_V2_IDLE). Tắt cờ thì không đổi gì.
"""

from __future__ import annotations

from typing import Any, Optional

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from src.env.kinematics import (
    ROBOT_RADIUS, WHEEL_BASE, V_MAX, DT, MAX_STEPS,
    GOAL_RADIUS, LIDAR_MAX_RANGE, LIDAR_NUM_RAYS, LIDAR_MODE,
    ARENA_DIAGONAL, step_kinematics, is_spinning,
    ROBOT, SECTOR_LAYOUT, COLL_RADIUS, BODY_OFFSET, waffle_step,
    OBS_DIM, WAFFLE_V2, waffle_step_vw, waffle_vw_obs, waffle_near_miss, waffle_body_hits, waffle_idle,
)
from src.env.lidar import FastLiDAR2D
from src.env.collision import check_collision
from src.env.renderer import Renderer


class RobotNavEnv(gym.Env):
    """2-D differential-drive robot navigation environment."""

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 30,
    }

    def __init__(
        self,
        map_data: dict,
        render_mode: Optional[str] = None,
        geodesic=None,
    ):
        """
        geodesic : GeodesicField, optional
            Trường khoảng cách theo đường đi thật (src.env.geodesic). Khi có, info cuối
            lượt chứa thêm "g0" và "g_min" để đo tiến độ theo đường đi (sửa L26).
        """
        super().__init__()

        # ── Map data ──────────────────────────────────────────────────
        self.map_data = map_data
        self.segments: np.ndarray = np.array(
            map_data["segments"], dtype=np.float64
        )
        self.start_pos: np.ndarray = np.array(
            map_data["start"], dtype=np.float64
        )
        self.goal_pos: np.ndarray = np.array(
            map_data["goal"], dtype=np.float64
        )
        # Hướng xuất phát của bản đồ (BARN đặt pi/2, quay mặt về đích); mặc định 0 như cũ
        self.start_heading: float = float(map_data.get("start_heading", 0.0))
        self._geo = geodesic
        self.g0: float | None = None
        self.g_min: float | None = None

        # ── Spaces ────────────────────────────────────────────────────
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32,       # N + 3 (bản 2 Waffle: N + 5)
        )

        # ── Internals ────────────────────────────────────────────────
        # Kiểu cảm biến (tia điểm / hình quạt) theo NEAT_LIDAR_MODE, bố cục quạt theo NEAT_SECTOR_LAYOUT
        self._lidar = FastLiDAR2D(LIDAR_NUM_RAYS, LIDAR_MAX_RANGE, LIDAR_MODE, SECTOR_LAYOUT)
        self._renderer = Renderer(render_mode)
        self.render_mode = render_mode

        # Episode state (initialised in reset)
        self.pos: np.ndarray = np.zeros(2)
        self.theta: float = 0.0
        self.step_count: int = 0
        self.spin_count: int = 0
        self.d0: float = 0.0
        self.d_min: float = 0.0
        self.trajectory: list[np.ndarray] = []
        self._last_proximity: np.ndarray | None = None
        # Waffle bản 2: (v, w) thật float32 của bước trước (đầu vào thêm), số bước suýt chạm, số bước đứng yên
        self._v_prev: np.ndarray = np.zeros(1, dtype=np.float32)
        self._w_prev: np.ndarray = np.zeros(1, dtype=np.float32)
        self.near_count: int = 0
        self.idle_count: int = 0

    # ================================================================== #
    #  Gymnasium API                                                       #
    # ================================================================== #

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)

        self.pos = self.start_pos.copy()
        self.theta = self.start_heading
        self.step_count = 0
        self.spin_count = 0
        self.trajectory = [self.pos.copy()]
        self._v_prev = np.zeros(1, dtype=np.float32)
        self._w_prev = np.zeros(1, dtype=np.float32)
        self.near_count = 0
        self.idle_count = 0

        self.d0 = float(np.linalg.norm(self.pos - self.goal_pos))
        self.d_min = self.d0
        if self._geo is not None:
            self.g0 = self._geo.at(self.pos[0], self.pos[1])
            self.g_min = self.g0

        obs = self._get_obs()
        return obs, {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        self.step_count += 1
        if ROBOT == "waffle":
            # Waffle: động học (v, w) + kẹp bánh, va chạm ở tâm thân (r = COLL_RADIUS)
            collided = self._move_waffle(action)
        else:
            oL, oR = np.clip(action, -1.0, 1.0)

            # ── Kinematics ────────────────────────────────────────────────
            vL = V_MAX * oL
            vR = V_MAX * oR

            if is_spinning(vL, vR):
                self.spin_count += 1

            x_new, y_new, theta_new = step_kinematics(
                self.pos[0], self.pos[1], self.theta, oL, oR,
            )
            self.pos = np.array([x_new, y_new])
            self.theta = theta_new
            self.trajectory.append(self.pos.copy())

            # ── Collision & goal check ────────────────────────────────────
            collided = check_collision(self.pos, self.segments, ROBOT_RADIUS)
        dist_to_goal = float(np.linalg.norm(self.pos - self.goal_pos))
        self.d_min = min(self.d_min, dist_to_goal)
        reached_goal = dist_to_goal <= GOAL_RADIUS
        if self._geo is not None:
            self.g_min = min(self.g_min, self._geo.at(self.pos[0], self.pos[1]))

        terminated = collided or reached_goal
        truncated = (self.step_count >= MAX_STEPS) and (not terminated)
        # L20: bước vừa tới đích vừa chạm vật cản tính là tới đích, không đếm thêm
        # một lần va chạm (trước đây fitness cộng +10 và trừ 2, SR và CR đếm trùng).
        is_collision = collided and not reached_goal

        # ── Observation ───────────────────────────────────────────────
        obs = self._get_obs()
        if WAFFLE_V2:          # suýt chạm đo trên độ gần LiDAR của quan sát vừa dựng (cả bước cuối)
            self.near_count += int(waffle_near_miss(np, self._last_proximity[None, :])[0])

        # ── Info dict (consumed by NEAT evaluator & Novelty module) ───
        info: dict[str, Any] = {
            "is_success": reached_goal,
            "is_collision": is_collision,
            "steps": self.step_count,
            "final_pos": (float(self.pos[0]), float(self.pos[1])),
            "trajectory": self.trajectory,
            "spin_steps": self.spin_count,
            "dist_to_goal": dist_to_goal,
            "min_distance_to_goal": self.d_min,
            "d0": self.d0,
        }
        if self._geo is not None:
            info["g0"] = self.g0          # khoảng cách theo đường đi lúc xuất phát
            info["g_min"] = self.g_min    # nhỏ nhất đạt được trong lượt
        if WAFFLE_V2:
            info["near_steps"] = self.near_count
            info["idle_steps"] = self.idle_count

        # Reward is unused — NEAT evaluates fitness *after* the episode
        reward = 0.0
        return obs, reward, terminated, truncated, info

    # ================================================================== #
    #  Waffle (NEAT_ROBOT=waffle)                                          #
    # ================================================================== #

    def body_center(self) -> np.ndarray:
        """Tâm thân: lùi BODY_OFFSET sau tâm quay theo hướng thân (robot cũ: BODY_OFFSET = 0).
        Lượng giác trên góc float64 (float(theta)) như đường theo lô (src/batch/sim.py, BodyCenterGeometry)."""
        th = float(self.theta)
        return np.array([self.pos[0] - BODY_OFFSET * np.cos(th), self.pos[1] - BODY_OFFSET * np.sin(th)])

    def _move_waffle(self, action) -> bool:
        """Một bước Waffle bằng kinematics.waffle_step với lô 1 lượt; trả cờ va chạm ở tư thế mới."""
        a32 = np.asarray(action, dtype=np.float32).reshape(1, 2)
        th32 = np.array([self.theta], dtype=np.float32)          # bước 1: float32 của hướng xuất phát
        if WAFFLE_V2:
            return self._move_waffle_v2(a32, th32)
        xn, yn, th, spin = waffle_step(np, np.cos, np.sin, np.array([self.pos[0]]), np.array([self.pos[1]]),
                                       th32, a32)
        if spin[0]:
            self.spin_count += 1
        self.pos = np.array([xn[0], yn[0]])
        self.theta = th[0]                                       # np.float32 như robot cũ
        self.trajectory.append(self.pos.copy())
        return check_collision(self.body_center(), self.segments, COLL_RADIUS)

    def _move_waffle_v2(self, a32, th32) -> bool:
        """Bản 2: như _move_waffle, giữ (v, w) thật của bước; va chạm = đĩa pha thô (COLL_RADIUS) rồi thân chữ nhật."""
        xn, yn, th, spin, v, w = waffle_step_vw(np, np.cos, np.sin, np.array([self.pos[0]]), np.array([self.pos[1]]),
                                                th32, a32)
        if spin[0]:
            self.spin_count += 1
        self.idle_count += int(waffle_idle(np, v)[0])            # đứng yên: |v thật| < 0,02 m/s (mọi bước 1..T)
        self.pos = np.array([xn[0], yn[0]])
        self.theta = th[0]
        self.trajectory.append(self.pos.copy())
        self._v_prev, self._w_prev = v, w
        return self.body_collides_v2()

    def body_collides_v2(self) -> bool:
        """Bản 2: va chạm của thân chữ nhật ở tư thế hiện tại: đĩa pha thô (COLL_RADIUS ở tâm thân) rồi, chỉ khi đĩa
        chạm, waffle_body_hits (cùng hàm với BodyCenterGeometry của đường theo lô)."""
        t = float(self.theta)                                    # như body_center()
        c, s = np.cos(t), np.sin(t)
        center = np.array([self.pos[0] - BODY_OFFSET * c, self.pos[1] - BODY_OFFSET * s])
        if not check_collision(center, self.segments, COLL_RADIUS):
            return False
        return bool(waffle_body_hits(center[0:1], center[1:2], np.array([c]), np.array([s]), self.segments)[0])

    def render(self) -> np.ndarray | None:
        if self.render_mode is None:
            return None

        lidar_angles = self.theta + self._lidar.ray_angles

        return self._renderer.render(
            segments=self.segments,
            robot_pos=self.pos,
            robot_theta=self.theta,
            goal_pos=self.goal_pos,
            trajectory=self.trajectory,
            lidar_hits=self._last_proximity,
            lidar_angles=lidar_angles,
            lidar_max_range=LIDAR_MAX_RANGE,
        )

    def close(self):
        self._renderer.close()

    # ================================================================== #
    #  Observation builder                                                 #
    # ================================================================== #

    def _get_obs(self) -> np.ndarray:
        """Build the 15-D observation vector.

        Layout
        ------
        [0..11]  LiDAR proximity  (0 = safe, 1 = touching)
        [12]     normalised distance to goal  ρ
        [13]     sin(φ)  heading-to-goal angle
        [14]     cos(φ)  heading-to-goal angle
        (N hướng: [0..N-1] độ gần, rồi ρ, sin φ, cos φ; N = LIDAR_NUM_RAYS, mặc định 12)
        """
        # LiDAR proximity (12-D; N-D với NEAT_LIDAR_N, tia điểm hoặc hình quạt); Waffle quét từ tâm thân
        origin = self.body_center() if ROBOT == "waffle" else self.pos
        proximity = self._lidar.scan(
            origin, self.theta, self.segments,
        )
        self._last_proximity = proximity       # cache for render

        # Relative goal bearing (3-D)
        diff = self.goal_pos - self.pos
        dist = float(np.linalg.norm(diff))
        rho = np.clip(dist / ARENA_DIAGONAL, 0.0, 1.0)

        phi = np.arctan2(diff[1], diff[0]) - self.theta
        sin_phi = np.sin(phi)
        cos_phi = np.cos(phi)

        obs = np.concatenate([
            proximity,
            np.array([rho, sin_phi, cos_phi], dtype=np.float32),
        ])
        if WAFFLE_V2:          # (v / 0,26; w / 1,82) thật của bước trước
            obs = np.concatenate([obs, waffle_vw_obs(np, self._v_prev, self._w_prev)[0]])
        return obs.astype(np.float32)

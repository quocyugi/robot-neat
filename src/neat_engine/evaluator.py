"""
NEAT Genome Evaluator — Fitness Computation
=============================================
Runs a genome through one or more maps and computes the 5-component
fitness score.

Reference
---------
- brainstorm/02_neat/fitness_design.md  (Decisions #8, #9)
- overview.md §4.1

Sửa lỗi L26 (tiến độ đo theo đường chim bay)
---------------------------------------------
Khi môi trường có trường geodesic (src.env.geodesic), tiến độ đo theo đường đi
thật: (g0 - g_min) / g0, trọng số W_PROGRESS_GEO = 10 và không giảm nửa khi va
chạm. Đây đúng là fitness "geo" đã dùng cho mọi kết quả ở mục 8.10–8.14 của báo
cáo; nó cho SR cấp 3 và 4 cao hơn hẳn kiểu đo cũ. Kiểu đo cũ vẫn
chọn được bằng progress="euclid" (để làm ablation).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.env.kinematics import (MAX_STEPS, WAFFLE_V2, WAFFLE_V2_F_OFFSET, WAFFLE_V2_W_COLLISION, WAFFLE_V2_W_IDLE,
                                 WAFFLE_V2_W_NEAR, WAFFLE_V2_W_TIMEOUT)


# ── Fitness weights (Decision #8) ────────────────────────────────────────
W_PROGRESS: float = 1.0
W_GOAL: float = 10.0
W_TIME: float = 5.0
# Waffle bản 2 (NEAT_WAFFLE_V2=1): phạt va chạm 8 (bản cũ 2) và phạt suýt chạm 5 x near_steps / max_steps; đổi được
# bằng NEAT_V2_COLL / NEAT_V2_NEAR, thêm phạt hết giờ NEAT_V2_TIMEOUT và phạt đứng yên NEAT_V2_IDLE x idle_steps /
# max_steps (mặc định 0: không phạt), xem src/env/kinematics.py
W_COLLISION: float = WAFFLE_V2_W_COLLISION if WAFFLE_V2 else 2.0
W_NEAR: float = WAFFLE_V2_W_NEAR if WAFFLE_V2 else 0.0
W_TIMEOUT: float = WAFFLE_V2_W_TIMEOUT if WAFFLE_V2 else 0.0
W_IDLE: float = WAFFLE_V2_W_IDLE if WAFFLE_V2 else 0.0
W_SPIN: float = 1.0
# ensures F > 0 for neat-python. Bản cũ: 3 = W_COLLISION + W_SPIN (tổng mọi mức phạt), nên sàn 0,01 không bao giờ cắt
# fitness. Bản 2 giữ đúng quy tắc đó: 14 = 8 + 1 + 5; với 3, mọi lượt va chạm có tiến độ geodesic < 0,5 đều bị cắt về
# 0,01 (mất phân biệt giữa các lượt va chạm, phạt 8 chỉ còn hiệu lực một phần). Chọn lọc của NEAT / GA và chọn champion
# không phụ thuộc hằng cộng thêm, nên đổi hằng này chỉ bỏ phần bị sàn cắt. Bản 2 đọc hằng này từ NEAT_V2_OFFSET
# (mặc định 14); giữ quy tắc thì đặt >= max(phạt va chạm, phạt hết giờ) + 1 + phạt suýt chạm + phạt đứng yên.
F_OFFSET: float = WAFFLE_V2_F_OFFSET if WAFFLE_V2 else 3.0
W_PROGRESS_GEO: float = 10.0  # trọng số tiến độ khi đo theo đường đi thật (L26)

PROGRESS_MODES = ("geodesic", "euclid", "auto")


def compute_episode_fitness(
    info: dict[str, Any],
    w1: float = W_PROGRESS,
    w2: float = W_GOAL,
    w3: float = W_TIME,
    w4: float = W_COLLISION,
    w5: float = W_SPIN,
    max_steps: int = MAX_STEPS,
    progress: str = "auto",
    w_geo: float = W_PROGRESS_GEO,
) -> float:
    """Compute fitness for a single episode from the env's ``info`` dict.

    progress : "geodesic" | "euclid" | "auto"
        "auto" dùng geodesic khi info có "g0" (env được tạo với trường geodesic),
        nếu không thì đo theo đường chim bay như code cũ.

    Returns
    -------
    fitness : float ≥ 0.01   (always positive for neat-python)
    """
    if progress not in PROGRESS_MODES:
        raise ValueError(f"progress must be one of {PROGRESS_MODES}, got {progress!r}")
    is_goal: float = float(info["is_success"])
    is_col: float = float(info["is_collision"])
    steps: int = info["steps"]
    spin_steps: int = info["spin_steps"]

    use_geo = progress == "geodesic" or (progress == "auto" and info.get("g0") is not None)
    if use_geo:
        if info.get("g0") is None:
            raise ValueError("progress='geodesic' cần env tạo với trường geodesic (RobotNavEnv(..., geodesic=...))")
        g0: float = info["g0"]
        g_min: float = info["g_min"]
        # 1. Tiến độ theo đường đi thật, không giảm nửa khi va chạm (đã có phạt va chạm riêng)
        progress_term = w_geo * min(max((g0 - g_min) / max(g0, 1e-5), 0.0), 1.0)
    else:
        d0: float = info["d0"]
        d_min: float = info["min_distance_to_goal"]
        # 1. Progress (capped at [0, 1]) — kiểu đo cũ theo đường chim bay
        raw_progress = max(0.0, (d0 - d_min) / max(d0, 1e-5))
        progress_term = w1 * (0.5 * raw_progress if is_col else raw_progress)

    # 2. Goal + time bonus
    time_bonus = (1.0 - steps / max_steps) * is_goal

    # 3. Spin penalty
    spin_penalty = spin_steps / max_steps

    # 4. Raw fitness
    f_raw = (
        progress_term
        + w2 * is_goal
        + w3 * time_bonus
        - w4 * is_col
        - w5 * spin_penalty
    )
    if WAFFLE_V2:      # phạt suýt chạm (số bước 1..T có khoảng hở thân < 0,10 m, xem kinematics.waffle_near_miss)
        f_raw = f_raw - W_NEAR * (info["near_steps"] / max_steps)
        if W_TIMEOUT:  # phạt hết giờ: lượt kết thúc vì đủ max_steps bước mà không tới đích, không va chạm
            is_timeout = float(not is_goal and not is_col and steps >= max_steps)
            f_raw = f_raw - W_TIMEOUT * is_timeout
        if W_IDLE:     # phạt đứng yên: số bước 1..T có |v thật| < 0,02 m/s (kinematics.waffle_idle)
            f_raw = f_raw - W_IDLE * (info["idle_steps"] / max_steps)

    # 5. Offset to guarantee positivity
    return max(f_raw + F_OFFSET, 0.01)


def max_episode_fitness(progress: str = "geodesic") -> float:
    """Fitness lớn nhất có thể của một lượt (dùng để chuẩn hóa theo thang cố định, L08)."""
    w_prog = W_PROGRESS_GEO if progress in ("geodesic", "auto") else W_PROGRESS
    return w_prog + W_GOAL + W_TIME + F_OFFSET


def evaluate_genome_on_maps(
    genome_net,
    maps: list[dict],
    env_cls,
    is_recurrent: bool = False,
    geodesics: list | None = None,
    progress: str = "auto",
) -> tuple[float, list[dict]]:
    """Evaluate a single genome across *K* maps and return mean fitness.

    Bản tuần tự, giữ để tương thích. Huấn luyện dùng src.neat_engine.parallel.

    Parameters
    ----------
    genome_net
        An activated NEAT network (FeedForwardNetwork or RecurrentNetwork).
    maps : list[dict]
        List of map_data dicts loaded from JSON.
    env_cls
        The RobotNavEnv class (passed to avoid circular imports).
    is_recurrent : bool
        If True, call ``genome_net.reset()`` at the start of each episode.
    geodesics : list[GeodesicField], optional
        Trường geodesic của từng bản đồ (cùng thứ tự với maps).

    Returns
    -------
    mean_fitness : float
    episode_infos : list[dict]
    """
    fitnesses: list[float] = []
    infos: list[dict] = []

    for i, map_data in enumerate(maps):
        geo = geodesics[i] if geodesics is not None else None
        env = env_cls(map_data=map_data, geodesic=geo)
        obs, _ = env.reset()

        if is_recurrent and hasattr(genome_net, "reset"):
            genome_net.reset()  # Decision #13: clear hidden state

        terminated = truncated = False
        while not (terminated or truncated):
            action = genome_net.activate(obs.tolist())
            action = np.array(action, dtype=np.float32)
            obs, _, terminated, truncated, info = env.step(action)

        fitnesses.append(compute_episode_fitness(info, progress=progress))
        infos.append(info)
        env.close()

    return float(np.mean(fitnesses)), infos

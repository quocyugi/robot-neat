"""
Kiểm thử Waffle bản 2 (NEAT_WAFFLE_V2=1): tốc độ, fitness, thân chữ nhật, 2 đầu vào thêm, chọn champion
======================================================================================================
Chạy:  python -B -X utf8 tests/test_waffle_v2.py         (chạy bằng python như trên, không qua pytest)

Biến môi trường đọc lúc import src, nên các phép thử chạy trong tiến trình con với
NEAT_ROBOT=waffle NEAT_LIDAR_MODE=sector NEAT_LIDAR_N=12 NEAT_WAFFLE_V2=1 (cấu hình "v2"); vài phép thử tự dựng
tiến trình con riêng (cờ sai, cờ tắt). Tham chiếu độc lập: số hữu tỉ (Fraction) cho lệnh tốc độ và cho phép giao
đoạn – hình chữ nhật (định lý trục tách), ca chạm / không chạm dựng tay với khoảng hở biết trước.
Hằng fitness từ biến môi trường (NEAT_V2_COLL / NEAR / OFFSET / TIMEOUT / IDLE): tiến trình con riêng cho từng bộ hằng
(--fitness-child), so với công thức viết tay và với fitness của đường tắt cờ (trùng từng bit khi 2 / 0 / 3 / 0 / 0).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

V2_ENV = {"NEAT_ROBOT": "waffle", "NEAT_LIDAR_MODE": "sector", "NEAT_LIDAR_N": "12", "NEAT_WAFFLE_V2": "1"}
F32 = np.float32
HX, HY = 0.1405, 0.153


def _sub_env(extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("NEAT_")}
    env.update(extra)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


# ── công cụ ──────────────────────────────────────────────────────────────────
def env_for(segments, start=(2.0, 5.0), heading=0.0, goal=(8.0, 5.0)):
    from src.env.robot_env import RobotNavEnv
    m = {"segments": [list(map(list, s)) for s in segments], "start": list(start), "goal": list(goal),
         "start_heading": float(heading)}
    return RobotNavEnv(map_data=m), m


def body_hit_at(segments, pos, theta):
    """(đường từng lượt, đường theo lô) cho tư thế (pos = tâm quay, theta) với các đoạn cho trước."""
    from src.batch.backend import Backend
    from src.batch.sim import HostGeometry, MapInfo, robot_geometry
    from src.env import kinematics as KM
    env, _ = env_for(segments)
    env.reset()
    env.pos = np.array(pos, dtype=np.float64)
    env.theta = F32(theta)
    one = env.body_collides_v2()
    be = Backend("numpy")
    segs = np.array(segments, dtype=np.float64)
    mi = MapInfo("t", {}, segs, np.zeros(2), np.zeros(2), 0.0, 0.0, None, None, 0.0)
    geom = robot_geometry(be, HostGeometry(be, env._lidar, radius=KM.COLL_RADIUS))
    geom.setup([mi], [0])
    batch = bool(geom.collide(np.array([pos[0]]), np.array([pos[1]]), np.array([float(F32(theta))]))[0])
    env.close()
    return one, batch


def const_mlp(o1_bias, o2_bias):
    from src.baselines.fixed_ga import FixedMLP
    from src.env.kinematics import OBS_DIM
    net = FixedMLP([OBS_DIM, 8, 2])
    flat = np.zeros(net.num_params)
    flat[-2:] = (o1_bias, o2_bias)
    net.set_params(flat)
    return net


def per_episode_and_batch(policy, m, progress="euclid", key="<test_waffle_v2>/ban_do.json"):
    from src.batch.backend import Backend
    from src.batch.policies import MLPPolicy
    from src.batch.sim import Episode, make_host_geometry, simulate
    from src.env import kinematics as KM
    from src.env.lidar import FastLiDAR2D
    from src.neat_engine import parallel as PAR
    PAR._MAPS[key] = m
    try:
        ref = PAR.run_episode(policy, key, {"progress": progress, "geo_cache": None})
        be = Backend("numpy")
        lid = FastLiDAR2D(KM.LIDAR_NUM_RAYS, KM.LIDAR_MAX_RANGE, KM.LIDAR_MODE, KM.SECTOR_LAYOUT)
        got = simulate(be, [Episode(key, progress, None, 0)], lambda t: MLPPolicy(be, [policy], t),
                       make_host_geometry(be, lid))[0]
    finally:
        PAR._MAPS.pop(key, None)
    return ref, got


def exact_seg_rect(px, py, c, s, ax, ay, bx, by):
    """Tham chiếu độc lập bằng số hữu tỉ: (chạm?, độ hở) theo định lý trục tách cho đoạn và hình chữ nhật ĐÓNG có
    tâm (px, py), trục (c, s), nửa kích thước (0,1405; 0,153) (giá trị float đúng như mã dùng). Độ hở > 0: tách được."""
    fr = Fraction
    px, py, c, s = fr(px), fr(py), fr(c), fr(s)
    hx, hy = fr(HX), fr(HY)

    def loc(x, y):
        dx, dy = fr(x) - px, fr(y) - py
        return dx * c + dy * s, dy * c - dx * s
    u1, w1 = loc(ax, ay)
    u2, w2 = loc(bx, by)
    gaps = [max(min(u1, u2) - hx, -hx - max(u1, u2)), max(min(w1, w2) - hy, -hy - max(w1, w2))]
    nx, ny = -(w2 - w1), (u2 - u1)
    if nx != 0 or ny != 0:
        d = nx * u1 + ny * w1
        rad = abs(nx) * hx + abs(ny) * hy
        nrm = math.sqrt(float(nx * nx + ny * ny))
        gaps.append(fr((abs(d) - rad)) / fr(nrm))
    gap = max(gaps)
    return gap <= 0, float(gap)


# ── 1. tốc độ ────────────────────────────────────────────────────────────────
def test_v2_flag_requires_waffle_and_valid_value():
    for extra in ({"NEAT_WAFFLE_V2": "1"},                                        # robot cũ
                  {"NEAT_ROBOT": "old", "NEAT_WAFFLE_V2": "1"},
                  dict(V2_ENV, NEAT_WAFFLE_V2="2")):
        r = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", "import src.env.kinematics"], cwd=str(ROOT),
                           env=_sub_env(extra), capture_output=True, text=True, encoding="utf-8")
        assert r.returncode != 0 and "ValueError" in r.stderr, (extra, r.returncode, r.stderr[-300:])
    r = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c",
                        "import src.env.kinematics as K; print(K.WAFFLE_V2, K.OBS_DIM, K.COLL_RADIUS)"], cwd=str(ROOT),
                       env=_sub_env(dict(V2_ENV, NEAT_WAFFLE_V2="0")), capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0 and r.stdout.split() == ["False", "15", "0.2077"], (r.stdout, r.stderr[-300:])


def test_v2_constants_and_configs():
    from src.env import kinematics as KM
    from src.neat_engine import evaluator as EV
    assert KM.WAFFLE_V2 and KM.ROBOT == "waffle"
    assert KM.OBS_DIM == 17 and KM.LIDAR_NUM_RAYS == 12
    assert KM.COLL_RADIUS == 0.2078 >= math.hypot(HX, HY) > KM.WAFFLE_COLL_RADIUS == 0.2077
    assert (KM.WAFFLE_BODY_LEN, KM.WAFFLE_BODY_WID) == (0.281, 0.306)
    assert EV.W_COLLISION == 8.0 and EV.W_NEAR == 5.0
    import configparser
    import re
    for base in ("neat_recurrent", "neat_feedforward"):
        a = (ROOT / "configs" / f"{base}.ini").read_bytes()
        b = (ROOT / "configs" / f"{base}_v2.ini").read_bytes()
        pat = re.compile(rb"(?m)^(num_inputs[ \t]*=[ \t]*)(\d+)")
        assert pat.sub(b"X", a) == pat.sub(b"X", b), base
        cp = configparser.ConfigParser()
        cp.read(ROOT / "configs" / f"{base}_v2.ini", encoding="utf-8")
        assert int(cp["DefaultGenome"]["num_inputs"]) == KM.OBS_DIM


def ref_cmd_exact_v2(o1, o2):
    fr = Fraction
    o1 = min(max(fr(float(o1)), fr(-1)), fr(1))
    o2 = min(max(fr(float(o2)), fr(-1)), fr(1))
    vc = fr("0.13") * (1 + o1)
    wc = fr("1.82") * o2
    wm = fr("0.26669137")
    vl = min(max(vc - fr("0.1435") * wc, -wm), wm)
    vr = min(max(vc + fr("0.1435") * wc, -wm), wm)
    return (vl + vr) / 2, (vr - vl) / fr("0.287")


def test_v2_speed_mapping():
    from src.env.kinematics import waffle_command
    cases = [(-1.0, 0.0), (-1.3, 0.0), (-0.5, 0.0), (0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (1.3, 0.0), (-1.0, 1.0),
             (1.0, 1.0), (0.0, -0.7), (0.37, 0.21)]
    rng = np.random.default_rng(7)
    cases += [tuple(x) for x in rng.uniform(-1.2, 1.2, (300, 2))]
    a = np.array(cases, dtype=np.float32)
    v, w = waffle_command(np, a)
    assert v.dtype == np.float32 and w.dtype == np.float32
    for i, (o1, o2) in enumerate(a):
        ev, ew = ref_cmd_exact_v2(o1, o2)
        assert abs(float(v[i]) - float(ev)) <= 2e-7 and abs(float(w[i]) - float(ew)) <= 2e-6, (o1, o2, v[i], ev, w[i], ew)
    # o1 = -1 (và nhỏ hơn): đứng yên đúng 0; o1 = 0: tiến 0,13; o1 = 1: tiến 0,26 (= v_max của bản cũ, cùng float32)
    assert float(v[0]) == 0.0 and float(v[1]) == 0.0 and float(w[0]) == 0.0
    assert v[3] == F32(0.13) and v[5] == F32(0.26) and v[6] == F32(0.26)
    # không lùi: v >= 0 với mọi lệnh khi w_c = 0
    assert (v[np.abs(a[:, 1]) == 0] >= 0).all()


def test_v2_env_one_step_matches_command():
    from src.env.kinematics import DT, waffle_command
    env, _ = env_for([[[0.0, 0.0], [10.0, 0.0]]], start=(5.0, 5.0), heading=0.3, goal=(9.0, 9.0))
    for act in ([-1.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.4, -0.6]):
        env.reset()
        p0 = env.pos.copy()
        env.step(np.array(act, dtype=np.float32))
        v, w = waffle_command(np, np.array([act], dtype=np.float32))
        assert abs(np.linalg.norm(env.pos - p0) / DT - abs(float(v[0]))) < 1e-6, act
        assert abs((float(env.theta) - 0.3) / DT - float(w[0])) < 1e-5, act
    env.close()


# ── 8. hai đầu vào thêm ──────────────────────────────────────────────────────
def test_v2_obs_extra_inputs():
    from src.env.kinematics import waffle_command
    env, _ = env_for([[[0.0, 0.0], [10.0, 0.0]]], start=(5.0, 5.0), heading=0.0, goal=(9.0, 9.0))
    obs, _ = env.reset()
    assert obs.shape == (17,) and obs.dtype == np.float32 and env.observation_space.shape == (17,)
    assert obs[15] == 0.0 and obs[16] == 0.0
    for act in ([1.0, 0.5], [-1.0, 1.0], [0.2, -0.3]):
        obs, _, _, _, _ = env.step(np.array(act, dtype=np.float32))
        v, w = waffle_command(np, np.array([act], dtype=np.float32))
        assert obs[15] == v[0] / F32(0.26) and obs[16] == w[0] / F32(1.82), (act, obs[15:], v, w)
        assert abs(float(obs[15])) <= 1.0 + 1e-6 and abs(float(obs[16])) <= 1.0 + 1e-6
    env.close()


def test_v2_ga_and_neat_use_17_inputs():
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_baselines", ROOT / "scripts" / "run_baselines.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.LAYERS["ga_b1"] == [17, 8, 2] and mod.LAYERS["ga_b2"][0] == 17
    from src.neat_engine.runner import NEATRunner
    data = ROOT / "data" / "maps_barn"
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        NEATRunner(ROOT / "configs" / "neat_recurrent_v2.ini", data, d, use_novelty=False, use_curriculum=False,
                   levels=(1,), verbose=False)
        try:
            NEATRunner(ROOT / "configs" / "neat_recurrent.ini", data, d, use_novelty=False, use_curriculum=False,
                       levels=(1,), verbose=False)
        except ValueError as e:
            assert "17" in str(e)
        else:
            raise AssertionError("config 15 đầu vào phải bị từ chối khi bật bản 2")


# ── 3. thân chữ nhật ────────────────────────────────────────────────────────
def test_v2_rect_known_cases():
    # tâm quay (5, 5); hướng 0: tâm thân (4,936; 5); thân x ∈ [4,7955; 5,0765], y ∈ [4,847; 5,153]
    V, H = (lambda x: [[x, 3.0], [x, 7.0]]), (lambda y: [[2.0, y], [8.0, y]])
    cases = [
        ("tường trước x = 5,08 (hở 3,5 mm; đĩa cũ 0,2077 thì chạm)", [V(5.08)], (5.0, 5.0), 0.0, False),
        ("tường trước x = 5,07", [V(5.07)], (5.0, 5.0), 0.0, True),
        ("tường trước lấn 0,1 mm (x = 5,0764)", [V(5.0764)], (5.0, 5.0), 0.0, True),
        ("tường trước hở 0,1 mm (x = 5,0766)", [V(5.0766)], (5.0, 5.0), 0.0, False),
        ("tường sau x = 4,79", [V(4.79)], (5.0, 5.0), 0.0, False),
        ("tường sau x = 4,80", [V(4.80)], (5.0, 5.0), 0.0, True),
        ("tường bên y = 5,16 (hở 7 mm)", [H(5.16)], (5.0, 5.0), 0.0, False),
        ("tường bên y = 5,15", [H(5.15)], (5.0, 5.0), 0.0, True),
        ("tường bên y = 4,84", [H(4.84)], (5.0, 5.0), 0.0, False),
        ("tường bên y = 4,85", [H(4.85)], (5.0, 5.0), 0.0, True),
        # hướng pi/2: tâm thân (5; 4,936), thân x ∈ [4,847; 5,153], y ∈ [4,7955; 5,0765]
        ("quay 90°: tường y = 5,08", [H(5.08)], (5.0, 5.0), math.pi / 2, False),
        ("quay 90°: tường y = 5,07", [H(5.07)], (5.0, 5.0), math.pi / 2, True),
        ("quay 90°: tường x = 5,16", [V(5.16)], (5.0, 5.0), math.pi / 2, False),
        ("quay 90°: tường x = 5,15", [V(5.15)], (5.0, 5.0), math.pi / 2, True),
        ("đoạn ngắn nằm trọn trong thân", [[[4.90, 5.00], [4.95, 5.02]]], (5.0, 5.0), 0.0, True),
        ("đoạn suy biến (điểm) trong thân", [[[5.00, 5.10], [5.00, 5.10]]], (5.0, 5.0), 0.0, True),
        ("đoạn suy biến ngoài thân, trong đĩa", [[[5.09, 5.00], [5.09, 5.00]]], (5.0, 5.0), 0.0, False),
        ("đoạn chéo cắt ngang thân, hai đầu ngoài", [[[4.70, 4.70], [5.20, 5.30]]], (5.0, 5.0), 0.0, True),
        ("không có gì trong đĩa", [V(6.0)], (5.0, 5.0), 0.0, False),
    ]
    # cắt góc: đường vuông góc với đường chéo, cách tâm thân r; góc thân cách tâm 0,207724 m
    diag = np.array([HX, HY]) / math.hypot(HX, HY)
    perp = np.array([-diag[1], diag[0]])
    cbody = np.array([5.0 - 0.064, 5.0])
    for r, want in ((0.20771, True), (0.20774, False)):
        q = cbody + r * diag
        cases.append((f"cắt góc, đường cách tâm {r} m", [[list(q - 0.05 * perp), list(q + 0.05 * perp)]],
                      (5.0, 5.0), 0.0, want))
    for name, segs, pos, th, want in cases:
        one, batch = body_hit_at(segs, pos, th)
        assert one == want and batch == want, (name, one, batch, want)


def test_v2_rect_vs_exact_reference_random():
    from src.env.kinematics import waffle_rect_hits
    rng = np.random.default_rng(11)
    n = 3000
    px, py = rng.uniform(2.0, 8.0, n), rng.uniform(2.0, 8.0, n)
    th = rng.uniform(-math.pi, math.pi, n).astype(np.float32).astype(np.float64)
    c, s = np.cos(th), np.sin(th)
    a = np.stack([px, py], 1) + rng.uniform(-0.35, 0.35, (n, 2))
    b = a + rng.normal(0.0, 0.25, (n, 2))
    b[:100] = a[:100]                                          # đoạn suy biến
    got = waffle_rect_hits(px, py, c, s, a[:, 0], a[:, 1], b[:, 0], b[:, 1])
    hits = 0
    for i in range(n):
        want, gap = exact_seg_rect(px[i], py[i], c[i], s[i], a[i, 0], a[i, 1], b[i, 0], b[i, 1])
        hits += want
        if bool(got[i]) != want:
            assert abs(gap) < 1e-9, (i, got[i], want, gap)
    assert 0.2 * n < hits < 0.8 * n, hits


def test_v2_body_hits_prefilter_same_as_all_pairs():
    from src.env.kinematics import waffle_body_hits, waffle_rect_hits
    rng = np.random.default_rng(3)
    segs = np.concatenate([rng.uniform(0.0, 10.0, (60, 1, 2)) + np.zeros((60, 2, 2)), np.zeros((0, 2, 2))])
    segs[:, 1] = segs[:, 0] + rng.normal(0.0, 0.6, (60, 2))
    k = 400
    px, py = rng.uniform(0.5, 9.5, k), rng.uniform(0.5, 9.5, k)
    th = rng.uniform(-4, 4, k)
    c, s = np.cos(th), np.sin(th)
    got = waffle_body_hits(px, py, c, s, segs)
    full = waffle_rect_hits(px[:, None], py[:, None], c[:, None], s[:, None], segs[None, :, 0, 0], segs[None, :, 0, 1],
                            segs[None, :, 1, 0], segs[None, :, 1, 1]).any(axis=1)
    assert np.array_equal(got, full) and got.any() and (~got).any()
    one = np.array([waffle_body_hits(px[i:i + 1], py[i:i + 1], c[i:i + 1], s[i:i + 1], segs)[0] for i in range(k)])
    assert np.array_equal(one, got)


def test_v2_corridor_episode_rect_vs_disc():
    """Hành lang: tường y = 5,17 dọc đường đi, tâm thân cách tường 0,17 m: đĩa 0,2077 / 0,2078 chạm ngay, thân chữ nhật
    (nửa rộng 0,153) hở 17 mm -> tới đích không va chạm; mọi bước đều suýt chạm (0,17 - 0,2077 < 0,10)."""
    m = {"segments": [[[1.0, 5.17], [9.0, 5.17]], [[0.0, 0.0], [10.0, 0.0]]], "start": [2.0, 5.0], "goal": [8.0, 5.0],
         "start_heading": 0.0}
    ref, got = per_episode_and_batch(const_mlp(10.0, 0.0), m)
    assert ref == got and list(ref) == list(got), (ref, got)
    assert ref["success"] and not ref["collision"], ref
    assert ref["near_steps"] == ref["steps"] > 200, ref
    # cùng hành lang nhưng tường ở y = 5,15: thân chạm ngay bước đầu
    m2 = dict(m, segments=[[[1.0, 5.15], [9.0, 5.15]]])
    ref2, got2 = per_episode_and_batch(const_mlp(10.0, 0.0), m2)
    assert ref2 == got2 and ref2["collision"] and ref2["steps"] == 1, ref2


# ── 2. fitness ────────────────────────────────────────────────────────────────
def test_v2_fitness_formula():
    from src.neat_engine import evaluator as EV
    from src.neat_engine.evaluator import compute_episode_fitness
    assert EV.F_OFFSET == 14.0 == EV.W_COLLISION + EV.W_SPIN + EV.W_NEAR      # tổng mọi mức phạt, như bản cũ (3 = 2 + 1)
    base = {"is_success": False, "is_collision": True, "steps": 100, "spin_steps": 0, "d0": 5.0,
            "min_distance_to_goal": 4.0, "g0": 6.0, "g_min": 3.0, "near_steps": 40}
    f = compute_episode_fitness(base, progress="geodesic")
    want = 10.0 * 0.5 - 8.0 - 5.0 * 40 / 1000 + 14.0
    assert abs(f - want) < 1e-12, (f, want)
    ok = dict(base, is_success=True, is_collision=False, steps=400, spin_steps=10, g_min=0.2, near_steps=100)
    f2 = compute_episode_fitness(ok, progress="geodesic")
    want2 = 10.0 * (5.8 / 6.0) + 10.0 + 5.0 * (1 - 0.4) - 10 / 1000 - 5.0 * 0.1 + 14.0
    assert abs(f2 - want2) < 1e-12, (f2, want2)
    # sàn 0,01 không cắt: va chạm ngay ở tiến độ 0 vẫn hơn va chạm ở tiến độ 0 mà suýt chạm suốt lượt, hết giờ ở tiến độ 0
    # hơn va chạm ở tiến độ 0 đúng 8; mức xấu nhất (va chạm ở bước 1000, xoay và suýt chạm mọi bước) vẫn >= 0
    crash0 = dict(base, g_min=6.0, near_steps=0, steps=5)
    crash0_near = dict(crash0, near_steps=5)
    timeout0 = dict(crash0, is_collision=False, steps=1000)
    worst = dict(crash0, steps=1000, spin_steps=1000, near_steps=1000)
    fc, fcn, ft = (compute_episode_fitness(x, progress="geodesic") for x in (crash0, crash0_near, timeout0))
    assert fc > fcn > 0.01 and abs((ft - fc) - 8.0) < 1e-12, (fc, fcn, ft)
    assert compute_episode_fitness(worst, progress="geodesic") >= 0.01
    assert EV.max_episode_fitness("geodesic") == 10.0 + 10.0 + 5.0 + 14.0
    # thiếu near_steps: báo lỗi (đường theo lô phải luôn ghi khóa này)
    try:
        compute_episode_fitness({k: v for k, v in ok.items() if k != "near_steps"}, progress="geodesic")
    except KeyError:
        pass
    else:
        raise AssertionError("thiếu near_steps phải báo lỗi")


# ── 2b. hằng fitness bản 2 từ biến môi trường (NEAT_V2_*) ─────────────────────────
FIT_ORIG = {"NEAT_V2_COLL": "2", "NEAT_V2_NEAR": "0", "NEAT_V2_OFFSET": "3", "NEAT_V2_TIMEOUT": "0", "NEAT_V2_IDLE": "0"}
FIT_B = {"NEAT_V2_COLL": "4", "NEAT_V2_NEAR": "2", "NEAT_V2_OFFSET": "10", "NEAT_V2_TIMEOUT": "4", "NEAT_V2_IDLE": "2"}
OLD_V2_KEYS = ["v_command", "body", "coarse_radius", "w_collision", "w_near", "f_offset", "near_margin", "near_radius",
               "extra_inputs", "obs_dim"]
OPEN_BOX = {"segments": [[[0.0, 0.0], [10.0, 0.0]], [[10.0, 0.0], [10.0, 10.0]], [[10.0, 10.0], [0.0, 10.0]],
                         [[0.0, 10.0], [0.0, 0.0]]], "start": [2.0, 5.0], "goal": [8.0, 5.0], "start_heading": 0.0}
# (o1, o2) đầu ra mong muốn của MLP hằng: đứng yên, chậm 0,013 m/s (đứng yên), 0,026 m/s (không), đi thẳng, quay tại chỗ
FIT_EPISODES = {"dung_yen": (-1.0, 0.0), "cham_0013": (-0.9, 0.0), "vua_0026": (-0.8, 0.0), "thang": (1.0, 0.0),
                "quay": (-1.0, 1.0)}


def _fit_infos():
    """Dict info cuối lượt dựng tay, đủ khóa của bản 2: tới đích / va chạm / hết giờ / dừng sớm giả + các ca xấu nhất."""
    rng = np.random.default_rng(31)
    out = []
    for i in range(400):
        kind = i % 4                                   # 0 tới đích, 1 va chạm, 2 hết giờ, 3 dừng sớm (không phải hết giờ)
        steps = 1000 if kind == 2 else int(rng.integers(1, 1001))
        g0, d0 = float(rng.uniform(0.5, 12.0)), float(rng.uniform(0.5, 12.0))
        out.append({"is_success": kind == 0, "is_collision": kind == 1, "steps": steps,
                    "spin_steps": int(rng.integers(0, steps + 1)), "d0": d0,
                    "min_distance_to_goal": float(rng.uniform(0.0, d0)), "g0": g0,
                    "g_min": float(rng.uniform(0.0, 1.2 * g0)), "near_steps": int(rng.integers(0, steps + 1)),
                    "idle_steps": int(rng.integers(0, steps + 1))})
    for coll in (True, False):                         # xấu nhất: tiến độ 0, xoay / suýt chạm / đứng yên mọi bước
        out.append({"is_success": False, "is_collision": coll, "steps": 1000, "spin_steps": 1000, "d0": 5.0,
                    "min_distance_to_goal": 5.0, "g0": 5.0, "g_min": 5.0, "near_steps": 1000, "idle_steps": 1000})
    return out


def _fitness_child():
    """Chạy trong tiến trình con (biến NEAT_V2_* do phép thử đặt): fitness của _fit_infos() (hex), các hằng, summary,
    và vài lượt thật trên OPEN_BOX theo đường từng lượt + theo lô."""
    from src.console import utf8_stdout
    utf8_stdout()
    from src.env import kinematics as KM
    from src.neat_engine import evaluator as EV
    infos = _fit_infos()
    res = {"v2": KM.WAFFLE_V2, "max_steps": KM.MAX_STEPS, "custom": KM.WAFFLE_V2_FITNESS_CUSTOM,
           "consts": [EV.W_COLLISION, EV.W_NEAR, EV.F_OFFSET, EV.W_TIMEOUT, EV.W_IDLE],
           "f": {p: [EV.compute_episode_fitness(x, progress=p).hex() for x in infos] for p in ("geodesic", "euclid")},
           "sensor": KM.sensor_summary(), "fit_summary": KM.fitness_v2_summary()}
    if KM.WAFFLE_V2:
        from src.batch.numerics import same_bits
        eps = {}
        for tag, (o1, o2) in FIT_EPISODES.items():
            b1 = -10.0 if o1 == -1.0 else 10.0 if o1 == 1.0 else math.atanh(o1) / 2.5     # FixedMLP: tanh(2,5 z)
            b2 = 0.0 if o2 == 0.0 else 10.0
            ref, got = per_episode_and_batch(const_mlp(b1, b2), OPEN_BOX)
            eps[tag] = {"ref": ref, "same": same_bits(ref, got), "keys": list(ref)}
        res["eps"] = eps
        try:                                           # thiếu idle_steps khi có phạt đứng yên: báo lỗi
            EV.compute_episode_fitness({k: v for k, v in infos[0].items() if k != "idle_steps"}, progress="geodesic")
            res["missing_idle"] = "khong_loi"
        except KeyError:
            res["missing_idle"] = "KeyError"
        from src.neat_engine import parallel as PAR
        res["env_same"] = PAR.env_settings() == PAR.imported_settings()
        os.environ["NEAT_V2_COLL"] = "5.5"             # đổi hằng sau khi import: Pool phải từ chối
        try:
            PAR.ParallelEvaluator(2).close()
            res["pool_after_change"] = "khong_loi"
        except RuntimeError:
            res["pool_after_change"] = "RuntimeError"
    print("@@FIT@@" + json.dumps(res, ensure_ascii=False), flush=True)


def _run_fitness_child(extra):
    r = subprocess.run([sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()), "--fitness-child"],
                       cwd=str(ROOT), env=_sub_env(extra), capture_output=True, text=True, encoding="utf-8")
    line = [x for x in r.stdout.splitlines() if x.startswith("@@FIT@@")]
    assert r.returncode == 0 and line, (extra, r.returncode, r.stderr[-1500:])
    return json.loads(line[0][len("@@FIT@@"):])


def _want_fitness(x, progress, c):
    """Công thức viết tay: c = (phạt va chạm, phạt suýt chạm, hằng cộng, phạt hết giờ, phạt đứng yên), Tmax = 1000."""
    S, C, T = float(x["is_success"]), float(x["is_collision"]), x["steps"]
    if progress == "geodesic":
        P = 10.0 * min(max((x["g0"] - x["g_min"]) / x["g0"], 0.0), 1.0)
    else:
        raw = max(0.0, (x["d0"] - x["min_distance_to_goal"]) / x["d0"])
        P = 0.5 * raw if C else raw
    timeout = float(not S and not C and T >= 1000)
    f = (P + 10.0 * S + 5.0 * S * (1.0 - T / 1000) - c[0] * C - x["spin_steps"] / 1000 - c[1] * x["near_steps"] / 1000
         - c[3] * timeout - c[4] * x["idle_steps"] / 1000 + c[2])
    return max(f, 0.01)


def test_v2_fitness_env_original_formula():
    """COLL=2 NEAR=0 OFFSET=3 TIMEOUT=0 IDLE=0: đúng F = 10P + 10S + 5S(1 - T/Tmax) - 2C - spin/Tmax + 3, trùng từng bit
    fitness của đường tắt cờ (robot Waffle, cùng Tmax = 1000)."""
    a = _run_fitness_child(dict(V2_ENV, **FIT_ORIG))
    old = _run_fitness_child(dict(V2_ENV, NEAT_WAFFLE_V2="0"))
    assert a["v2"] and not old["v2"] and a["max_steps"] == old["max_steps"] == 1000
    assert a["consts"] == [2.0, 0.0, 3.0, 0.0, 0.0] and old["consts"] == [2.0, 0.0, 3.0, 0.0, 0.0], (a["consts"], old)
    assert a["custom"] is True and a["missing_idle"] == "khong_loi" and a["env_same"] is True
    assert a["pool_after_change"] == "RuntimeError"
    infos = _fit_infos()
    for p in ("geodesic", "euclid"):
        assert a["f"][p] == old["f"][p], p                                  # trùng từng bit với fitness gốc
        for x, h in zip(infos, a["f"][p]):
            want = _want_fitness(x, p, (2.0, 0.0, 3.0, 0.0, 0.0))
            assert abs(float.fromhex(h) - want) < 1e-12, (p, x, float.fromhex(h), want)
    s = a["sensor"]["waffle_v2"]
    assert (s["w_collision"], s["w_near"], s["f_offset"], s["w_timeout"], s["w_idle"], s["idle_v"]) == \
        (2.0, 0.0, 3.0, 0.0, 0.0, 0.02), s
    fs = a["fit_summary"]
    assert (fs["w_collision"], fs["w_near"], fs["f_offset"], fs["w_timeout"], fs["w_idle"], fs["custom"]) == \
        (2.0, 0.0, 3.0, 0.0, 0.0, True) and fs["env"]["NEAT_V2_OFFSET"] == "3", fs
    for tag, e in a["eps"].items():
        assert e["same"] and e["keys"][-2:] == ["near_steps", "idle_steps"], (tag, e)


def test_v2_fitness_env_timeout_idle():
    """COLL=4 NEAR=2 TIMEOUT=4 IDLE=2 OFFSET=10: công thức, sàn 0,01 không cắt (10 >= 4 + 1 + 2 + 2), đếm bước đứng yên
    trên lượt thật trùng giữa đường từng lượt và theo lô, phạt hết giờ chỉ khi đủ 1.000 bước."""
    b = _run_fitness_child(dict(V2_ENV, **FIT_B))
    assert b["consts"] == [4.0, 2.0, 10.0, 4.0, 2.0] and b["custom"] is True, b["consts"]
    assert b["missing_idle"] == "KeyError" and b["env_same"] is True and b["pool_after_change"] == "RuntimeError"
    infos = _fit_infos()
    for p in ("geodesic", "euclid"):
        got = [float.fromhex(h) for h in b["f"][p]]
        for x, f in zip(infos, got):
            want = _want_fitness(x, p, (4.0, 2.0, 10.0, 4.0, 2.0))
            assert abs(f - want) < 1e-12, (p, x, f, want)
        assert min(got) >= 1.0 - 1e-12, min(got)                            # sàn 0,01 không bao giờ cắt
        assert got[-2] == got[-1] == 1.0, got[-2:]                          # xấu nhất (va chạm / hết giờ) = 10 - 9
    s = b["sensor"]["waffle_v2"]
    assert list(s)[:len(OLD_V2_KEYS)] == OLD_V2_KEYS and \
        (s["w_collision"], s["w_near"], s["f_offset"], s["w_timeout"], s["w_idle"], s["idle_v"]) == \
        (4.0, 2.0, 10.0, 4.0, 2.0, 0.02), s
    e = b["eps"]
    for tag in FIT_EPISODES:
        assert e[tag]["same"], (tag, e[tag])
    r = {tag: e[tag]["ref"] for tag in FIT_EPISODES}
    # đứng yên / quay tại chỗ / 0,013 m/s: hết giờ, mọi bước đứng yên; 0,026 m/s: hết giờ, không bước nào đứng yên
    for tag in ("dung_yen", "quay", "cham_0013", "vua_0026"):
        assert r[tag]["steps"] == 1000 and not r[tag]["success"] and not r[tag]["collision"], (tag, r[tag])
        assert r[tag]["near_steps"] == 0, (tag, r[tag])
    assert r["dung_yen"]["idle_steps"] == r["quay"]["idle_steps"] == r["cham_0013"]["idle_steps"] == 1000
    assert r["vua_0026"]["idle_steps"] == 0 and r["thang"]["idle_steps"] == 0 and r["thang"]["success"], r
    assert r["dung_yen"]["fitness"] == 10.0 - 4.0 - 2.0, r["dung_yen"]                  # = 4
    assert r["quay"]["fitness"] == 10.0 - 4.0 - 2.0 - 1.0, r["quay"]                    # xoay mọi bước: thêm -1
    prog = (6.0 - math.hypot(8.0 - r["cham_0013"]["final_pos"][0], 5.0 - r["cham_0013"]["final_pos"][1])) / 6.0
    assert abs(r["cham_0013"]["fitness"] - (prog - 4.0 - 2.0 + 10.0)) < 1e-9, r["cham_0013"]
    prog = (6.0 - math.hypot(8.0 - r["vua_0026"]["final_pos"][0], 5.0 - r["vua_0026"]["final_pos"][1])) / 6.0
    assert abs(r["vua_0026"]["fitness"] - (prog - 4.0 + 10.0)) < 1e-9, r["vua_0026"]


def test_v2_fitness_env_defaults_and_validation():
    """Không đặt biến: hằng = 8, 5, 14, 0, 0; summary và dict kết quả y như đợt 12 (không có idle_steps). Giá trị sai,
    tên NEAT_V2_* lạ: báo lỗi lúc import. Tắt cờ: NEAT_V2_* bị bỏ qua (fitness cũ)."""
    from src.env import kinematics as KM
    from src.neat_engine import evaluator as EV
    assert KM.WAFFLE_V2_FITNESS == KM.WAFFLE_V2_FITNESS_DEFAULT == (8.0, 5.0, 14.0, 0.0, 0.0)
    assert not KM.WAFFLE_V2_FITNESS_CUSTOM and (EV.W_TIMEOUT, EV.W_IDLE, EV.F_OFFSET) == (0.0, 0.0, 14.0)
    assert list(KM.sensor_summary()["waffle_v2"]) == OLD_V2_KEYS
    ref, got = per_episode_and_batch(const_mlp(-10.0, 0.0), OPEN_BOX)
    assert ref == got and list(ref) == ["fitness", "success", "collision", "steps", "final_pos", "length", "l_opt",
                                        "near_steps"], ref
    env, _ = env_for(OPEN_BOX["segments"])
    env.reset()
    _, _, _, _, info = env.step(np.array([-1.0, 0.0], dtype=np.float32))
    assert info["idle_steps"] == 1 and list(info)[-2:] == ["near_steps", "idle_steps"], info
    env.close()
    v = np.array([0.0, 0.0199, -0.0199, 0.02, -0.02, 0.0201, 0.13], dtype=np.float32)
    assert KM.waffle_idle(np, v).tolist() == [True, True, True, False, False, False, False]
    for extra in ({"NEAT_V2_COLL": "abc"}, {"NEAT_V2_NEAR": "-1"}, {"NEAT_V2_OFFSET": "inf"}, {"NEAT_V2_IDLE": "nan"},
                  {"NEAT_V2_COLLISION": "2"}):
        r = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", "import src.env.kinematics"], cwd=str(ROOT),
                           env=_sub_env(dict(V2_ENV, **extra)), capture_output=True, text=True, encoding="utf-8")
        assert r.returncode != 0 and "ValueError" in r.stderr, (extra, r.returncode, r.stderr[-300:])
    code = ("import src.env.kinematics as K, src.neat_engine.evaluator as E; "
            "print(K.WAFFLE_V2_FITNESS, E.W_COLLISION, E.W_NEAR, E.F_OFFSET, E.W_TIMEOUT, E.W_IDLE)")
    r = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", code], cwd=str(ROOT),
                       env=_sub_env(dict(V2_ENV, NEAT_WAFFLE_V2="0", NEAT_V2_COLL="5", NEAT_V2_FOO="1")),
                       capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0 and r.stdout.split() == ["(8.0,", "5.0,", "14.0,", "0.0,", "0.0)", "2.0", "0.0", "3.0",
                                                      "0.0", "0.0"], (r.stdout, r.stderr[-300:])
    r = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", code], cwd=str(ROOT),
                       env=_sub_env(dict(V2_ENV, NEAT_V2_COLL="", NEAT_V2_IDLE="1.5")), capture_output=True, text=True,
                       encoding="utf-8")
    assert r.returncode == 0 and r.stdout.split()[:5] == ["(8.0,", "5.0,", "14.0,", "0.0,", "1.5)"], (r.stdout, r.stderr)


def test_v2_near_miss_rule_and_episode_count():
    from src.env import kinematics as KM
    from src.env.lidar import FastLiDAR2D
    R = KM.LIDAR_MAX_RANGE
    d = np.array([0.25, 0.30, 0.3076, 0.3078, 0.35, 3.0, 10.0])
    prox = np.zeros((len(d), 12), dtype=np.float32)
    prox[:, 3] = (1.0 - np.minimum(d, R) / R).astype(np.float32)
    got = KM.waffle_near_miss(np, prox)
    assert got.tolist() == [True, True, True, False, False, False, False], got
    assert not KM.waffle_near_miss(np, np.zeros((1, 12), np.float32))[0]
    # lượt thật: đi thẳng về phía tường x = 4; đếm tay bằng khoảng cách quạt float64 từ tâm thân ở mỗi bước
    m = {"segments": [[[4.0, 2.0], [4.0, 8.0]]], "start": [2.0, 5.0], "goal": [9.0, 5.0], "start_heading": 0.0}
    from src.env.robot_env import RobotNavEnv
    env = RobotNavEnv(map_data=m)
    env.reset()
    lid = FastLiDAR2D(12, R, "sector", "")
    manual, info, done = 0, {}, False
    while not done:
        _, _, term, trunc, info = env.step(np.array([1.0, 0.0], dtype=np.float32))
        dmin = float(np.min(lid.sector_distances(env.body_center(), env.theta, env.segments)))
        manual += (dmin - 0.2077) < 0.10
        done = term or trunc
    env.close()
    assert info["is_collision"] and info["near_steps"] == manual > 0, (info, manual)


# ── APF: lệnh vật lý giữ như cũ ──────────────────────────────────────────────
def test_v2_apf_keeps_physical_command():
    from src.baselines.apf import APFController
    from src.env.kinematics import waffle_command
    apf = APFController()
    rng = np.random.default_rng(5)
    for _ in range(300):
        obs = np.concatenate([rng.uniform(0.0, 1.0, 12) * (rng.uniform(size=12) < 0.4), rng.uniform(0, 1, 1),
                              (lambda t: [math.sin(t), math.cos(t)])(rng.uniform(-math.pi, math.pi)),
                              rng.uniform(-1, 1, 2)]).astype(np.float32)
        o1, o2 = apf.activate(obs.tolist())
        # bản cũ: speed = o1_cũ; tái dựng speed từ cùng phép rồi so v_c vật lý
        n = 12
        f = np.array([obs[n + 2], obs[n + 1]], dtype=np.float64)
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
        for i, p in enumerate(obs[:n].astype(np.float64)):
            if p > 0.01:
                dist = (1.0 - p) * 3.5
                if dist < 1.0:
                    mag = 0.5 * (1.0 / max(dist, 0.05) - 1.0)
                    f[0] -= mag * np.cos(ang[i])
                    f[1] -= mag * np.sin(ang[i])
        speed = float(np.clip(f[0] * 0.5, -1.0, 1.0))
        assert abs(0.13 * (1.0 + o1) - 0.26 * max(speed, 0.0)) < 1e-12, (o1, speed)
        assert abs(o2 - float(np.clip(f[1] * 0.5, -1.0, 1.0))) < 1e-12
        # (v, w) vật lý sau kẹp bánh: bản 2 với (o1, o2) so với ánh xạ cũ v_c = 0,26 max(speed, 0) với (speed, o2)
        v_new, w_new = waffle_command(np, np.array([[o1, o2]], dtype=np.float32))
        s32, t32 = F32(speed), F32(min(max(F32(o2), F32(-1.0)), F32(1.0)))
        vc = F32(0.26) * (s32 if s32 > F32(0.0) else F32(0.0))
        wc = F32(1.82) * t32
        vl = min(max(vc - wc * F32(0.1435), F32(-0.26669137)), F32(0.26669137))
        vr = min(max(vc + wc * F32(0.1435), F32(-0.26669137)), F32(0.26669137))
        v_old, w_old = (vl + vr) / F32(2.0), (vr - vl) / F32(0.287)
        assert abs(float(v_new[0]) - float(v_old)) < 1e-6 and abs(float(w_new[0]) - float(w_old)) < 1e-5, \
            (speed, o1, o2, v_new, v_old, w_new, w_old)


# ── 9. chọn champion ─────────────────────────────────────────────────────────
def test_v2_candidate_pool_and_final_selection():
    from src.neat_engine.champion_pool import CandidatePool, select_final
    pool = CandidatePool(10)
    made = []

    def mk(tag):
        def f():
            made.append(tag)
            return {"tag": tag}
        return f
    keys = [(0.5, 10.0), (0.6, 9.0), (0.6, 9.5), (0.4, 20.0), (0.6, 9.5)]
    for i, k in enumerate(keys):
        assert pool.offer(f"u{i}", k, mk(i), {"generation": 10 * (i + 1)})
    assert not pool.offer("u1", (0.99, 99.0), mk("dup"), {})                    # cùng uid: bỏ
    assert [it["meta"]["generation"] for it in pool.items] == [30, 50, 20, 10, 40]   # khóa giảm, hòa giữ thứ tự vào
    for i in range(5, 12):
        pool.offer(f"u{i}", (0.1 * (i - 4), 1.0), mk(i), {"generation": 10 * (i + 1)})
    assert len(pool) == 10
    worst = pool.items[-1]["key"]
    assert not pool.offer("x", worst, mk("x"), {}) and "x" not in made          # bằng khóa tệ nhất khi đầy: bỏ
    assert "dup" not in made
    keys_now = [it["key"] for it in pool.items]
    assert keys_now == sorted(keys_now, reverse=True)
    # chọn cuối: SR gộp cao nhất, hòa thì fitness, vẫn hòa thì ứng viên đứng trước
    def res(sr_hits, fit, n=200):
        return [{"success": i < sr_hits, "fitness": fit} for i in range(n)]
    results = [res(100, 5.0) for _ in pool.items]
    results[3] = res(120, 1.0)
    results[6] = res(120, 2.0)
    results[8] = res(120, 2.0)
    best, table = select_final(pool, results, 50)
    assert best == 6 and table[6]["rescore_sr"] == 0.6 and table[6]["rank_val"] == 7
    assert table[0]["n_rescore"] == 200 and "generation" in table[0]
    try:
        select_final(pool, results[:-1], 50)
    except ValueError:
        pass
    else:
        raise AssertionError("thiếu kết quả phải báo lỗi")


def test_v2_runner_final_selection_end_to_end():
    """NEATRunner 2 thế hệ (quần thể nhỏ, BARN, backend batch): summary có champion_select, champion là ứng viên được
    chọn, chấm lại val khớp số val lúc kiểm, không đụng tập test."""
    import pickle
    import tempfile
    from src.neat_engine.runner import NEATRunner
    cfg = (ROOT / "configs" / "neat_recurrent_v2.ini").read_text(encoding="utf-8").replace(
        "pop_size                = 150", "pop_size                = 12")
    with tempfile.TemporaryDirectory() as d:
        cpath = Path(d) / "cfg.ini"
        cpath.write_text(cfg, encoding="utf-8")
        r = NEATRunner(cpath, ROOT / "data" / "maps_barn", Path(d) / "out", use_novelty=False, use_curriculum=False,
                       max_generations=2, maps_per_eval=4, levels=(1,), verbose=False, backend="batch",
                       geo_cache_dir=os.environ.get("NEAT_GEO_CACHE"))
        champ = r.run()
        s = json.loads((Path(d) / "out" / "summary.json").read_text(encoding="utf-8"))
        cs = s["champion_select"]
        assert cs["n_val"] == 50 and cs["n_train"] == 150 and 1 <= cs["n_candidates"] <= 10, cs
        assert cs["val_consistent"] is True, cs
        chosen = cs["candidates"][cs["chosen_index"]]
        assert champ.key == chosen["genome_key"] and s["champion_generation"] == chosen["generation"]
        with open(Path(d) / "out" / "champion_genome.pkl", "rb") as f:
            assert pickle.load(f).key == champ.key
        best_key = max((c["rescore_sr"], c["rescore_fitness"]) for c in cs["candidates"])
        assert (chosen["rescore_sr"], chosen["rescore_fitness"]) == best_key


# ── chạy ─────────────────────────────────────────────────────────────────────
def _tests():
    return [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]


def inner():
    from src.console import utf8_stdout
    utf8_stdout()
    rows = []
    for name, fn in _tests():
        try:
            fn()
            rows.append({"test": name, "ok": True})
        except Exception as e:  # noqa: BLE001
            import traceback
            rows.append({"test": name, "ok": False, "error": repr(e)[:1500], "trace": traceback.format_exc()[-1500:]})
    print("@@RESULT@@" + json.dumps(rows, ensure_ascii=False), flush=True)


def main():
    from src.console import utf8_stdout
    utf8_stdout()
    env = _sub_env(V2_ENV)
    for k in ("NEAT_GEO_CACHE",):
        if os.environ.get(k):
            env[k] = os.environ[k]
    r = subprocess.run([sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()), "--inner"], cwd=str(ROOT),
                       env=env, capture_output=True, text=True, encoding="utf-8")
    line = [x for x in r.stdout.splitlines() if x.startswith("@@RESULT@@")]
    if r.returncode != 0 or not line:
        print(f"  FAIL  tiến trình con lỗi (mã {r.returncode}): {r.stderr[-2000:]}")
        sys.exit(1)
    rows = json.loads(line[0][len("@@RESULT@@"):])
    failed = 0
    for row in rows:
        if row["ok"]:
            print(f"  OK    [v2] {row['test']}")
        else:
            failed += 1
            print(f"  FAIL  [v2] {row['test']}: {row['error']}\n{row.get('trace', '')}")
    print(f"\n{len(rows) - failed}/{len(rows)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    if "--inner" in sys.argv:
        inner()
    elif "--fitness-child" in sys.argv:
        _fitness_child()
    else:
        main()

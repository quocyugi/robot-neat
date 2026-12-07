"""
Phần dùng chung của các file kiểm thử (không chứa phép thử nào)
================================================================
Chạy tiến trình con (bỏ biến NEAT_*, python -B -X utf8 ở gốc repo, đọc dòng JSON sau dấu đánh dấu), chạy lần lượt
các hàm test_*, khuôn "phải báo ngoại lệ", nạp script trong scripts/, và công cụ chung của test_waffle.py /
test_waffle_v2.py (bản đồ, FixedMLP ra hằng, so một lượt từng lượt với theo lô, tham chiếu lệnh (v, w)).
Không import src ở cấp module: tiến trình cha của các file kiểm thử Waffle không đọc biến NEAT_* (mỗi cấu hình robot /
cảm biến chạy trong tiến trình con riêng).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
F32 = np.float32
W = 0.26669137                      # trần mỗi bánh Waffle (m/s)


# ── tiến trình con ───────────────────────────────────────────────────────────
def sub_env(extra=None, keep=()) -> dict:
    """Môi trường của tiến trình con: môi trường hiện tại bỏ mọi biến NEAT_* (trừ biến trong keep, nếu có giá trị),
    thêm extra (giữ nguyên cả giá trị rỗng) và PYTHONDONTWRITEBYTECODE=1."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("NEAT_") or (k in keep and v)}
    env.update(extra or {})
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def run_py(args, extra=None, keep=()) -> subprocess.CompletedProcess:
    """python -B -X utf8 <args> ở gốc repo với môi trường sub_env(extra, keep); bắt stdout, stderr (UTF-8)."""
    return subprocess.run([sys.executable, "-B", "-X", "utf8", *map(str, args)], cwd=str(ROOT),
                          env=sub_env(extra, keep), capture_output=True, text=True, encoding="utf-8")


def child_json(args, extra, marker: str, keep=()):
    """(kết quả run_py, JSON ghi sau marker ở dòng stdout đầu tiên bắt đầu bằng marker; None nếu không có dòng đó)."""
    r = run_py(args, extra, keep)
    line = [x for x in r.stdout.splitlines() if x.startswith(marker)]
    return r, (json.loads(line[0][len(marker):]) if line else None)


def assert_import_fails(extra) -> None:
    """Với biến môi trường extra (mọi NEAT_* khác bị bỏ), import src.env.kinematics phải dừng vì ValueError."""
    r = run_py(["-c", "import src.env.kinematics"], extra)
    assert r.returncode != 0 and "ValueError" in r.stderr, (extra, r.returncode, r.stderr[-300:])


# ── chạy các hàm test_* ──────────────────────────────────────────────────────
def collect_tests(namespace: dict, sort: bool = True) -> list:
    """[(tên, hàm)] của các hàm test_* trong namespace (globals() của file kiểm thử): theo tên, hoặc theo thứ tự định
    nghĩa khi sort=False."""
    found = [(k, v) for k, v in namespace.items() if k.startswith("test_") and callable(v)]
    return sorted(found) if sort else found


def run_tests(tests):
    """Chạy lần lượt các (tên, hàm); xong mỗi hàm trả (tên, ngoại lệ hoặc None nếu đạt, số giây chạy hàm)."""
    for name, fn in tests:
        t0 = time.perf_counter()
        try:
            fn()
            err = None
        except Exception as e:  # noqa: BLE001
            err = e
        yield name, err, time.perf_counter() - t0


def result_row(name: str, err) -> dict:
    """Dòng kết quả JSON của một phép thử: {"test", "ok"}; lỗi thì thêm "error" (repr) và "trace" (cắt 1.500 ký tự)."""
    if err is None:
        return {"test": name, "ok": True}
    return {"test": name, "ok": False, "error": repr(err)[:1500],
            "trace": "".join(traceback.format_exception(err))[-1500:]}


def raises(exc, fn, msg: str = ""):
    """fn() phải báo exc; trả ngoại lệ đó để kiểm thêm nội dung. Ngoại lệ kiểu khác đi tiếp như thường."""
    try:
        fn()
    except exc as e:
        return e
    raise AssertionError(msg or f"phải báo {exc.__name__}")


def load_script(name: str):
    """Nạp scripts/<name>.py thành module (không chạy phần __main__) để đọc hằng, hàm của script."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── công cụ của test_waffle.py / test_waffle_v2.py ───────────────────────────
def env_for(segments, start=(2.0, 5.0), heading=0.0, goal=(8.0, 5.0)):
    """(RobotNavEnv, dict bản đồ) với các đoạn, điểm xuất phát (tâm quay), hướng và đích cho trước."""
    from src.env.robot_env import RobotNavEnv
    m = {"segments": [list(map(list, s)) for s in segments], "start": list(start), "goal": list(goal),
         "start_heading": float(heading)}
    return RobotNavEnv(map_data=m), m


def const_mlp(o1_bias, o2_bias):
    """FixedMLP [OBS_DIM, 8, 2] mọi trọng số 0, chỉ bias đầu ra: ra hằng (tanh(2,5 b1), tanh(2,5 b2))."""
    from src.baselines.fixed_ga import FixedMLP
    from src.env.kinematics import OBS_DIM
    net = FixedMLP([OBS_DIM, 8, 2])
    flat = np.zeros(net.num_params)
    flat[-2:] = (o1_bias, o2_bias)
    net.set_params(flat)
    return net


def per_episode_and_batch(policy, m, progress="euclid", key="<tests>/ban_do.json"):
    """(kết quả run_episode, kết quả simulate theo lô) của một bộ điều khiển FixedMLP trên bản đồ m, đặt tạm vào bộ
    đệm bản đồ của parallel dưới khóa giả key (numerics.registered_maps, numerics.run_both: NumPy + HostGeometry với
    LiDAR của robot đang chạy)."""
    from src.batch.numerics import registered_maps, run_both
    from src.batch.policies import MLPPolicy
    with registered_maps({key: (m, None)}):
        ref, got = run_both([(policy, 0, key, progress)], lambda be: (lambda t: MLPPolicy(be, [policy], t)))
    return ref[0], got[0]


def ref_cmd_exact(o1, o2, v2: bool = False):
    """(v, w, bánh trái, bánh phải) bằng số hữu tỉ (Fraction) theo đúng công thức, từ o1, o2 float: tham chiếu độc lập
    (không float32). Tốc độ tiến xin v_c = 0,26 max(o1, 0); Waffle bản 2 (v2=True): v_c = 0,13 (1 + o1)."""
    fr = Fraction
    o1 = min(max(fr(float(o1)), fr(-1)), fr(1))
    o2 = min(max(fr(float(o2)), fr(-1)), fr(1))
    vc = fr("0.13") * (1 + o1) if v2 else fr("0.26") * max(o1, fr(0))
    wc = fr("1.82") * o2
    wm = fr("0.26669137")
    vl = min(max(vc - fr("0.1435") * wc, -wm), wm)
    vr = min(max(vc + fr("0.1435") * wc, -wm), wm)
    return (vl + vr) / 2, (vr - vl) / fr("0.287"), vl, vr


def ref_cmd_f32_scalar(o1, o2):
    """(v, w) float32 bằng phép vô hướng np.float32 (cách viết khác của cùng thứ tự phép trong waffle_command), với
    ánh xạ tốc độ của Waffle bản 1: v_c = 0,26 max(o1, 0)."""
    o1 = min(max(F32(o1), F32(-1.0)), F32(1.0))
    o2 = min(max(F32(o2), F32(-1.0)), F32(1.0))
    vc = F32(0.26) * (o1 if o1 > F32(0.0) else F32(0.0))
    wc = F32(1.82) * o2
    wm = F32(W)
    vl = min(max(vc - wc * F32(0.1435), -wm), wm)
    vr = min(max(vc + wc * F32(0.1435), -wm), wm)
    return (vl + vr) / F32(2.0), (vr - vl) / F32(0.287)

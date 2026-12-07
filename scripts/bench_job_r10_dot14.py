"""Job đợt 14 (ke_hoach_dot14.md): chép từ dot13_barn/scripts/bench_job_r10_dot13.py (sha256 18c167e171e4...), chỉ thêm:
  tên nhánh NS5, NS6               NEAT + novelty (+ khởi đầu cỡ GA, + xen kẽ pha); mục cfgs lấy từ
                                  src/neat_engine/dot14_branches.py của cây mã (= N5 / N6 của đợt 13 + use_novelty=True
                                  như M5 + runner_kwargs novelty_rng="own"). N2, N5, N6, ga_b1 chạy đúng như đợt 13.
                                  job.json thêm khóa "dot14" với nhánh novelty.
  tập test_v14                    nếu --sets có các tập test_v14/level_k thì report thêm "mean_test_v14" (TB không trọng
                                  số SR, CR của các cấp), như "mean_levels_1_4" của test/level_k.
  dòng DONE                       chỉ đổi chữ ghi chú niêm phong (không in SR, như đợt 13).
Phần còn lại như mô tả dưới đây (đợt 13).

Job đợt 13 (ke_hoach_dot13.md): chép từ dot12_barn/scripts/bench_job_r10_barn_v2.py (sha256 4284f94e9f3a...), chỉ thêm:
  tên nhánh N1..N6                các nhánh NEAT mới; mục cfgs lấy từ src/neat_engine/dot13_branches.py của cây mã
                                  (config_file, is_recurrent, use_novelty, use_curriculum, runner_kwargs); runner_kwargs
                                  chuyển thẳng cho NEATRunner (công tắc đợt 13, mặc định tắt). job.json thêm khóa "dot13"
                                  (chỉ với nhánh mới). Chấm test của nhánh mới cũng dừng nếu bộ chấm theo lô phải chạy lại
                                  tác vụ bằng đường từng lượt (fallback_fatal).
  --ga-sigma X                    chỉ với ga_b1 / ga_b2: chuyển cho run_baselines.py thành --mutation-power X (σ đột biến
                                  của GA); job.json ghi "ga_sigma". Không đặt = đúng lệnh đợt 12 (σ 0,02 mặc định).
  niêm phong t100                 log của job không có số chấm test: dòng DONE in số bản đồ đã chấm mỗi tập (không in
                                  SR), run_baselines.py chạy với --khong-in-test (không in bảng chấm test). Khi xong,
                                  job.json ghi thêm "so_ban_do_cham" {tập: số bản đồ} (không có SR); chuỗi và chính job
                                  coi lượt là đã xong khi có test_results.json, test_episodes.json (chỉ kiểm có file, không
                                  mở) và job.json có "ket_thuc" cùng "so_ban_do_cham".
Tên R0, ga_b1, apf không đặt cờ mới thì job chạy đúng như đợt 12 (đường mặc định trùng từng bit các file kết quả; chỉ
phần in ra log và hai khóa mô tả của job.json khác; kiểm ở D13/kiem).

Một job benchmark đợt 12 (robot Waffle bản 2, NEAT_WAFFLE_V2=1, chỉ học BARN). Chép từ
dot11_nhanh/scripts/bench_job_r10_waffle.py (job đợt 11) và chỉ đổi:
  --v2 1|0                        1 (mặc định): đặt NEAT_WAFFLE_V2=1 (chỉ với --robot waffle): lệnh v_c = 0,13 (1 + o1),
                                  thân chữ nhật 0,281 x 0,306 m, phạt va chạm 8 + phạt suýt chạm, 2 đầu vào thêm (v, w của
                                  bước trước; quan sát N + 5 chiều), chọn champion bằng nhóm 10 ứng viên chấm lại trên val +
                                  bản đồ học (NEAT và GA). Config NEAT: <tên>_v2.ini (num_inputs = N + 5). 0: như job đợt 11.
  phép thử robot bản 2            (1; 0) và (1; 1) như cũ (o1 = 1 vẫn là 0,26 m/s); (0; 0) cho v = 0,13 m/s; đứng yên bằng
                                  (-1; 0) tới hết giờ 1.000 bước; quan sát 17 chiều, 2 ô cuối = v / 0,26 và w / 1,82; thân
                                  chữ nhật: tường cách tâm thân 0,17 m ngang thân không chạm, 0,15 m thì chạm.
  hằng fitness bản 2             đặt bằng --env NEAT_V2_COLL=.. NEAT_V2_NEAR=.. NEAT_V2_OFFSET=.. NEAT_V2_TIMEOUT=..
                                  NEAT_V2_IDLE=.. (src/env/kinematics.py; không đặt = mặc định 8, 5, 14, 0, 0 như đợt 12).
                                  job.json ghi "fitness_v2" (mọi hằng mã đã đọc, KM.fitness_v2_summary) và "env" có đủ 5
                                  biến; biến NEAT_V2_* đã đặt mà khác hằng mã đọc được thì thoát mã 9, chưa học gì.
Phần còn lại như mô tả dưới đây (đợt 11).

Một job benchmark đợt 11 bản rút gọn (robot Waffle hoặc robot cũ). Dựa trên SP/round9/bench_job_r9c.py (job E4).

Học, rồi chấm champion một lần trên các tập test của thư mục dữ liệu, như bench_job_r9c.py, với các thay đổi:
  --robot old|waffle              waffle: NEAT_ROBOT=waffle; old: bỏ NEAT_ROBOT (mặc định của mã = robot cũ, hành vi E4)
  --sensor rays:N | sector:N | sector:e32
                                  NEAT_LIDAR_MODE, NEAT_LIDAR_N, NEAT_SECTOR_LAYOUT (chỉ sector:e32 đặt "e32", N = 32;
                                  các kiểu khác bỏ biến này). Config: <tên>.ini khi N = 12, <tên>_n<N>.ini khi N khác 12
                                  (e32: neat_recurrent_n32.ini); kiểm num_inputs = N + 3. Waffle chỉ nhận kiểu sector.
  --backend batch|gpu|cpu         NEAT_EVAL_BACKEND (mặc định batch); NEAT_EVAL_STRICT=1 nếu chưa đặt (tự kiểm của chạy
                                  theo lô không đạt thì job dừng, không lặng lẽ chạy chậm)
  --val-key pooled|per_level, --levels 1,2,.., --maps-per-eval N    như bench_job_r9c.py (kiểm N chia hết số ô)
  --sets auto | a,b,...           tập chấm. auto = các tập mặc định của src/experiments/evaluation.py có trong thư mục
                                  (test/level_1..4, test_barn, test_lehman) + test_barn2 nếu có (P3: test/level_5 trùng
                                  từng byte test_barn nên không chấm lại)
  --protocol P1|P2|P3             nhãn, chỉ ghi vào job.json
  --env KEY=VALUE                 (lặp được) đặt thêm biến môi trường trước khi import src, vd. khi bên cài mô hình
                                  dùng tên biến khác
  --force                         chạy cả khi thư mục lượt đã có test_results.json hợp lệ (mặc định: thoát 0, không đè)
Biến được đặt TRƯỚC khi import src (worker con thừa hưởng). NEAT_GEO_CACHE mặc định KBN/geo_cache (nếu có).
NEAT_JOB_PIN_P=1 (do chain10_waffle.py --pin-p-cores đặt cho job GPU): tự ghim nhân P và tắt EcoQoS (không đổi kết quả).

Thư mục lượt: <out_dir>/seed_<seed> (khác bench_job_r9c.py: ở đó là <out_root>/<name>/seed_<seed>).
Phép thử robot trước khi học (đường từng lượt RobotNavEnv, bản đồ đầu tiên của tập chấm đầu tiên): một bước lệnh (1; 0),
một bước lệnh (1; 1), rồi đứng yên (0; 0) tới hết giờ. Robot cũ: (1; 0) cho v = 0,25 m/s, ω = -1,25 rad/s; hết giờ ở
500 bước. Waffle: (1; 0) cho v = 0,26, ω = 0; (1; 1) cho (v, ω) tính theo công thức kẹp bánh của đặc tả; hết giờ ở
1.000 bước. Thêm: số chiều quan sát = N + 3; nếu mã có mảng cạnh quạt (tên chứa "sector" và "edge") thì kiểm bề rộng
quạt (12 × 30° hoặc 30 × 9° + 2 × 45°). Sai thì thoát mã 9, chưa học gì (vd. tên biến môi trường không khớp mã).
Ghi: job.json (lệnh, biến, mã băm cây mã, python; viết lại khi xong với thời gian chạy), sensor.json (biến, sensor_summary,
     phép thử robot), summary.json, training_history.json, champion (như bench_job_r9c.py), test_results.json (như E4:
     "results" mỗi tập n, SR, CR, timeout, SPL, MTT, cộng mean_levels_1_4; test_barn2 nằm trong "results" và, như E4, cả
     ở mức trên; lehman_per_maze), test_episodes.json (mỗi lượt chấm một dòng). GA / APF: chấm lại champion bằng cùng
     hàm với NEAT (đủ tập, có từng lượt) và đối chiếu với số run_baselines.py tự chấm ("kiem_cham_lai").
Usage: python -u -B -X utf8 bench_job_r10_waffle.py <code_dir> <data_dir> <out_dir> <name> <seed> <workers> <generations>
       [--robot waffle] [--sensor sector:e32] [--backend batch] [--val-key per_level] [--levels 1,2,3,4,5]
       [--maps-per-eval 10] [--sets auto] [--protocol P3] [--env KEY=VALUE] [--force]
name: R0 | M1..M6 | LNS | LNS_ref | N1..N6 | NS5 | NS6 (NEAT runner) | ga_b1 | ga_b2 | apf (scripts/run_baselines.py)
"""
import configparser
import hashlib
import json
import math
import os
import subprocess
import sys
import time

KBN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SETS = ("test/level_1", "test/level_2", "test/level_3", "test/level_4", "test_barn", "test_lehman")
LEHMAN_FILES = {"lehman_medium": "lehman_medium_maze.json", "lehman_hard": "lehman_hard_maze.json"}
BASELINES = ("ga_b1", "ga_b2", "apf")
ROBOTS = ("old", "waffle")
BACKENDS = ("batch", "gpu", "cpu")
ENV_KEYS = ("NEAT_ROBOT", "NEAT_LIDAR_MODE", "NEAT_LIDAR_N", "NEAT_SECTOR_LAYOUT", "NEAT_EVAL_BACKEND", "NEAT_EVAL_STRICT",
            "NEAT_GEO_CACHE", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PYTHONDONTWRITEBYTECODE",
            "NEAT_JOB_PIN_P", "NEAT_WAFFLE_V2", "NEAT_V2_COLL", "NEAT_V2_NEAR", "NEAT_V2_OFFSET", "NEAT_V2_TIMEOUT",
            "NEAT_V2_IDLE")
# Waffle (đặc tả rút gọn): v_c = 0,26·max(o1; 0), ω_c = 1,82·o2, bánh ±0,26669 m/s, nửa khoảng cách bánh 0,1435 m
W_V, W_OM, W_HALF, W_SEP, W_WHEEL = 0.26, 1.82, 0.1435, 0.287, 0.26669
DT = 0.1


def usage(msg):
    print(f"LỖI: {msg}\n\n{__doc__}", flush=True)
    sys.exit(2)


def parse(argv):
    args = list(argv)
    if any(a in ("-h", "--help") for a in args):
        print(__doc__)
        sys.exit(0)
    opts = {"--val-key": "pooled", "--levels": None, "--maps-per-eval": "8", "--sensor": "rays:12", "--robot": "old",
            "--backend": "batch", "--sets": "auto", "--protocol": None, "--v2": "1", "--ga-sigma": None}
    extra_env, force = [], False
    i = 0
    rest = []
    while i < len(args):
        a = args[i]
        if a in opts:
            if i + 1 >= len(args):
                usage(f"thiếu giá trị cho {a}")
            opts[a] = args[i + 1]
            i += 2
        elif a == "--env":
            if i + 1 >= len(args) or "=" not in args[i + 1]:
                usage("--env cần KEY=VALUE")
            extra_env.append(args[i + 1].split("=", 1))
            i += 2
        elif a == "--force":
            force = True
            i += 1
        elif a.startswith("--"):
            usage(f"tham số lạ {a}")
        else:
            rest.append(a)
            i += 1
    if len(rest) != 7:
        usage(f"cần 7 tham số vị trí, có {len(rest)}: {rest}")
    sensor = opts["--sensor"].strip().lower()
    mode, _, nstr = sensor.partition(":")
    layout = ""
    if mode == "sector" and nstr == "e32":
        n, layout = 32, "e32"
    else:
        try:
            n = int(nstr)
        except ValueError:
            usage(f"--sensor {opts['--sensor']} sai (rays:N | sector:N | sector:e32)")
    if mode not in ("rays", "sector") or n < 1 or (mode == "sector" and n < 2):
        usage(f"--sensor {opts['--sensor']} sai")
    if opts["--robot"] not in ROBOTS:
        usage(f"--robot {opts['--robot']}: chỉ nhận {ROBOTS}")
    if opts["--robot"] == "waffle" and mode != "sector":
        usage("robot waffle chỉ dùng kiểu sector (sector:12 hoặc sector:e32)")
    if opts["--backend"] not in BACKENDS:
        usage(f"--backend {opts['--backend']}: chỉ nhận {BACKENDS}")
    if opts["--val-key"] not in ("pooled", "per_level"):
        usage("--val-key chỉ nhận pooled | per_level")
    if opts["--v2"] not in ("0", "1"):
        usage("--v2 chỉ nhận 1 | 0")
    if opts["--v2"] == "1" and opts["--robot"] != "waffle":
        usage("--v2 1 chỉ dùng với --robot waffle")
    if opts["--ga-sigma"] is not None:                 # đợt 13: σ đột biến của GA (chỉ ga_b1 / ga_b2)
        try:
            sig = float(opts["--ga-sigma"])
        except ValueError:
            usage(f"--ga-sigma {opts['--ga-sigma']}: phải là số")
        if not (sig > 0 and math.isfinite(sig)):
            usage("--ga-sigma phải > 0")
        if len(rest) >= 4 and rest[3] not in ("ga_b1", "ga_b2"):
            usage(f"--ga-sigma chỉ dùng với ga_b1 / ga_b2, không với {rest[3]}")
    return rest, opts, mode, n, layout, extra_env, force


def set_env(robot, mode, n, layout, backend, extra_env, v2):
    """Biến của robot, cảm biến, backend: đặt trước khi import src (một chỗ duy nhất, dễ đổi tên khi cần)."""
    env = os.environ
    if robot == "waffle":
        env["NEAT_ROBOT"] = "waffle"
    else:
        env.pop("NEAT_ROBOT", None)                 # mặc định của mã = robot cũ (E4)
    if v2:
        env["NEAT_WAFFLE_V2"] = "1"                 # Waffle bản 2 (đợt 12)
    else:
        env.pop("NEAT_WAFFLE_V2", None)
    env["NEAT_LIDAR_MODE"], env["NEAT_LIDAR_N"] = mode, str(n)
    if layout:
        env["NEAT_SECTOR_LAYOUT"] = layout
    else:
        env.pop("NEAT_SECTOR_LAYOUT", None)
    env["NEAT_EVAL_BACKEND"] = backend
    env.setdefault("NEAT_EVAL_STRICT", "1")
    geo = os.path.join(KBN, "geo_cache")
    if "NEAT_GEO_CACHE" not in env and os.path.isdir(geo):
        env["NEAT_GEO_CACHE"] = geo
    for k, v in extra_env:
        env[k] = v
    return {k: env.get(k) for k in list(ENV_KEYS) + [k for k, _ in extra_env]}


def pin_p_cores():
    """NEAT_JOB_PIN_P=1 (chain10_waffle.py --pin-p-cores, job GPU): ghim tiến trình này vào nhân P (logical 0-11 của
    i5-14400F) và tắt EcoQoS, như ra_soat_gpu/do/2_lat_the_he.py. Không đổi kết quả, chỉ đổi chỗ chạy. Trả mô tả."""
    if os.environ.get("NEAT_JOB_PIN_P") != "1" or os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetProcessAffinityMask.argtypes = (wintypes.HANDLE, ctypes.c_size_t)
    k32.SetProcessAffinityMask.restype = wintypes.BOOL
    k32.SetProcessInformation.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    k32.SetProcessInformation.restype = wintypes.BOOL

    class PPTS(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]
    h = k32.GetCurrentProcess()
    st = PPTS(1, 0x1, 0x0)
    eco = bool(k32.SetProcessInformation(h, 4, ctypes.byref(st), ctypes.sizeof(st)))
    aff = bool(k32.SetProcessAffinityMask(h, 0x0FFF))
    return {"ecoqos_off": eco, "affinity_0x0FFF": aff}


def tree_sha256(code):
    """Băm cây mã (src, configs, scripts; bỏ __pycache__, .pyc): sha256 của danh sách (đường tương đối, sha256 file)."""
    h, count = hashlib.sha256(), 0
    for sub in ("src", "configs", "scripts"):
        root = os.path.join(code, sub)
        items = []
        for d, dirs, files in os.walk(root):
            dirs[:] = sorted(x for x in dirs if x != "__pycache__")
            for fn in files:
                if not fn.endswith(".pyc"):
                    p = os.path.join(d, fn)
                    items.append((os.path.relpath(p, code).replace("\\", "/"), p))
        for rel, p in sorted(items):
            with open(p, "rb") as f:
                h.update(rel.encode("utf-8") + b"\0" + hashlib.sha256(f.read()).hexdigest().encode() + b"\n")
            count += 1
    return h.hexdigest(), count


def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def choose_sets(data_dir, spec_sets):
    from pathlib import Path

    def maps_of(name):                                  # như evaluation.find_sets: sorted(glob), resolve()
        return [str(p.resolve()) for p in sorted((Path(data_dir) / name).glob("*.json"))]
    if spec_sets == "auto":
        names = [s for s in DEFAULT_SETS if maps_of(s)] + (["test_barn2"] if maps_of("test_barn2") else [])
    else:
        names = [s.strip() for s in spec_sets.split(",") if s.strip()]
        empty = [s for s in names if not maps_of(s)]
        if empty:
            usage(f"--sets: tập không có bản đồ trong {data_dir}: {empty}")
    if not names:
        usage(f"không thấy tập test nào trong {data_dir}")
    return {s: maps_of(s) for s in names}


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def run_done(run_dir):
    """Đợt 13: lượt đã xong khi có test_results.json và test_episodes.json (chỉ kiểm có file, không mở: t100 niêm
    phong) và job.json có "ket_thuc" cùng "so_ban_do_cham" (ghi sau hai file test, không có SR)."""
    if not all(os.path.isfile(os.path.join(run_dir, fn)) for fn in ("test_results.json", "test_episodes.json")):
        return False
    try:
        with open(os.path.join(run_dir, "job.json"), encoding="utf-8") as f:
            job = json.load(f)
        return bool(job.get("ket_thuc")) and isinstance(job.get("so_ban_do_cham"), dict) and bool(job["so_ban_do_cham"])
    except (OSError, ValueError, AttributeError):
        return False


def config_inputs(path):
    cp = configparser.ConfigParser()
    cp.read(path, encoding="utf-8")
    return int(cp["DefaultGenome"]["num_inputs"])


def waffle_expect(o1, o2, v2=False):
    """(v, ω) của Waffle theo đặc tả rút gọn (kẹp riêng từng bánh), tính bằng float64; v2: v_c = 0,13 (1 + o1)."""
    vc, wc = (0.13 * (1.0 + min(max(o1, -1.0), 1.0)) if v2 else W_V * max(o1, 0.0)), W_OM * o2
    vl = min(max(vc - W_HALF * wc, -W_WHEEL), W_WHEEL)
    vr = min(max(vc + W_HALF * wc, -W_WHEEL), W_WHEEL)
    return (vl + vr) / 2.0, (vr - vl) / W_SEP


def sector_widths_deg(arr):
    """Bề rộng (độ) các quạt từ mảng cạnh, None nếu không đọc được. Nhận dạng (N, 2) [cạnh đầu, cạnh cuối] hoặc (N,)
    cạnh dưới của từng quạt như lidar.py của E4 (quạt i từ cạnh i tới cạnh i + 1, quạt cuối khép về cạnh 0); bề rộng lấy
    theo mod 360° nên -180° và 180° như nhau. Đơn vị: radian nếu mọi giá trị trong ±2π, nếu không thì độ."""
    import numpy as np
    try:
        a = np.asarray(arr, dtype=float)
    except (TypeError, ValueError):
        return None
    if a.size < 2 or not np.all(np.isfinite(a)):
        return None
    full = 2 * math.pi if np.max(np.abs(a)) <= 2 * math.pi + 1e-6 else 360.0
    if a.ndim == 2 and a.shape[1] == 2:
        w = np.mod(a[:, 1] - a[:, 0], full)
    elif a.ndim == 1:
        w = np.mod(np.diff(np.concatenate([a, a[:1]])), full)
    else:
        return None
    if full != 360.0:
        w = np.degrees(w)
    return [round(float(x), 6) for x in w]


def find_sector_edges(env):
    """Tìm mảng cạnh quạt trong src.env.kinematics, src.env.lidar và đối tượng LiDAR của env (tên chứa sector và edge)."""
    import importlib
    found = {}
    sources = []
    for mod in ("src.env.kinematics", "src.env.lidar"):
        try:
            sources.append((mod, importlib.import_module(mod)))
        except ImportError:
            pass
    lid = getattr(env, "_lidar", None)
    if lid is not None:
        sources.append(("env._lidar", lid))
    for label, obj in sources:
        for name in dir(obj):
            low = name.lower()
            if "sector" in low and "edge" in low:
                try:
                    val = getattr(obj, name)
                except Exception:  # noqa: BLE001
                    continue
                if callable(val):
                    continue
                w = sector_widths_deg(val)
                if w is not None:
                    found[f"{label}.{name}"] = w
    return found


def robot_probe(robot, n, layout, first_map, v2=False):
    """Phép thử robot trên đường từng lượt; trả dict kết quả (ok, lý do)."""
    import numpy as np
    from src.env import kinematics as KM
    from src.env.robot_env import RobotNavEnv
    with open(first_map, encoding="utf-8") as f:
        m = json.load(f)
    out = {"map": os.path.basename(first_map), "robot": robot, "v2": v2, "loi": []}
    obs_dim = getattr(KM, "OBS_DIM", None)
    out["OBS_DIM"] = obs_dim
    want_dim = n + 5 if v2 else n + 3
    if bool(getattr(KM, "WAFFLE_V2", False)) != v2:
        out["loi"].append(f"KM.WAFFLE_V2 = {getattr(KM, 'WAFFLE_V2', None)}, cần {v2}")
    if obs_dim != want_dim:
        out["loi"].append(f"OBS_DIM = {obs_dim}, cần {want_dim}")
    env = RobotNavEnv(map_data=m)

    def one_step(action):
        obs, _ = env.reset()
        p0, t0 = np.array(env.pos, dtype=float).copy(), float(env.theta)
        env.step(np.array(action, dtype=np.float32))
        p1, t1 = np.array(env.pos, dtype=float), float(env.theta)
        return len(obs), float(np.linalg.norm(p1 - p0)) / DT, (t1 - t0) / DT

    obs_len, v10, w10 = one_step([1.0, 0.0])
    out["obs_len"] = obs_len
    if obs_len != want_dim:
        out["loi"].append(f"quan sát {obs_len} chiều, cần {want_dim}")
    _, v11, w11 = one_step([1.0, 1.0])
    if robot == "waffle":
        exp10, exp11, exp_steps = waffle_expect(1.0, 0.0, v2), waffle_expect(1.0, 1.0, v2), 1000
    else:
        exp10, exp11, exp_steps = (0.25, -1.25), (0.5, 0.0), 500
    out["lenh_1_0"] = {"v": round(v10, 6), "omega": round(w10, 6), "can": [round(x, 6) for x in exp10]}
    out["lenh_1_1"] = {"v": round(v11, 6), "omega": round(w11, 6), "can": [round(x, 6) for x in exp11]}
    checks = [("(1; 0)", (v10, w10), exp10), ("(1; 1)", (v11, w11), exp11)]
    if v2:
        _, v00, w00 = one_step([0.0, 0.0])
        out["lenh_0_0"] = {"v": round(v00, 6), "omega": round(w00, 6), "can": [0.13, 0.0]}
        checks.append(("(0; 0)", (v00, w00), (0.13, 0.0)))
    for tag, (v, w), (ev, ew) in checks:
        if abs(v - ev) > 1e-3 or abs(w - ew) > 1e-3:
            out["loi"].append(f"lệnh {tag}: v {v:.5f}, ω {w:.5f}; cần v {ev:.5f}, ω {ew:.5f}")
    if v2:
        probe_v2(env, out)
    env.reset()
    steps, info, done = 0, {}, False
    stand = [-1.0, 0.0] if v2 else [0.0, 0.0]          # bản 2: o1 = -1 mới là đứng yên
    out["lenh_dung_yen"] = stand
    while not done and steps < 5000:
        _, _, term, trunc, info = env.step(np.array(stand, dtype=np.float32))
        steps += 1
        done = term or trunc
    out["dung_yen"] = {"buoc": steps, "va_cham": bool(info.get("is_collision")), "toi_dich": bool(info.get("is_success")),
                       "can": exp_steps}
    if steps != exp_steps or info.get("is_collision") or info.get("is_success"):
        out["loi"].append(f"đứng yên: dừng ở bước {steps} (va chạm {info.get('is_collision')}), cần hết giờ ở {exp_steps}")
    edges = find_sector_edges(env)
    out["canh_quat"] = edges
    if edges:
        want = sorted([9.0] * 30 + [45.0] * 2) if layout == "e32" else sorted([360.0 / n] * n)
        for name, w in edges.items():
            if len(w) == n and sorted(round(x, 3) for x in w) != [round(x, 3) for x in want]:
                out["loi"].append(f"{name}: bề rộng quạt {w} không khớp {'e32' if layout else f'{n} quạt đều'}")
    env.close()
    out["ok"] = not out["loi"]
    return out


def probe_v2(env, out):
    """Phép thử riêng của bản 2: 2 ô cuối của quan sát (v / 0,26; w / 1,82), thân chữ nhật (ngang, trước, sau)."""
    import numpy as np
    from src.env.robot_env import RobotNavEnv
    obs, _ = env.reset()
    th0 = float(env.theta)
    o2, _, _, _, _ = env.step(np.array([0.5, -0.4], dtype=np.float32))
    v = float(np.linalg.norm(env.trajectory[-1] - env.trajectory[-2])) / DT
    w = (float(env.theta) - th0) / DT
    out["o_them"] = {"reset": [float(obs[-2]), float(obs[-1])], "sau_buoc": [float(o2[-2]), float(o2[-1])],
                     "v_that": round(v, 6), "w_that": round(w, 6)}
    if obs[-2] != 0.0 or obs[-1] != 0.0:
        out["loi"].append(f"2 ô cuối của quan sát lúc reset khác 0: {obs[-2:]}")
    if abs(float(o2[-2]) * W_V - v) > 1e-5:
        out["loi"].append(f"ô v / 0,26 = {float(o2[-2])} không khớp v thật {v}")
    if abs(float(o2[-1]) * W_OM - w) > 1e-4:
        out["loi"].append(f"ô w / 1,82 = {float(o2[-1])} không khớp w thật {w}")
    # thân chữ nhật: tâm quay (5,064; 5), hướng 0 -> tâm thân (5; 5) (lùi 0,064 m), thân x ∈ [4,8595; 5,1405],
    # y ∈ [4,847; 5,153]. Tường ngang thân cách tâm thân 0,17 / 0,15 m; tường trước 5,16 / 5,13; tường sau 4,84 / 4,87
    # (sai nửa dài 0,1405 hay sai chiều lùi 0,064 m thì ít nhất một ca trước / sau đổi kết quả)
    res = {}
    walls = [("ngang 0,17", [[1.0, 5.17], [9.0, 5.17]], False), ("ngang 0,15", [[1.0, 5.15], [9.0, 5.15]], True),
             ("trước 5,16", [[5.16, 3.0], [5.16, 7.0]], False), ("trước 5,13", [[5.13, 3.0], [5.13, 7.0]], True),
             ("sau 4,84", [[4.84, 3.0], [4.84, 7.0]], False), ("sau 4,87", [[4.87, 3.0], [4.87, 7.0]], True)]
    for tag, seg, want in walls:
        m = {"segments": [seg], "start": [5.064, 5.0], "goal": [9.0, 9.0], "start_heading": 0.0}
        e = RobotNavEnv(map_data=m)
        e.reset()
        got = bool(e.body_collides_v2())
        e.close()
        res[tag] = got
        if got != want:
            out["loi"].append(f"thân chữ nhật: tường {tag} m, va chạm {got}, cần {want}")
    out["than_chu_nhat"] = res


def score_sets(spec, sets, workers, fallback_fatal=False):
    """= src/experiments/evaluation.py evaluate_sets (cùng tác vụ, cùng opts, cùng summarize) + trả từng lượt.
    Đợt 13: fallback_fatal=True (nhánh mới) thì báo lỗi nếu bộ chấm theo lô phải chạy lại tác vụ bằng đường từng lượt."""
    import numpy as np
    from src.neat_engine.parallel import make_evaluator, summarize
    ev = make_evaluator(workers)                       # backend theo NEAT_EVAL_BACKEND
    opts = {"progress": "euclid"}
    tasks, owners = [], []
    for name, paths in sets.items():
        for p in paths:
            tasks.append((spec, [p], opts))
            owners.append((name, p))
    try:
        flat = [res[0] for res in ev.map(tasks)]
        backend = getattr(ev, "backend", "cpu")
        if fallback_fatal:
            st = getattr(ev, "stats", None)
            nfb = int(st.get("fallback_tasks", 0)) if isinstance(st, dict) else 0
            if nfb > 0:
                raise RuntimeError(f"fallback_fatal: {nfb} tác vụ chấm test không chạy được theo lô")
    finally:
        ev.close()
    report = {}
    for name in sets:
        rows = [r for r, (o, _) in zip(flat, owners) if o == name]
        s = summarize(rows)
        s.pop("mean_fitness", None)
        report[name] = s
    levels = [k for k in report if k.startswith("test/level_")]
    if levels:
        report["mean_levels_1_4"] = {"SR": round(float(np.mean([report[k]["SR"] for k in levels])), 4),
                                     "CR": round(float(np.mean([report[k]["CR"] for k in levels])), 4)}
    v14 = [k for k in report if k.startswith("test_v14/level_")]      # đợt 14: tập test mới, TB không trọng số
    if v14:
        report["mean_test_v14"] = {"SR": round(float(np.mean([report[k]["SR"] for k in v14])), 4),
                                   "CR": round(float(np.mean([report[k]["CR"] for k in v14])), 4),
                                   "levels": sorted(v14)}
    episodes = []
    for r, (o, p) in zip(flat, owners):
        row = {"set": o, "map": os.path.basename(p)}
        for k, v in r.items():
            row[k] = list(v) if isinstance(v, tuple) else v
        episodes.append(row)
    return report, episodes, backend


def lehman_per_maze(episodes):
    out = {}
    for key, fn in LEHMAN_FILES.items():
        rows = [e for e in episodes if e["set"] == "test_lehman" and e["map"] == fn]
        if rows:
            out[key] = float(rows[0]["success"])
    return out


def main():
    t_start = time.time()
    args, opts, mode, n, layout, extra_env, force = parse(sys.argv[1:])
    code, data_dir, out_dir, name, seed, workers, gens = args
    seed, workers, gens = int(seed), int(workers), int(gens)
    code, data_dir, out_dir = (os.path.abspath(p) for p in (code, data_dir, out_dir))
    robot, backend = opts["--robot"], opts["--backend"]
    if not os.path.isdir(os.path.join(code, "src")):
        usage(f"{code} không có src")
    if not os.path.isdir(data_dir):
        usage(f"không có thư mục dữ liệu {data_dir}")
    run_dir = os.path.join(out_dir, f"seed_{seed}")
    if run_done(run_dir) and not force:
        print(f"ĐÃ CÓ KẾT QUẢ ở {run_dir}; không chạy lại (dùng --force để chạy đè)", flush=True)
        return
    v2 = opts["--v2"] == "1"
    env_used = set_env(robot, mode, n, layout, backend, extra_env, v2)    # trước mọi import src
    pinned = pin_p_cores()
    sys.path.insert(0, code)
    os.chdir(code)
    val_key = opts["--val-key"]
    levels = tuple(int(x) for x in opts["--levels"].split(",")) if opts["--levels"] else None
    maps_per_eval = int(opts["--maps-per-eval"])
    n_slots = len(levels) if levels else 4
    if name != "apf" and (maps_per_eval < n_slots or maps_per_eval % n_slots):
        usage(f"--maps-per-eval {maps_per_eval} không chia hết cho {n_slots} ô")
    sets = choose_sets(data_dir, opts["--sets"])
    sensor_label = f"{mode}:{'e32' if layout else n}"
    code_hash, code_files = tree_sha256(code)

    from src.console import utf8_stdout
    utf8_stdout()
    os.makedirs(run_dir, exist_ok=True)
    job = {"code": code, "code_sha256": code_hash, "code_files": code_files, "data_dir": data_dir, "out_dir": out_dir,
           "run_dir": run_dir, "protocol": opts["--protocol"], "name": name, "seed": seed, "workers": workers,
           "generations": gens, "val_key": val_key, "levels": levels, "maps_per_eval": maps_per_eval, "robot": robot,
           "sensor": sensor_label, "backend": backend, "sets": list(sets), "env": env_used, "pin_p_cores": pinned,
           "waffle_v2": v2,
           **({"ga_sigma": float(opts["--ga-sigma"])} if opts["--ga-sigma"] is not None else {}),
           "python": sys.executable,
           "script": os.path.abspath(__file__), "script_sha256": file_sha256(os.path.abspath(__file__)),
           "argv": sys.argv[1:], "bat_dau": time.strftime("%d/%m/%Y %H:%M:%S")}
    write_json(os.path.join(run_dir, "job.json"), job)

    from src.env import kinematics as KM
    fit = KM.fitness_v2_summary() if hasattr(KM, "fitness_v2_summary") else None
    job["fitness_v2"] = fit                              # mọi hằng fitness bản 2 mã đã đọc (None khi tắt cờ)
    write_json(os.path.join(run_dir, "job.json"), job)
    fit_err = []
    if v2:
        for name_env, key, _ in getattr(KM, "WAFFLE_V2_FITNESS_ENV", ()):
            raw = (os.environ.get(name_env) or "").strip()
            if raw and (fit is None or float(raw) != fit[key]):
                fit_err.append(f"{name_env}={raw} nhưng mã đọc {key} = {None if fit is None else fit[key]}")
    if fit_err:
        print(f"SAI HẰNG FITNESS, DỪNG (chưa học): {fit_err}", flush=True)
        sys.exit(9)
    probe = robot_probe(robot, n, layout, sets[next(iter(sets))][0], v2)
    summ = KM.sensor_summary() if hasattr(KM, "sensor_summary") else None
    sensor = {"robot": robot, "sensor": sensor_label, "env": {k: env_used.get(k) for k in
              ("NEAT_ROBOT", "NEAT_LIDAR_MODE", "NEAT_LIDAR_N", "NEAT_SECTOR_LAYOUT", "NEAT_WAFFLE_V2")},
              "sensor_summary": summ, "probe": probe}
    write_json(os.path.join(run_dir, "sensor.json"), sensor)
    if not probe["ok"]:
        print(f"SAI ROBOT / CẢM BIẾN, DỪNG (chưa học): {probe['loi']}", flush=True)
        sys.exit(9)
    print(f"Phép thử robot đạt: {robot}, {sensor_label}, lệnh (1; 0) -> v {probe['lenh_1_0']['v']}, "
          f"ω {probe['lenh_1_0']['omega']}; đứng yên hết giờ ở {probe['dung_yen']['buoc']} bước", flush=True)

    from src.neat_engine.parallel import mlp_spec, neat_spec

    if name in BASELINES:
        import shutil
        tmp_dir = os.path.join(run_dir, "baseline")
        if os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir)                       # phần dở của lần chạy trước
        cmd = [sys.executable, "-u", "-B", "-X", "utf8", os.path.join(code, "scripts", "run_baselines.py"),
               "--baseline", name, "--seed", str(seed), "--generations", str(gens), "--workers", str(workers),
               "--data-dir", data_dir, "--output-dir", tmp_dir, "--maps-per-eval", str(maps_per_eval)]
        if val_key != "pooled":
            cmd += ["--val-key", val_key]
        if levels:
            cmd += ["--levels", ",".join(str(x) for x in levels)]
        if opts["--ga-sigma"] is not None:             # đợt 13: σ đột biến của GA
            cmd += ["--mutation-power", repr(float(opts["--ga-sigma"]))]
        cmd += ["--khong-in-test"]                     # đợt 13: bảng chấm test không vào log (t100 niêm phong)
        rc = subprocess.call(cmd)
        if rc != 0:
            sys.exit(rc)
        with open(os.path.join(tmp_dir, "test_results.json"), encoding="utf-8") as f:
            res_rb = json.load(f)
        if name == "apf":
            spec = {"kind": "apf"}
        else:
            import numpy as np
            with np.load(os.path.join(tmp_dir, "champion_params.npz")) as z:      # đóng file trước khi dời
                params, layers = z["params"].copy(), [int(x) for x in z["layers"]]
            spec = mlp_spec(params, layers)
        for fn in os.listdir(tmp_dir):
            if fn != "test_results.json":
                os.replace(os.path.join(tmp_dir, fn), os.path.join(run_dir, fn))
        report, episodes, used = score_sets(spec, sets, workers)
        common = [k for k in report if "n" in report[k] and k in res_rb.get("results", {})]
        lech = {k: {"run_baselines": res_rb["results"][k], "cham_lai": report[k]}
                for k in common if res_rb["results"][k] != report[k]}
        out = {"policy": f"{name} seed {seed}", "results": report}
        if "backend" in res_rb:
            out["backend"] = res_rb["backend"]
        out["kiem_cham_lai"] = {"khop": not lech, "so_tap_doi_chieu": len(common), "lech": lech}
        if lech:
            print(f"CẢNH BÁO: chấm lại lệch số run_baselines.py tự chấm ở {list(lech)}", flush=True)
        os.remove(os.path.join(tmp_dir, "test_results.json"))
        os.rmdir(tmp_dir)
    else:
        from src.experiments.run_ablation import ALL_CONFIGS
        from src.neat_engine.runner import NEATRunner
        from src.neat_engine import dot13_branches as D13B
        cfgs = dict(ALL_CONFIGS)
        cfgs["R0"] = {"config_file": "configs/neat_recurrent.ini", "is_recurrent": True, "use_novelty": False,
                      "use_curriculum": False}
        for k in D13B.NEW_NEAT:                          # đợt 13: N1..N6 (bảng nhánh của cây mã)
            cfgs[k] = D13B.branch_spec(k)
        from src.neat_engine import dot14_branches as D14B
        for k in D14B.NOVELTY_NEAT:                      # đợt 14: NS5, NS6 (N2, N5, N6 lấy nguyên bảng đợt 13)
            cfgs[k] = D14B.branch_spec(k)
        if name not in cfgs:
            usage(f"tên nhánh {name} không có trong ALL_CONFIGS")
        c = cfgs[name]
        config_file = c["config_file"] if n == 12 else c["config_file"].replace(".ini", f"_n{n}.ini")
        if v2:                                       # bản 2: 2 đầu vào thêm (configs/<tên>_v2.ini, N = 12)
            config_file = config_file.replace(".ini", "_v2.ini")
        cpath = os.path.join(code, config_file)
        if not os.path.isfile(cpath):
            print(f"LỖI: thiếu config {config_file} cho cảm biến {sensor_label}", flush=True)
            sys.exit(2)
        want_in = n + 5 if v2 else n + 3
        if config_inputs(cpath) != want_in:
            print(f"LỖI: {config_file} có num_inputs {config_inputs(cpath)}, cần {want_in}", flush=True)
            sys.exit(2)
        kwargs = {}
        if c.get("fixed_lambda") is not None:
            kwargs["fixed_lambda"] = c["fixed_lambda"]
        if c.get("novelty_rule", "project") != "project":
            kwargs["novelty_rule"] = c["novelty_rule"]
        if val_key != "pooled":
            kwargs["val_key"] = val_key
        if levels:
            kwargs["levels"] = levels
        dot13_kw = dict(c.get("runner_kwargs") or {})   # đợt 13: công tắc của nhánh mới (rỗng với R0 và nhánh cũ)
        if dot13_kw:
            if v2 is not True or n != 12:
                usage(f"nhánh {name} của đợt 13 chỉ chạy với --v2 1 và cảm biến 12 quạt")
            kwargs.update(dot13_kw)
            job["dot13"] = {"branch": name, "report_name": D13B.REPORT_NAMES.get(name) or D14B.REPORT_NAMES.get(name),
                            "config_file": config_file,
                            "is_recurrent": c["is_recurrent"], "runner_kwargs": dot13_kw}
            if name in D14B.NOVELTY_NEAT:                # đợt 14: nhánh novelty
                job["dot14"] = {"branch": name, "report_name": D14B.REPORT_NAMES[name],
                                "base_branch": D14B.NOVELTY_BASE[name], "use_novelty": bool(c["use_novelty"]),
                                "use_curriculum": bool(c["use_curriculum"])}
            write_json(os.path.join(run_dir, "job.json"), job)
        runner = NEATRunner(cpath, data_dir, run_dir, use_novelty=c["use_novelty"], use_curriculum=c["use_curriculum"],
                            is_recurrent=c["is_recurrent"], max_generations=gens, maps_per_eval=maps_per_eval, seed=seed,
                            workers=workers, verbose=True, **kwargs)
        champion = runner.run()
        spec = neat_spec(champion, os.path.join(run_dir, "neat_config.ini"), runner.is_recurrent)
        report, episodes, used = score_sets(spec, sets, workers, fallback_fatal=bool(dot13_kw.get("fallback_fatal")))
        out = {"policy": f"{name} seed {seed}", "results": report}
    if "test_barn2" in report:
        out["test_barn2"] = report["test_barn2"]          # như E4 (ở đó test_barn2 chỉ nằm ở mức trên)
    lpm = lehman_per_maze(episodes)
    if lpm:
        out["lehman_per_maze"] = lpm
    out["backend_cham"] = used
    write_json(os.path.join(run_dir, "test_episodes.json"), {"policy": out["policy"], "episodes": episodes})
    write_json(os.path.join(run_dir, "test_results.json"), out)
    job["ket_thuc"] = time.strftime("%d/%m/%Y %H:%M:%S")
    job["job_seconds"] = round(time.time() - t_start, 1)
    # đợt 13: dấu "đã xong" không có số chấm (chuỗi kiểm dấu này thay cho việc mở test_results.json)
    job["so_ban_do_cham"] = {k: int(v["n"]) for k, v in report.items() if isinstance(v, dict) and "n" in v}
    write_json(os.path.join(run_dir, "job.json"), job)
    print("DONE", name, seed, "số bản đồ đã chấm:", job["so_ban_do_cham"],
          "(không in SR: tập test niêm phong)", flush=True)


if __name__ == "__main__":
    main()

"""
Differential Drive Robot Kinematics
====================================
Euler-integration model for a 2-wheeled differential-drive robot.

Reference
---------
- overview.md §2.1 (Equations 1–4)
- brainstorm/01_env/gymnasium_api.md

Constants (unified across project)
-----------------------------------
- Robot radius:      r     = 0.25 m
- Wheel base:        L     = 0.40 m
- Max wheel speed:   v_max = 0.50 m/s
- Simulation dt:     dt    = 0.10 s
- Max episode steps: T_max = 500  steps  (50 s)

Cảm biến (đọc từ biến môi trường khi import module này)
--------------------------------------------------------
- NEAT_LIDAR_MODE = "rays" (mặc định: N tia điểm) hoặc "sector" (mỗi đầu vào là khoảng
  cách nhỏ nhất tới vật cản trong cả hình quạt quanh hướng đó, xem src/env/lidar.py
  FastLiDAR2D.cast_sectors).
- NEAT_LIDAR_N = số hướng N (mặc định 12); hướng i ở góc theta + 2*pi*i/N.
  Quan sát có N + 3 chiều (N độ gần, rho, sin phi, cos phi).
Không đặt biến nào thì LIDAR_MODE = "rays", LIDAR_NUM_RAYS = 12: hành vi trùng từng bit
với bản chỉ có 12 tia điểm. Biến phải được đặt TRƯỚC khi import src (worker kiểu spawn
thừa hưởng biến và đọc lại khi import; ParallelEvaluator báo lỗi nếu biến bị đổi sau khi
tiến trình cha đã import). Config NEAT phải có num_inputs = N + 3 (configs/neat_*_n{N}.ini,
sinh bằng scripts/make_sensor_configs.py); summary.json ghi "sensor" khi khác mặc định.

Robot và bố cục hình quạt (bản rút gọn; đọc cùng lúc, cùng quy tắc)
--------------------------------------------------------------------
- NEAT_ROBOT = "old" (mặc định, rỗng cũng là "old"): robot đĩa cũ, mọi hằng và mọi đường
  chạy giữ nguyên từng bit. "waffle": TurtleBot3 Waffle Pi (bản rút gọn):
  * lệnh: o1, o2 kẹp về [-1; 1]; v_c = 0,26 max(o1; 0) (không lùi), w_c = 1,82 o2; bánh
    v_L = v_c - 0,1435 w_c, v_R = v_c + 0,1435 w_c, kẹp mỗi bánh về +-0,26669137 m/s
    (337 / 1263,632956882 của firmware OpenCR ROS 2); v = (v_L + v_R)/2, w = (v_R - v_L)/0,287;
    tích phân như robot cũ (theta' = theta + w dt; x' = x + v cos theta' dt; ...), float32 với hằng
    float32 tường minh (waffle_step, dùng chung cho đường từng lượt và đường theo lô);
  * thân: đĩa bao r = 0,2077 m đặt ở tâm thân, lùi 0,064 m sau tâm quay theo hướng thân;
    kiểm va chạm cuối mỗi bước như robot cũ (khoảng cách tâm thân tới đoạn <= r);
  * LiDAR: gốc quét ở tâm thân, tầm R = 3,5 m, chỉ kiểu "sector" (quạt chính xác);
  * đích: tâm quay cách đích <= 0,30 m; lượt 1.000 bước (100 s); xoay tại chỗ khi
    |v| < 0,025 m/s và |w| > 0,5 rad/s (trên (v, w) thật sau kẹp bánh).
- NEAT_SECTOR_LAYOUT = "" (mặc định: N quạt đều, quạt 0 giữa hướng trước như robot cũ) hoặc "e32":
  30 quạt 9 độ trên 270 độ phía trước (từ phải sang trái, hướng trước là cạnh giữa quạt 14 và
  15) + quạt sau trái [135; 180] độ + quạt sau phải [-180; -135] độ; cần NEAT_LIDAR_MODE=sector
  và NEAT_LIDAR_N=32 (config neat_recurrent_n32.ini, 35 đầu vào).
- Hằng suy ra theo robot: MAX_STEPS, LIDAR_MAX_RANGE, COLL_RADIUS (bán kính đĩa va chạm),
  BODY_OFFSET (tâm thân lùi sau tâm quay). ROBOT_RADIUS giữ 0,25 cho mọi robot (công cụ bản đồ
  đọc hằng này); robot cũ có COLL_RADIUS = ROBOT_RADIUS, BODY_OFFSET = 0.

Waffle bản 2 (NEAT_WAFFLE_V2=1, chỉ hợp lệ với NEAT_ROBOT=waffle; không đặt hoặc "0" thì mọi hằng, mọi
hàm và mọi đường chạy giữ nguyên từng bit như trên)
-----------------------------------------------------------------------------------------------
- lệnh tiến v_c = 0,13 (1 + o1) (o1 = -1 đứng yên, o1 = 1 tiến 0,26 m/s; vẫn không lùi), w_c = 1,82 o2,
  kẹp bánh như cũ (waffle_command);
- thân chữ nhật thật 0,281 m (dọc hướng thân) x 0,306 m, tâm ở tâm thân, quay theo hướng thân. Pha thô là
  đĩa ở tâm thân bán kính COLL_RADIUS = 0,2078 m (đĩa 0,2077 m của bản cũ hụt nửa đường chéo 0,207724 m
  khoảng 24 µm ở bốn góc, nên pha thô dùng 0,2078 m để chứa trọn thân); chỉ lượt có đĩa chạm mới kiểm chính
  xác đoạn – hình chữ nhật bằng waffle_body_hits (float64, NumPy ở host, cùng một hàm cho đường từng lượt và
  đường theo lô / GPU);
- quan sát thêm 2 đầu vào cuối: v, w thật (sau kẹp bánh) của bước trước chia 0,26 và 1,82 (waffle_vw_obs;
  lúc reset là 0): OBS_DIM = N + 5 (sector:12 -> 17);
- bước suýt chạm: d - 0,2077 < 0,10 m với d = R (1 - max độ gần LiDAR) là khoảng cách nhỏ nhất từ tâm thân
  tới vật cản đọc từ quan sát của bước đó (waffle_near_miss); đếm ở mọi bước 1..T (cả bước cuối);
- fitness (src/neat_engine/evaluator.py): phạt va chạm 8 (thay 2), phạt suýt chạm 5 x số bước suýt chạm / MAX_STEPS;
  hằng cộng F_OFFSET = 14 (= tổng mọi mức phạt 8 + 1 + 5, đúng quy tắc 3 = 2 + 1 của bản cũ) để sàn 0,01 không cắt.
- hằng fitness đọc từ biến môi trường (chỉ khi bật cờ; không đặt hoặc rỗng = mặc định, đúng như đợt 12 đã chạy):
  NEAT_V2_COLL (phạt va chạm, 8), NEAT_V2_NEAR (phạt suýt chạm, 5), NEAT_V2_OFFSET (hằng cộng, 14), NEAT_V2_TIMEOUT
  (phạt khi lượt kết thúc vì hết giờ, 0), NEAT_V2_IDLE (phạt W x số bước đứng yên / MAX_STEPS, 0; bước đứng yên khi
  |v thật| < 0,02 m/s, waffle_idle, đếm ở mọi bước 1..T trên v sau kẹp bánh). Mỗi giá trị là số thực hữu hạn >= 0; tên
  NEAT_V2_* khác 5 tên trên báo lỗi (gõ nhầm tên). COLL=2 NEAR=0 OFFSET=3 TIMEOUT=0 IDLE=0 cho đúng fitness gốc
  F = 10 P + 10 S + 5 S (1 - T / Tmax) - 2 C - spin / Tmax + 3. Hằng khác mặc định thì summary ("sensor") ghi thêm
  w_timeout, w_idle, idle_v và dict kết quả từng lượt có thêm "idle_steps" (mặc định: không đổi gì, trùng từng byte đợt 12).
"""

import os

import numpy as np

# ── Project-Wide Physical Constants ──────────────────────────────────────────
ROBOT_RADIUS: float = 0.25          # m
WHEEL_BASE: float = 0.40            # m  (distance between two wheels)
V_MAX: float = 0.50                 # m/s (max speed per wheel)
DT: float = 0.10                    # s   (simulation timestep)
MAX_STEPS: int = 500                # steps (episode budget)

ARENA_W: float = 10.0               # m (arena width)
ARENA_H: float = 10.0               # m (arena height)
ARENA_DIAGONAL: float = np.sqrt(ARENA_W ** 2 + ARENA_H ** 2)  # ≈ 14.14 m

GOAL_RADIUS: float = 0.30           # m  (distance to count as "reached goal")
LIDAR_MAX_RANGE: float = 3.0        # m

# ── Cảm biến: kiểu và số hướng lấy từ biến môi trường (mặc định 12 tia điểm) ──
LIDAR_MODES: tuple[str, ...] = ("rays", "sector")
DEFAULT_LIDAR_MODE: str = "rays"
DEFAULT_LIDAR_NUM_RAYS: int = 12


def lidar_settings_from_env() -> tuple[str, int]:
    """(kiểu, N) từ NEAT_LIDAR_MODE và NEAT_LIDAR_N; không đặt biến nào thì ("rays", 12)."""
    mode = os.environ.get("NEAT_LIDAR_MODE", "").strip().lower() or DEFAULT_LIDAR_MODE
    if mode not in LIDAR_MODES:
        raise ValueError(f"NEAT_LIDAR_MODE={mode!r}: chỉ nhận {LIDAR_MODES}")
    raw = os.environ.get("NEAT_LIDAR_N", "").strip() or str(DEFAULT_LIDAR_NUM_RAYS)
    try:
        n = int(raw)
    except ValueError as e:
        raise ValueError(f"NEAT_LIDAR_N={raw!r} không phải số nguyên") from e
    if n < 1 or (mode == "sector" and n < 2):
        raise ValueError(f"NEAT_LIDAR_N={n} quá nhỏ (tia: N >= 1, hình quạt: N >= 2)")
    return mode, n


# ── Robot (NEAT_ROBOT) và bố cục hình quạt (NEAT_SECTOR_LAYOUT) ─────────────
ROBOTS: tuple[str, ...] = ("old", "waffle")
SECTOR_LAYOUTS: tuple[str, ...] = ("", "e32")      # "" = N quạt đều (như robot cũ)
E32_NUM_SECTORS: int = 32

# TurtleBot3 Waffle Pi (bản rút gọn): kích thước, tốc độ, LiDAR theo hãng ROBOTIS; trần bánh theo firmware OpenCR
WAFFLE_V_MAX: float = 0.26            # m/s, tốc độ tiến lớn nhất (thông số hãng)
WAFFLE_W_MAX: float = 1.82            # rad/s, tốc độ quay lớn nhất (thông số hãng)
WAFFLE_HALF_SEP: float = 0.1435       # m, nửa khoảng cách hai bánh
WAFFLE_SEP: float = 0.287             # m, khoảng cách hai bánh
WAFFLE_WHEEL_MAX: float = 0.26669137  # m/s, trần mỗi bánh = 337 / 1263.632956882 (OpenCR ROS 2), 8 chữ số
WAFFLE_MAX_STEPS: int = 1000          # bước (100 s)
WAFFLE_LIDAR_RANGE: float = 3.5       # m, tầm LDS-01
WAFFLE_COLL_RADIUS: float = 0.2077    # m, đĩa bao thân 0,281 x 0,306 m (nửa đường chéo)
WAFFLE_BODY_OFFSET: float = 0.064     # m, tâm thân lùi sau tâm quay theo hướng thân
WAFFLE_SPIN_V: float = 0.025          # m/s: |v| nhỏ hơn ...
WAFFLE_SPIN_W: float = 0.5            # rad/s: ... và |w| lớn hơn thì là xoay tại chỗ


def robot_settings_from_env() -> tuple[str, str, int, str]:
    """(robot, kiểu cảm biến, N, bố cục quạt) từ NEAT_ROBOT, NEAT_LIDAR_MODE, NEAT_LIDAR_N, NEAT_SECTOR_LAYOUT.

    Không đặt biến nào: ("old", "rays", 12, ""). Báo lỗi với tổ hợp không dùng được: "e32" cần kiểu
    "sector" và N = 32; Waffle chỉ dùng kiểu "sector" (quạt chính xác, không bắn tia). Cảm biến được kiểm trước
    (nhiều biến cùng sai thì lỗi của NEAT_LIDAR_* báo trước)."""
    mode, n = lidar_settings_from_env()
    robot = os.environ.get("NEAT_ROBOT", "").strip().lower() or "old"
    if robot not in ROBOTS:
        raise ValueError(f"NEAT_ROBOT={robot!r}: chỉ nhận {ROBOTS} (rỗng = old)")
    layout = os.environ.get("NEAT_SECTOR_LAYOUT", "").strip().lower()
    if layout == "uniform":
        layout = ""
    if layout not in SECTOR_LAYOUTS:
        raise ValueError(f"NEAT_SECTOR_LAYOUT={layout!r}: chỉ nhận '' (quạt đều) hoặc 'e32'")
    if layout == "e32" and (mode != "sector" or n != E32_NUM_SECTORS):
        raise ValueError(f"NEAT_SECTOR_LAYOUT=e32 cần NEAT_LIDAR_MODE=sector và NEAT_LIDAR_N={E32_NUM_SECTORS} "
                         f"(đang là {mode}, {n})")
    if robot == "waffle" and mode != "sector":
        raise ValueError("NEAT_ROBOT=waffle chỉ dùng cảm biến hình quạt chính xác: đặt NEAT_LIDAR_MODE=sector "
                         f"(đang là {mode!r})")
    return robot, mode, n, layout


# Đọc biến môi trường một lần; mặc định ("old", "rays", 12, "")
ROBOT, LIDAR_MODE, LIDAR_NUM_RAYS, SECTOR_LAYOUT = robot_settings_from_env()

# ── Waffle bản 2 (NEAT_WAFFLE_V2) ─────────────────────────────────────────────
WAFFLE_V2_V_HALF: float = 0.13          # m/s: v_c = 0,13 (1 + o1)
WAFFLE_BODY_LEN: float = 0.281          # m, thân dọc hướng thân
WAFFLE_BODY_WID: float = 0.306          # m, thân ngang
WAFFLE_HALF_LEN: float = 0.1405         # m, nửa dài (dọc hướng thân)
WAFFLE_HALF_WID: float = 0.153          # m, nửa rộng (ngang)
WAFFLE_V2_COARSE_RADIUS: float = 0.2078  # m, đĩa pha thô (>= nửa đường chéo 0,207724 m: chứa trọn thân)
WAFFLE_NEAR_MARGIN: float = 0.10        # m: suýt chạm khi d - WAFFLE_COLL_RADIUS < 0,10
# 5 hằng fitness bản 2: giá trị mặc định; giá trị tiến trình dùng được gán lại một lần từ WAFFLE_V2_FITNESS bên dưới
WAFFLE_V2_W_COLLISION: float = 8.0      # phạt va chạm của fitness bản 2 (bản cũ 2)
WAFFLE_V2_W_NEAR: float = 5.0           # phạt suýt chạm: 5 x số bước suýt chạm / MAX_STEPS
WAFFLE_V2_F_OFFSET: float = 14.0        # hằng cộng của fitness bản 2 (= 8 + 1 + 5, tổng mọi mức phạt)
WAFFLE_V2_W_TIMEOUT: float = 0.0        # phạt khi lượt kết thúc vì hết giờ (mặc định không phạt)
WAFFLE_V2_W_IDLE: float = 0.0           # phạt đứng yên: W x số bước đứng yên / MAX_STEPS (mặc định không phạt)
WAFFLE_IDLE_V: float = 0.02             # m/s: bước đứng yên khi |v thật| < 0,02
WAFFLE_V2_EXTRA_INPUTS: int = 2         # đầu vào thêm: v / 0,26 và w / 1,82 của bước trước
# Biến môi trường của 5 hằng fitness bản 2 (chỉ đọc khi NEAT_WAFFLE_V2=1): (tên biến, khóa trong summary, mặc định)
WAFFLE_V2_FITNESS_ENV: tuple[tuple[str, str, float], ...] = (
    ("NEAT_V2_COLL", "w_collision", WAFFLE_V2_W_COLLISION), ("NEAT_V2_NEAR", "w_near", WAFFLE_V2_W_NEAR),
    ("NEAT_V2_OFFSET", "f_offset", WAFFLE_V2_F_OFFSET), ("NEAT_V2_TIMEOUT", "w_timeout", WAFFLE_V2_W_TIMEOUT),
    ("NEAT_V2_IDLE", "w_idle", WAFFLE_V2_W_IDLE))
WAFFLE_V2_FITNESS_DEFAULT: tuple[float, ...] = tuple(d for _, _, d in WAFFLE_V2_FITNESS_ENV)


def waffle_v2_from_env() -> bool:
    """Cờ NEAT_WAFFLE_V2: "1" / "true" / "yes" / "on" bật; rỗng / "0" / "false" / "no" / "off" tắt; khác thì báo lỗi."""
    raw = os.environ.get("NEAT_WAFFLE_V2", "").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    raise ValueError(f"NEAT_WAFFLE_V2={raw!r}: chỉ nhận 1 (bật) hoặc 0 / rỗng (tắt)")


def waffle_v2_fitness_from_env() -> tuple[float, ...]:
    """(phạt va chạm, phạt suýt chạm, hằng cộng, phạt hết giờ, phạt đứng yên) từ NEAT_V2_COLL, NEAT_V2_NEAR, NEAT_V2_OFFSET,
    NEAT_V2_TIMEOUT, NEAT_V2_IDLE; biến không đặt hoặc rỗng lấy mặc định (8, 5, 14, 0, 0). Báo lỗi khi giá trị không phải
    số thực hữu hạn >= 0, hoặc khi có biến NEAT_V2_* khác 5 tên này (gõ nhầm tên thì hằng lặng lẽ về mặc định)."""
    names = {name for name, _, _ in WAFFLE_V2_FITNESS_ENV}
    unknown = sorted(k for k in os.environ if k.upper().startswith("NEAT_V2_") and k.upper() not in names)
    if unknown:
        raise ValueError(f"biến môi trường lạ {unknown}: hằng fitness bản 2 chỉ nhận {sorted(names)}")
    vals = []
    for name, _, default in WAFFLE_V2_FITNESS_ENV:
        raw = os.environ.get(name, "").strip()
        if not raw:
            vals.append(default)
            continue
        try:
            x = float(raw)
        except ValueError as e:
            raise ValueError(f"{name}={raw!r} không phải số thực") from e
        if not np.isfinite(x) or x < 0.0:
            raise ValueError(f"{name}={raw!r}: cần số thực hữu hạn >= 0")
        vals.append(x)
    return tuple(vals)


WAFFLE_V2: bool = waffle_v2_from_env()
if WAFFLE_V2 and ROBOT != "waffle":
    raise ValueError(f"NEAT_WAFFLE_V2=1 chỉ dùng với NEAT_ROBOT=waffle (đang là {ROBOT!r})")
# N độ gần + rho, sin(phi), cos(phi); bản 2 thêm v, w của bước trước (sector:12 -> 17)
OBS_DIM: int = LIDAR_NUM_RAYS + 3 + (WAFFLE_V2_EXTRA_INPUTS if WAFFLE_V2 else 0)
# hằng fitness bản 2 theo biến môi trường (cờ tắt: không đọc, giữ mặc định; fitness cũ giữ nguyên)
WAFFLE_V2_FITNESS: tuple[float, ...] = waffle_v2_fitness_from_env() if WAFFLE_V2 else WAFFLE_V2_FITNESS_DEFAULT
(WAFFLE_V2_W_COLLISION, WAFFLE_V2_W_NEAR, WAFFLE_V2_F_OFFSET, WAFFLE_V2_W_TIMEOUT,
 WAFFLE_V2_W_IDLE) = WAFFLE_V2_FITNESS
# Hằng fitness bản 2 khác mặc định: summary ghi thêm w_timeout / w_idle / idle_v, kết quả từng lượt có thêm "idle_steps"
WAFFLE_V2_FITNESS_CUSTOM: bool = WAFFLE_V2_FITNESS != WAFFLE_V2_FITNESS_DEFAULT


def fitness_v2_summary() -> dict | None:
    """Mọi hằng fitness bản 2 tiến trình này dùng (ghi vào job.json); None khi tắt cờ."""
    if not WAFFLE_V2:
        return None
    out = {key: val for (_, key, _), val in zip(WAFFLE_V2_FITNESS_ENV, WAFFLE_V2_FITNESS)}
    out.update(idle_v=WAFFLE_IDLE_V, near_margin=WAFFLE_NEAR_MARGIN, w_spin=1.0, custom=WAFFLE_V2_FITNESS_CUSTOM,
               env={name: os.environ.get(name) for name, _, _ in WAFFLE_V2_FITNESS_ENV})
    return out

if ROBOT == "waffle":
    MAX_STEPS = WAFFLE_MAX_STEPS
    LIDAR_MAX_RANGE = WAFFLE_LIDAR_RANGE
    # bản 2: đĩa ở tâm thân chỉ là pha thô, quyết định cuối là thân chữ nhật (waffle_body_hits)
    COLL_RADIUS: float = WAFFLE_V2_COARSE_RADIUS if WAFFLE_V2 else WAFFLE_COLL_RADIUS
    BODY_OFFSET: float = WAFFLE_BODY_OFFSET
else:                                     # robot cũ: mọi hằng giữ nguyên
    COLL_RADIUS = ROBOT_RADIUS
    BODY_OFFSET = 0.0

# Hằng float32 của động học Waffle (ghi một lần, mọi đường đọc cùng giá trị)
_F32 = np.float32
W_VMAX32, W_WMAX32 = _F32(WAFFLE_V_MAX), _F32(WAFFLE_W_MAX)
W_HB32, W_SEP32, W_WM32 = _F32(WAFFLE_HALF_SEP), _F32(WAFFLE_SEP), _F32(WAFFLE_WHEEL_MAX)
W_SPIN_V32, W_SPIN_W32 = _F32(WAFFLE_SPIN_V), _F32(WAFFLE_SPIN_W)
W_DT32, W_ZERO32, W_ONE32, W_TWO32 = _F32(DT), _F32(0.0), _F32(1.0), _F32(2.0)
W_VHALF32 = _F32(WAFFLE_V2_V_HALF)
W_IDLE_V32 = _F32(WAFFLE_IDLE_V)


def waffle_command(xp, a32):
    """(v, w) thật của Waffle (float32, m/s và rad/s) sau kẹp bánh, từ đầu ra a32 (A, 2) float32.

    Thứ tự phép cố định (đường từng lượt và theo lô gọi đúng hàm này):
      a = clip(a32, -1, 1); v_c = 0,26 * max(o1, 0) (bản 2: v_c = 0,13 * (1 + o1)); w_c = 1,82 * o2;
      v_L = clip(v_c - w_c * 0,1435, +-W); v_R = clip(v_c + w_c * 0,1435, +-W);
      v = (v_L + v_R) / 2; w = (v_R - v_L) / 0,287.
    max(o1, 0) viết bằng where(o1 > 0, o1, 0) để kết quả không phụ thuộc cách NumPy xử lý -0.0."""
    a = xp.clip(a32, -W_ONE32, W_ONE32)
    o1, o2 = a[:, 0], a[:, 1]
    if WAFFLE_V2:
        vc = W_VHALF32 * (W_ONE32 + o1)
    else:
        vc = W_VMAX32 * xp.where(o1 > W_ZERO32, o1, W_ZERO32)
    wc = W_WMAX32 * o2
    vl = xp.clip(vc - wc * W_HB32, -W_WM32, W_WM32)
    vr = xp.clip(vc + wc * W_HB32, -W_WM32, W_WM32)
    v = (vl + vr) / W_TWO32
    w = (vr - vl) / W_SEP32
    return v, w


def waffle_step_vw(xp, cosf, sinf, x, y, th32, a32):
    """Như waffle_step, trả thêm (v, w) thật float32 của bước (đầu vào thêm của bản 2)."""
    v, w = waffle_command(xp, a32)
    spin = (xp.abs(v) < W_SPIN_V32) & (xp.abs(w) > W_SPIN_W32)
    th = th32 + w * W_DT32
    xn = x + v * cosf(th) * W_DT32
    yn = y + v * sinf(th) * W_DT32
    return xn, yn, th, spin, v, w


def waffle_step(xp, cosf, sinf, x, y, th32, a32):
    """Một bước của A lượt Waffle: trả (x mới, y mới float64; hướng mới float32; cờ xoay tại chỗ bool).

    x, y: float64 (A,) tâm quay; th32: hướng float32 (A,) (bước 1: float32 của hướng xuất phát);
    a32: đầu ra (A, 2) float32; cosf, sinf: cos, sin trên mảng float32 (np.cos / be.cos).
    Tích phân như robot cũ: th = th32 + w dt; x + v cos(th) dt; y + v sin(th) dt (float32 rồi float64 + float32)."""
    return waffle_step_vw(xp, cosf, sinf, x, y, th32, a32)[:4]


def waffle_idle(xp, v):
    """Cờ đứng yên bool (A,) của bước: |v thật| < 0,02 m/s, so ở float32 trên v sau kẹp bánh (waffle_step_vw). Đường
    từng lượt (RobotNavEnv, lô 1) và đường theo lô (src/batch/sim.py, ở host như near_steps) gọi đúng hàm này."""
    return xp.abs(v) < W_IDLE_V32


def waffle_vw_obs(xp, v, w):
    """Hai đầu vào thêm của bản 2, float32 (A, 2): (v / 0,26; w / 1,82) từ (v, w) thật float32 (A,) của bước trước."""
    return xp.stack([v / W_VMAX32, w / W_WMAX32], axis=1)


def waffle_near_miss(xp, prox):
    """Cờ suýt chạm bool (A,) từ độ gần LiDAR float32 (A, N) của bước: d = R (1 - max_i độ gần_i) (m, float64) là
    khoảng cách nhỏ nhất từ tâm thân tới vật cản đọc từ quan sát; suýt chạm khi d - 0,2077 < 0,10."""
    pm = xp.max(prox, axis=1).astype(xp.float64)
    d = LIDAR_MAX_RANGE * (1.0 - pm)
    return (d - WAFFLE_COLL_RADIUS) < WAFFLE_NEAR_MARGIN


def waffle_rect_hits(px, py, c, s, ax, ay, bx, by):
    """Đoạn A->B có điểm chung với thân chữ nhật ĐÓNG tâm (px, py), trục dọc (c, s) = (cos, sin) hướng thân, nửa dài
    0,1405 m dọc trục, nửa rộng 0,153 m ngang (mảng bool theo phát rộng của các đối số; float64, NumPy ở host).

    Đổi hai đầu mút sang hệ tọa độ thân (u dọc trục, w ngang) rồi cắt tham số t ∈ [0, 1] theo bốn bất phương trình
    p t <= q (Liang–Barsky). p = 0 (đoạn song song cạnh, hoặc đoạn suy biến A = B): cần q >= 0. Chỉ có phép + - x /
    và so sánh từng phần tử (làm tròn đúng IEEE), nên cùng đầu vào cho cùng bit dù gọi theo lô hay từng lượt."""
    dax, day = ax - px, ay - py
    dbx, dby = bx - px, by - py
    ua = dax * c + day * s
    wa = day * c - dax * s
    du = (dbx * c + dby * s) - ua
    dw = (dby * c - dbx * s) - wa
    shape = np.broadcast(ua, du).shape
    ok = np.ones(shape, dtype=bool)
    lo = np.zeros(shape)
    hi = np.ones(shape)
    for p, q in ((-du, WAFFLE_HALF_LEN + ua), (du, WAFFLE_HALF_LEN - ua),
                 (-dw, WAFFLE_HALF_WID + wa), (dw, WAFFLE_HALF_WID - wa)):
        par = p == 0.0
        ok &= ~(par & (q < 0.0))
        r = q / np.where(par, 1.0, p)
        lo = np.where(p < 0.0, np.maximum(lo, r), lo)
        hi = np.where(p > 0.0, np.minimum(hi, r), hi)
    return ok & (lo <= hi)


def waffle_body_hits(px, py, c, s, segs) -> np.ndarray:
    """Thân chữ nhật ở K tư thế có chạm đoạn nào của MỘT bản đồ không: bool (K,). px, py: tâm thân, c, s: cos, sin hướng
    thân (float64, (K,)); segs: (M, 2, 2) float64. Đường từng lượt (K = 1) và đường theo lô / GPU (K tư thế cùng bản đồ)
    gọi đúng hàm này ở host.
    Lọc trước bằng hộp: chỉ cặp (tư thế, đoạn) có hộp bao của đoạn giao hình vuông [p - r, p + r]^2 (r = 0,2078 m chứa
    trọn thân ở mọi hướng, dư ít nhất 76 µm) mới qua waffle_rect_hits; cặp bị loại chắc chắn không chạm, nên kết quả bằng
    kiểm mọi cặp (mỗi cặp được tính bằng cùng phép, any không phụ thuộc thứ tự)."""
    px, py, c, s = (np.asarray(a, dtype=np.float64).reshape(-1) for a in (px, py, c, s))
    out = np.zeros(px.shape[0], dtype=bool)
    if px.shape[0] == 0 or segs.shape[0] == 0:
        return out
    ax, ay, bx, by = segs[:, 0, 0], segs[:, 0, 1], segs[:, 1, 0], segs[:, 1, 1]
    r = WAFFLE_V2_COARSE_RADIUS
    near = ((np.minimum(ax, bx)[None, :] <= (px + r)[:, None]) & (np.maximum(ax, bx)[None, :] >= (px - r)[:, None])
            & (np.minimum(ay, by)[None, :] <= (py + r)[:, None]) & (np.maximum(ay, by)[None, :] >= (py - r)[:, None]))
    ki, mi = np.nonzero(near)
    if ki.size:
        hit = waffle_rect_hits(px[ki], py[ki], c[ki], s[ki], ax[mi], ay[mi], bx[mi], by[mi])
        out[ki[hit]] = True
    return out


def sensor_summary() -> dict | None:
    """Cảm biến của tiến trình này, để ghi vào summary.json: None khi là mặc định (12 tia
    điểm), nên summary của lượt chạy mặc định giữ nguyên như cũ; ngược lại {"mode", "n"}.
    Bố cục quạt khác đều thêm "layout"; Waffle thêm "layout" (kể cả "uniform"), "robot" và các hằng."""
    if ROBOT == "waffle":
        out = {"mode": LIDAR_MODE, "n": LIDAR_NUM_RAYS, "layout": SECTOR_LAYOUT or "uniform", "robot": "waffle",
               "waffle": {"v_max": WAFFLE_V_MAX, "w_max": WAFFLE_W_MAX, "half_sep": WAFFLE_HALF_SEP,
                          "sep": WAFFLE_SEP, "wheel_max": WAFFLE_WHEEL_MAX, "max_steps": WAFFLE_MAX_STEPS,
                          "lidar_range": WAFFLE_LIDAR_RANGE, "coll_radius": WAFFLE_COLL_RADIUS,
                          "body_offset": WAFFLE_BODY_OFFSET, "goal_radius": GOAL_RADIUS, "dt": DT,
                          "spin_v": WAFFLE_SPIN_V, "spin_w": WAFFLE_SPIN_W, "reverse": False}}
        if WAFFLE_V2:                     # chỉ ghi khi bật (summary của bản cũ giữ nguyên)
            out["waffle_v2"] = {"v_command": "0.13*(1+o1)", "body": [WAFFLE_BODY_LEN, WAFFLE_BODY_WID],
                                "coarse_radius": WAFFLE_V2_COARSE_RADIUS, "w_collision": WAFFLE_V2_W_COLLISION,
                                "w_near": WAFFLE_V2_W_NEAR, "f_offset": WAFFLE_V2_F_OFFSET,
                                "near_margin": WAFFLE_NEAR_MARGIN,
                                "near_radius": WAFFLE_COLL_RADIUS, "extra_inputs": ["v/0.26", "w/1.82"],
                                "obs_dim": OBS_DIM}
            if WAFFLE_V2_FITNESS_CUSTOM:  # hằng fitness khác mặc định: ghi đủ (mặc định: dict y như đợt 12)
                out["waffle_v2"].update(w_timeout=WAFFLE_V2_W_TIMEOUT, w_idle=WAFFLE_V2_W_IDLE, idle_v=WAFFLE_IDLE_V)
        return out
    if (LIDAR_MODE, LIDAR_NUM_RAYS, SECTOR_LAYOUT) == (DEFAULT_LIDAR_MODE, DEFAULT_LIDAR_NUM_RAYS, ""):
        return None
    out = {"mode": LIDAR_MODE, "n": LIDAR_NUM_RAYS}
    if SECTOR_LAYOUT:
        out["layout"] = SECTOR_LAYOUT
    return out


def step_kinematics(
    x: float, y: float, theta: float,
    oL: float, oR: float,
    v_max: float = V_MAX,
    L: float = WHEEL_BASE,
    dt: float = DT,
) -> tuple[float, float, float]:
    """Advance the robot state by one timestep using Euler integration.

    Parameters
    ----------
    x, y, theta : float
        Current pose (position + heading in radians).
    oL, oR : float
        Normalised wheel commands in [-1, 1].
    v_max, L, dt : float
        Physical constants (default to project globals).

    Returns
    -------
    (x_new, y_new, theta_new) : tuple[float, float, float]
    """
    vL = v_max * np.clip(oL, -1.0, 1.0)
    vR = v_max * np.clip(oR, -1.0, 1.0)

    omega = (vR - vL) / L
    v = (vR + vL) / 2.0

    theta_new = theta + omega * dt
    x_new = x + v * np.cos(theta_new) * dt
    y_new = y + v * np.sin(theta_new) * dt

    return x_new, y_new, theta_new


def is_spinning(vL: float, vR: float, eps_linear: float = 0.05,
                eps_angular: float = 0.20) -> bool:
    """Detect in-place spinning behaviour (Decision #17 anti-cheat).

    A robot is deemed to be spinning when:
      - net forward speed is near-zero  (|vL + vR| < eps_linear)
      - but differential is significant (|vL - vR| > eps_angular)
    """
    return abs(vL + vR) < eps_linear and abs(vL - vR) > eps_angular

"""
Đợt 13: bảng nhánh NEAT N1–N6 (ke_hoach_dot13.md mục 3) — một nguồn duy nhất cho job, kiểm thử và script phân tích
=====================================================================================================================
Mỗi nhánh là một mục của bảng cfgs trong job (bench_job_r10_dot13.py): config_file (job tự nối đuôi _v2), is_recurrent,
use_novelty, use_curriculum và runner_kwargs (công tắc của NEATRunner, mặc định của NEATRunner = tắt = đợt 12).

  N1 = NEAT + trọng số kiểu GA (H1): configs/neat_recurrent_gaw_v2.ini = neat_recurrent_v2.ini với đúng 8 khóa "gaw"
       (σ khởi tạo trọng số và bias 0,2; đột biến rate 1,0, power 0,02; không gán lại); toán tử cấu trúc gốc (nút chèn
       giữ trọng số vào 1,0), luật lai 75 % gốc
  N2 = N1 + cờ lai theo cha mẹ tốt hơn (H8)
  N3 = N1 + xen kẽ pha (H7: 4 lần sinh sản chỉ trọng số, 1 lần có cấu trúc; phase_period = 5)
  N4 = N1 + xen kẽ pha + cờ lai (H1 + H7 + H8)
  N5 = NEAT khởi đầu cỡ GA (H2, đúng nhánh B2 của đợt 10 chuyển sang Waffle bản 2): configs/neat_dense_ff_v2.ini =
       neat_feedforward_v2.ini + "ffd" (truyền thẳng, 8 nút ẩn, full_nodirect: 17-8-2, 152 kết nối + 10 bias = 162 tham
       số, bằng GA B1) + "gaw" + "ndrates" (tỉ lệ ND của đợt 10) + reset_on_extinction False; gói ND (H5, gồm H8, không
       lật cờ); đồng nhất khóa nút ẩn và đánh lại innovation (152/152 gen tương đồng, 1 loài); is_recurrent False
  N6 = N5 + xen kẽ pha
Mọi nhánh mới: initial_connections (36 với mạng hồi quy tối giản: 34 vào→ra + 2 vòng tự nối ở nút ra; 152 với mạng dày),
gen_stats (file gen_stats.json) và fallback_fatal (job dừng nếu bộ chấm theo lô phải chạy lại tác vụ bằng đường từng
lượt). Không có biến môi trường mới (tên bắt đầu bằng NEAT_V2_ làm src/env/kinematics.py báo lỗi lúc import).
Module này không import gì của src (dùng được từ script phân tích mà không cần đặt biến môi trường của robot).
"""

from __future__ import annotations

import copy
import re

BASE_RECURRENT = "configs/neat_recurrent_v2.ini"
BASE_FEEDFORWARD = "configs/neat_feedforward_v2.ini"
GAW_CONFIG = "configs/neat_recurrent_gaw_v2.ini"
DENSE_CONFIG = "configs/neat_dense_ff_v2.ini"

# Giá trị port nguyên từ CONFIG_EDITS của đợt 10 (ket_qua_benchmark/dot10/bench_code_r10/src/neat_engine/
# r10_branches.py dòng 36–47)
CONFIG_EDITS = {
    "ffd": {"feed_forward": "True", "num_hidden": "8", "initial_connection": "full_nodirect"},
    "gaw": {"weight_init_stdev": "0.2", "bias_init_stdev": "0.2", "weight_mutate_rate": "1.0", "weight_mutate_power": "0.02",
            "weight_replace_rate": "0.0", "bias_mutate_rate": "1.0", "bias_mutate_power": "0.02", "bias_replace_rate": "0.0"},
    "noreset": {"reset_on_extinction": "False"},
    "ndrates": {"conn_add_prob": "0.15", "node_add_prob": "0.03", "conn_delete_prob": "0.01", "node_delete_prob": "0.0",
                "enabled_mutate_rate": "0.0", "single_structural_mutation": "True"},
}
CONFIG_FILES = {
    GAW_CONFIG: {"base": BASE_RECURRENT, "edits": ("gaw",)},
    DENSE_CONFIG: {"base": BASE_FEEDFORWARD, "edits": ("ffd", "gaw", "ndrates", "noreset")},
}
PHASE_PERIOD = 5

_COMMON_KW = {"gen_stats": True, "fallback_fatal": True}
_MIN = {"config_file": "configs/neat_recurrent_gaw.ini", "is_recurrent": True, "use_novelty": False,
        "use_curriculum": False}
_DENSE = {"config_file": "configs/neat_dense_ff.ini", "is_recurrent": False, "use_novelty": False,
          "use_curriculum": False}
BRANCHES = {
    "N1": dict(_MIN, runner_kwargs=dict(_COMMON_KW, crossover_flag="neat", initial_connections=36)),
    "N2": dict(_MIN, runner_kwargs=dict(_COMMON_KW, crossover_flag="fitter", initial_connections=36)),
    "N3": dict(_MIN, runner_kwargs=dict(_COMMON_KW, crossover_flag="neat", phase_period=PHASE_PERIOD,
                                        initial_connections=36)),
    "N4": dict(_MIN, runner_kwargs=dict(_COMMON_KW, crossover_flag="fitter", phase_period=PHASE_PERIOD,
                                        initial_connections=36)),
    "N5": dict(_DENSE, runner_kwargs=dict(_COMMON_KW, crossover_flag="fitter", nd=True, initial_connections=152,
                                          renumber_innovations=True)),
    "N6": dict(_DENSE, runner_kwargs=dict(_COMMON_KW, crossover_flag="fitter", nd=True, phase_period=PHASE_PERIOD,
                                          initial_connections=152, renumber_innovations=True)),
}
NEW_NEAT = tuple(BRANCHES)
# Số kết nối của mạng đầu từng nhánh (R0 = NEAT gốc, mạng hồi quy tối giản); nhánh mới lấy từ runner_kwargs ở trên
INITIAL_CONNECTIONS = {"R0": 36, **{k: b["runner_kwargs"]["initial_connections"] for k, b in BRANCHES.items()}}

# Tên trong báo cáo (bảng mục 3 của kế hoạch; "N1", "N5" trong tên của N2–N4, N6 được viết ra thành tên nhánh, vì mục 7
# của kế hoạch bảo dùng tên nhánh, không dùng mã)
REPORT_NAMES = {
    "R0": "NEAT gốc",
    "N1": "NEAT + trọng số kiểu GA",
    "N2": "NEAT + trọng số kiểu GA + cờ lai theo cha mẹ tốt hơn",
    "N3": "NEAT + trọng số kiểu GA + xen kẽ pha",
    "N4": "NEAT + trọng số kiểu GA + xen kẽ pha + cờ lai",
    "N5": "NEAT khởi đầu cỡ GA",
    "N6": "NEAT khởi đầu cỡ GA + xen kẽ pha",
    "ga_b1": "GA B1",
    "apf": "APF",
}
# Thư mục nhánh trong bench_out/<sang_loc|xac_nhan>/P1 (R0 và GA σ 0,02 cùng tên với đợt 12)
DIR_NAMES = {
    "R0": "waffle_v2_R0_sec12",
    "N1": "waffle_v2_N1_trongso_ga_sec12",
    "N2": "waffle_v2_N2_trongso_ga_colai_sec12",
    "N3": "waffle_v2_N3_trongso_ga_xenpha_sec12",
    "N4": "waffle_v2_N4_trongso_ga_xenpha_colai_sec12",
    "N5": "waffle_v2_N5_khoidau_coga_sec12",
    "N6": "waffle_v2_N6_khoidau_coga_xenpha_sec12",
}
GA_SIGMAS = {0.01: "waffle_v2_ga_b1_s001_sec12", 0.02: "waffle_v2_ga_b1_sec12", 0.04: "waffle_v2_ga_b1_s004_sec12"}
GA_DEFAULT_SIGMA = 0.02
# Thứ tự "ít thay đổi" của luật ưu tiên đơn giản (mục 4 luật 2): N1 < N2 = N3 < N4 < N5 < N6
PARSIMONY_LEVEL = {"N1": 1, "N2": 2, "N3": 2, "N4": 3, "N5": 4, "N6": 5}


def ga_report_name(sigma: float) -> str:
    s = f"{sigma:.2f}".replace(".", ",")
    return "GA B1" if abs(sigma - GA_DEFAULT_SIGMA) < 1e-12 else f"GA B1 σ {s}"


def merged_edits(edit_names) -> dict:
    """Gộp các bảng sửa theo thứ tự; một khóa bị hai bảng đặt hai giá trị khác nhau thì báo lỗi."""
    out: dict = {}
    for m in edit_names:
        for k, v in CONFIG_EDITS[m].items():
            if k in out and out[k] != v:
                raise ValueError(f"{m}: {k} = {v} mâu thuẫn với giá trị {out[k]} của bảng sửa trước")
            out[k] = v
    return out


def compose_text(base_text: str, edits: dict) -> str:
    """Thay các dòng 'khóa = giá trị' của file cấu hình (mỗi khóa phải có đúng một lần), giữ nguyên mọi dòng khác (kể cả
    chú thích, khoảng trắng canh cột và kiểu xuống dòng). Port từ compose_config của đợt 10 (không có phần nối section)."""
    lines = base_text.splitlines(keepends=True)
    out, hits = [], {k: 0 for k in edits}
    for line in lines:
        body = line.rstrip("\r\n")
        eol = line[len(body):]
        m = re.match(r"^([A-Za-z_]+)(\s*=\s*)(\S+)\s*$", body)
        if m and m.group(1) in edits:
            hits[m.group(1)] += 1
            out.append(m.group(1) + m.group(2) + edits[m.group(1)] + eol)
        else:
            out.append(line)
    bad = {k: n for k, n in hits.items() if n != 1}
    if bad:
        raise ValueError(f"compose_text: khóa không có đúng một lần: {bad}")
    return "".join(out)


def compose_config_file(code_dir, rel_out: str) -> bytes:
    """Nội dung (bytes, UTF-8) của file cấu hình rel_out dựng lại từ file gốc + bảng sửa (dùng để sinh và để kiểm)."""
    import os
    spec = CONFIG_FILES[rel_out]
    with open(os.path.join(code_dir, spec["base"]), "rb") as f:
        text = f.read().decode("utf-8")
    return compose_text(text, merged_edits(spec["edits"])).encode("utf-8")


def branch_spec(name: str) -> dict:
    """Bản sao mục cfgs của một nhánh mới."""
    if name not in BRANCHES:
        raise KeyError(f"nhánh {name!r} không có; chỉ có {', '.join(NEW_NEAT)}")
    return copy.deepcopy(BRANCHES[name])

"""
Đợt 14: bảng nhánh của đợt 14 (ke_hoach_dot14.md mục 3) — cấp 1–4 (giao thức P2), Waffle bản 2
==============================================================================================
Một nguồn duy nhất cho job (bench_job_r10_dot14.py), kiểm thử và script phân tích. Ba nhánh NEAT cũ lấy nguyên bảng của
đợt 13 (dot13_branches, không đổi một khóa nào); hai nhánh mới = nhánh đợt 13 + novelty lai của M5:

  N2  = NEAT + trọng số kiểu GA + cờ lai theo cha mẹ tốt hơn                (đợt 13, mạng hồi quy tối giản, 36 kết nối)
  N5  = NEAT khởi đầu cỡ GA                                                 (đợt 13, mạng truyền thẳng dày 17-8-2)
  N6  = NEAT khởi đầu cỡ GA + xen kẽ pha                                    (đợt 13)
  NS5 = N5 + novelty lai: use_novelty=True như M5 (run_ablation.ABLATION_CONFIGS["M5"]: novelty_rule "project",
        novelty_space "probe", λ tự chỉnh, không curriculum), cộng novelty_rng="own" (archive dùng bộ sinh số riêng,
        để cùng seed thì cùng quần thể đầu và cùng chuỗi bản đồ học với N5)
  NS6 = N6 + novelty lai (như NS5)
  GA  = GA B1 σ 0,01 (scripts/run_baselines.py ga_b1 --mutation-power 0.01, qua --ga-sigma 0.01 của job)

Module này không import gì của src ngoài dot13_branches (cũng không import src), nên dùng được từ script phân tích mà
không cần đặt biến môi trường của robot.
"""

from __future__ import annotations

import copy

try:                                    # chạy trong cây mã (job, kiểm thử)
    from src.neat_engine import dot13_branches as D13B
except ImportError:                     # nạp trực tiếp từ đường dẫn file (script phân tích)
    import importlib.util as _ilu
    import os as _os
    _spec = _ilu.spec_from_file_location("dot13_branches", _os.path.join(_os.path.dirname(__file__),
                                                                       "dot13_branches.py"))
    D13B = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(D13B)

OLD_NEAT = ("N2", "N5", "N6")
NOVELTY_NEAT = ("NS5", "NS6")
NEAT_BRANCHES = OLD_NEAT + NOVELTY_NEAT
NOVELTY_BASE = {"NS5": "N5", "NS6": "N6"}            # nhánh không novelty cùng cặp (kiểm định 2)
GA_SIGMA = 0.01

NOVELTY_RUNNER_KW = {"novelty_rng": "own"}


def _novelty(base: str) -> dict:
    spec = D13B.branch_spec(base)
    spec["use_novelty"] = True                       # như M5; use_curriculum vẫn False
    spec["runner_kwargs"] = dict(spec["runner_kwargs"], **NOVELTY_RUNNER_KW)
    return spec


BRANCHES = {**{k: D13B.branch_spec(k) for k in OLD_NEAT},
            **{k: _novelty(NOVELTY_BASE[k]) for k in NOVELTY_NEAT}}

INITIAL_CONNECTIONS = {k: D13B.INITIAL_CONNECTIONS[NOVELTY_BASE.get(k, k)] for k in NEAT_BRANCHES}

# Tên trong báo cáo; nhánh cũ và GA lấy từ dot13_branches (GA: ga_report_name của σ GA_SIGMA)
REPORT_NAMES = {
    **{k: D13B.REPORT_NAMES[k] for k in OLD_NEAT},
    "NS5": "NEAT + novelty + khởi đầu cỡ GA",
    "NS6": "NEAT + novelty + khởi đầu cỡ GA + xen kẽ pha",
    "GA": D13B.ga_report_name(GA_SIGMA),
}

# Thư mục nhánh trong bench_out/P2 (tên nhánh cũ như đợt 13)
DIR_NAMES = {
    **{k: D13B.DIR_NAMES[k] for k in OLD_NEAT},
    "NS5": "waffle_v2_NS5_novelty_khoidau_coga_sec12",
    "NS6": "waffle_v2_NS6_novelty_khoidau_coga_xenpha_sec12",
    "GA": D13B.GA_SIGMAS[GA_SIGMA],
}

# Thứ tự báo cáo: NEAT trước (nhánh novelty sau nhánh cùng gốc), rồi GA
REPORT_ORDER = ("N2", "N5", "N6", "NS5", "NS6", "GA")


def branch_spec(name: str) -> dict:
    """Bản sao mục cfgs của một nhánh NEAT đợt 14."""
    if name not in BRANCHES:
        raise KeyError(f"nhánh {name!r} không có; chỉ có {', '.join(NEAT_BRANCHES)}")
    return copy.deepcopy(BRANCHES[name])

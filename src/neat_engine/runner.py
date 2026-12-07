"""
NEAT Evolution Runner — Main Training Orchestrator
====================================================
Wires together:
  neat-python  ←→  RobotNavEnv  ←→  Evaluator  ←→  Novelty  ←→  Curriculum

Supports 4 experiment variants (ablation matrix M1–M6):
  - Feedforward / Recurrent
  - Distance-only / Hybrid Novelty / Pure Novelty
  - With / without Curriculum Learning

Reference
---------
- brainstorm/04_experiments/ablation_design.md (Decision #26)
- brainstorm/02_neat/config_tuning.md

Các lỗi đã sửa (báo cáo mục 9)
-------------------------------
L02  Winner cũ là genome có điểm hybrid cao nhất mọi thế hệ; điểm này ồn và chuẩn
     hóa theo thế hệ nên winner M6 chỉ đạt 4% ở cấp 1. Nay cứ val_every thế hệ
     (và ở thế hệ cuối) lấy top-k genome theo fitness THÔ, chấm trên toàn bộ bản đồ
     val (4 cấp), giữ bản sao (deepcopy) của genome có SR val cao nhất. File kết
     quả chính là champion_genome.pkl (winner_genome.pkl giữ tên cũ, cùng nội dung).
L05  Tắt curriculum: học đều trên cả 4 cấp (UniformSchedule), không còn 20 bản đồ
     phòng trống.
L13  Đánh giá song song bằng multiprocessing (src.neat_engine.parallel), workers > 1.
L14  seed đặt cho random, numpy, neat.Population và mọi lần bốc bản đồ: cùng seed
     cho cùng log, không phụ thuộc số worker.
L21  is_recurrent=None: suy ra từ feed_forward của file config.
L30  Gọi unify_initial_hidden_keys() (không làm gì khi num_hidden = 0).
L34  Curriculum có giới hạn số thế hệ mỗi cấp; summary.json ghi cấp cao nhất đã học.
In ra chỉ dùng ký tự ASCII (λ, ★ làm lỗi UnicodeEncodeError trên console cp1252).
Cảm biến (NEAT_LIDAR_MODE / NEAT_LIDAR_N, xem src/env/kinematics.py): num_inputs của config
phải bằng N + 3 (báo lỗi ngay nếu khác); summary.json ghi "sensor" ({"mode", "n"}) chỉ khi
cảm biến khác mặc định 12 tia điểm.
Cách đánh giá (backend, xem parallel.make_evaluator): mặc định "cpu" (ParallelEvaluator như cũ);
"batch" / "gpu" chạy theo lô (src/batch), cùng kết quả từng bit; summary.json ghi "backend" chỉ
khi khác "cpu".
Waffle bản 2 (NEAT_WAFFLE_V2=1): num_inputs phải bằng OBS_DIM = N + 5; chọn champion bằng nhóm 10 ứng viên tốt nhất
theo (SR val, fitness val) qua mọi lần kiểm, cuối lượt chấm lại cả nhóm trên val + toàn bộ bản đồ học, champion = SR
gộp cao nhất, hòa thì fitness (src/neat_engine/champion_pool.py; không dùng tập test); summary.json ghi
"champion_select". Tắt cờ thì luật chọn cũ giữ nguyên.

Đợt 13 (ke_hoach_dot13.md; tham số từ khóa, mặc định TẮT; tắt hết thì đường chạy trùng từng bit đợt 12):
  crossover_flag="neat"|"fitter"  "fitter" = H8: gen kết nối khớp lấy cờ bật/tắt của cha mẹ tốt hơn, bỏ luật ép tắt 75 %
                                  (nd_ops: mode "count" + h8, hoặc mode "h8" khi không đếm)
  nd=True                         gói ND của đợt 10 (H5, gồm H8; cần crossover_flag="fitter")
  phase_period=P                  H7: reporter PeriodicStructure (phase_switch.py), cấu trúc chỉ ở lần sinh sản sau thế hệ
                                  g (đếm từ 0) có (g + 1) % P == 0; trả tỉ lệ gốc trong finally
  initial_connections=N           kiểm bảng innovation của mạng đầu (N kết nối, chung mọi genome), ghi
                                  initial_innovations.json; bắt buộc khi bật bất kỳ công tắc nào khác
  renumber_innovations=True       đánh lại innovation khi đồng nhất khóa nút ẩn (mạng đầu dày; cần num_hidden > 0 và N),
                                  rồi kiểm 1 loài và lai thử N/N gen tương đồng (check_initial_alignment)
  gen_stats=True                  file gen_stats.json: thống kê mỗi thế hệ (gen_stats.py) và số con đổi cấu trúc
                                  (nd_ops chế độ "count" hoặc "nd"); không rút số ngẫu nhiên. struct_run_log (tuổi gen,
                                  nút chèn) chỉ giữ các thế hệ đã chấm; lần sinh sản thừa sau thế hệ cuối chỉ ghi số đếm
  fallback_fatal=True             sau mỗi lần chấm, evaluator báo tác vụ phải chạy lại bằng đường từng lượt (fallback)
                                  thì báo lỗi, job dừng (bộ chấm theo lô lặng lẽ chậm khi gặp trọng số np.float64)
Patch neat-python cài ở mức lớp sau khi thêm reporter, gỡ trong finally; không tạo lớp con của DefaultGenome /
DefaultReproduction (champion_genome.pkl vẫn là neat.DefaultGenome). Không rút số từ self.rng (lịch bản đồ) và không thêm
lần rút random nào trên đường mặc định. summary.json chỉ thêm khóa "dot13" khi bật công tắc; training_history.json không
đổi.

Đợt 14 (ke_hoach_dot14.md; mặc định TẮT, tắt thì đường chạy trùng từng bit đợt 13):
  novelty_rng="shared"|"own"      bộ sinh số của archive novelty (nhận ngẫu nhiên 1 %). "shared" = như M5: dùng chung
                                  self.rng với lịch bản đồ, nên khi bật novelty chuỗi bản đồ học khác nhánh không novelty
                                  cùng seed. "own" = bộ sinh số riêng default_rng([seed, 14]): cùng seed thì cùng quần thể
                                  đầu và cùng chuỗi bản đồ học với nhánh không novelty. Chỉ dùng với novelty lai
                                  (novelty_rule="project", novelty_space="probe"). Bật thì summary.json có khóa "dot14"
                                  (bản đồ probe, tham số trộn, archive cuối lượt, số lượt chạy trên bản đồ probe).
"""

from __future__ import annotations

import copy
import json
import pickle
import random
import shutil
import time
from pathlib import Path
from typing import Optional

import neat
import numpy as np

from src.env.geodesic import DEFAULT_CACHE_DIR
from src.env.kinematics import LIDAR_MODE, LIDAR_NUM_RAYS, OBS_DIM, WAFFLE_V2, sensor_summary
from src.neat_engine import nd_ops
from src.neat_engine.champion_pool import POOL_SIZE, CandidatePool, final_select_record, val_score
from src.neat_engine.curriculum import LEVELS, CurriculumManager, UniformSchedule, auto_max_gens_per_level
from src.neat_engine.evaluator import max_episode_fitness
from src.neat_engine.gen_stats import population_stats
from src.neat_engine.neat_fixes import check_initial_alignment, check_initial_table, unify_initial_hidden_keys
from src.neat_engine.novelty import (AdaptiveHybridManager, LehmanArchive, NoveltyArchive, behavior_descriptor,
                                     mc_penalized)
from src.neat_engine.parallel import (ParallelEvaluator, backend_label, check_backend_options, make_evaluator,
                                      neat_spec, resolve_backend)
from src.neat_engine.phase_switch import PeriodicStructure

CROSSOVER_FLAGS = ("neat", "fitter")
NOVELTY_RNG_MODES = ("shared", "own")
NOVELTY_RNG_TAG = 14          # đợt 14: archive dùng default_rng([seed, 14]) khi novelty_rng="own"


def novelty_generation_stats(raw, scores, novelty, steps, collisions, archive, hybrid, top_n: int = 30) -> dict:
    """Đợt 14: số đo novelty lai của một thế hệ, ghi vào gen_stats.json để giải thích kết quả (chỉ đọc, không rút số
    ngẫu nhiên): λ đang dùng, cỡ và ngưỡng archive, novelty TB / lớn nhất, số cá thể bị phạt va chạm sớm (luật × 0,2,
    novelty.mc_penalized như combine_scores), tương quan hạng Spearman giữa điểm trộn và fitness thật, và số cá thể chung
    giữa top-N theo điểm trộn và top-N theo fitness thật (N = 30 = 20 % quần thể, phần được làm cha mẹ)."""
    raw = np.asarray(raw, dtype=np.float64)
    sc = np.asarray(scores, dtype=np.float64)
    nov = np.asarray(novelty, dtype=np.float64)
    k = min(int(top_n), len(raw))
    top_s = set(np.argsort(-sc, kind="stable")[:k].tolist())
    top_r = set(np.argsort(-raw, kind="stable")[:k].tolist())
    rho = None
    if len(raw) > 2 and np.ptp(raw) > 0 and np.ptp(sc) > 0:
        from scipy.stats import spearmanr
        rho = float(spearmanr(sc, raw)[0])
    return {"lambda": float(hybrid.current_lambda), "archive_size": int(archive.size),
            "archive_threshold": float(archive.threshold), "novelty_mean": float(nov.mean()),
            "novelty_max": float(nov.max()),
            "mc_penalized": int(np.sum(mc_penalized(steps, collisions))),
            "spearman_score_raw": rho, "top_overlap": len(top_s & top_r), "top_n": k}


def train_maps_sha1(paths) -> str:
    """Đợt 14: mã băm danh sách bản đồ học của một thế hệ ("level_k/tên file", đúng thứ tự), ghi ở nhánh novelty để kiểm
    trên lượt thật rằng cùng seed thì cùng chuỗi bản đồ học với nhánh gốc (dựng lại lịch bằng UniformSchedule + seed)."""
    import hashlib
    rel = [f"{Path(p).parent.name}/{Path(p).name}" for p in paths]
    return hashlib.sha1("\n".join(rel).encode("utf-8")).hexdigest()


def check_dot13_switches(num_hidden: int, crossover_flag="neat", nd=False, phase_period=None, initial_connections=None,
                         renumber_innovations=False, gen_stats=False, fallback_fatal=False) -> dict:
    """Kiểm tổ hợp công tắc đợt 13 (ValueError khi sai); trả bản đã chuẩn hóa. num_hidden: số nút ẩn của mạng đầu
    (genome_config của file cấu hình NEAT)."""
    if crossover_flag not in CROSSOVER_FLAGS:
        raise ValueError(f"crossover_flag={crossover_flag!r}: chỉ nhận {CROSSOVER_FLAGS}")
    for name, v in (("nd", nd), ("renumber_innovations", renumber_innovations), ("gen_stats", gen_stats),
                    ("fallback_fatal", fallback_fatal)):
        if not isinstance(v, bool):
            raise ValueError(f"{name}={v!r}: phải là bool")
    if nd and crossover_flag != "fitter":
        raise ValueError("nd=True (gói ND của đợt 10) gồm luật cờ theo cha mẹ tốt hơn: cần crossover_flag='fitter'")
    if phase_period is not None and (isinstance(phase_period, bool) or not isinstance(phase_period, int)
                                     or phase_period < 2):
        raise ValueError(f"phase_period={phase_period!r}: phải là số nguyên từ 2 trở lên hoặc None")
    if initial_connections is not None and (isinstance(initial_connections, bool)
                                            or not isinstance(initial_connections, int) or initial_connections < 1):
        raise ValueError(f"initial_connections={initial_connections!r}: phải là số nguyên >= 1 hoặc None")
    if renumber_innovations and (initial_connections is None or num_hidden <= 0):
        raise ValueError("renumber_innovations=True chỉ dùng với mạng đầu có nút ẩn (num_hidden > 0) và cần "
                         "initial_connections=N để kiểm 1 loài và N/N gen tương đồng")
    if initial_connections is not None and num_hidden > 0 and not renumber_innovations:
        raise ValueError("mạng đầu có nút ẩn: không đánh lại innovation thì các genome không cùng bảng innovation "
                         "(lai ghép chép nguyên cha mẹ tốt hơn); cần renumber_innovations=True")
    others = crossover_flag != "neat" or nd or phase_period is not None or gen_stats or fallback_fatal
    if others and initial_connections is None:
        raise ValueError("nhánh mới của đợt 13 cần initial_connections=N (bảng mạng đầu lưu cùng lượt chạy, làm mốc cho "
                         "C2 và phép cắt bỏ)")
    # "on": có công tắc nào bật. Mọi công tắc khác đều cần initial_connections (kiểm ở trên), nên chỉ cần xét nó
    return {"crossover_flag": crossover_flag, "nd": nd, "phase_period": phase_period,
            "initial_connections": initial_connections, "renumber_innovations": renumber_innovations,
            "gen_stats": gen_stats, "fallback_fatal": fallback_fatal, "on": initial_connections is not None}


class NEATRunner:
    """High-level training driver for NEAT-based robot navigation."""

    def __init__(
        self,
        config_path: str | Path,
        data_dir: str | Path,
        output_dir: str | Path = "output",
        use_novelty: bool = True,
        use_curriculum: bool = True,
        is_recurrent: Optional[bool] = None,
        maps_per_eval: int = 8,
        max_generations: int = 300,
        seed: int = 0,
        workers: int = 1,
        fixed_lambda: Optional[float] = None,
        val_every: int = 10,
        val_top_k: int = 5,
        novelty_space: str = "probe",
        progress: str = "geodesic",
        geo_cache_dir: Optional[str] = None,
        max_gens_per_level: Optional[int] | str = "auto",
        promotion_threshold: float = 0.80,
        verbose: bool = True,
        novelty_rule: str = "project",
        val_key: str = "pooled",
        levels: Optional[tuple] = None,
        backend: Optional[str] = None,
        backend_options: Optional[dict] = None,
        *,
        crossover_flag: str = "neat",
        nd: bool = False,
        phase_period: Optional[int] = None,
        initial_connections: Optional[int] = None,
        renumber_innovations: bool = False,
        gen_stats: bool = False,
        fallback_fatal: bool = False,
        novelty_rng: str = "shared",
    ):
        # backend: "cpu" (mặc định, hoặc theo NEAT_EVAL_BACKEND), "batch", "gpu"; backend_options cho
        # BatchEvaluator, ví dụ {"exact": False} (chế độ device của GPU, không trùng bit)
        self.backend = resolve_backend(backend)
        self.backend_options = check_backend_options(self.backend, backend_options)
        self.backend_used: Optional[str] = None

        if novelty_space not in ("probe", "population"):
            raise ValueError("novelty_space must be 'probe' or 'population'")
        # novelty_rule: "project" = novelty lai của nhóm (M3–M6); "lehman" = novelty search thuần theo
        # Lehman & Stanley 2011 (LehmanArchive, điểm chọn lọc = novelty thô, không λ, không Minimal Criteria)
        if novelty_rule not in ("project", "lehman"):
            raise ValueError("novelty_rule must be 'project' or 'lehman'")
        if novelty_rule == "lehman" and (not use_novelty or novelty_space != "probe"):
            raise ValueError("novelty_rule='lehman' needs use_novelty=True and novelty_space='probe'")
        # Đợt 14: bộ sinh số của archive novelty (xem docstring của module)
        if novelty_rng not in NOVELTY_RNG_MODES:
            raise ValueError(f"novelty_rng={novelty_rng!r}: chỉ nhận {NOVELTY_RNG_MODES}")
        if novelty_rng == "own" and not (use_novelty and novelty_rule == "project" and novelty_space == "probe"):
            raise ValueError("novelty_rng='own' chỉ dùng với novelty lai: use_novelty=True, novelty_rule='project', "
                             "novelty_space='probe'")
        # val_key: "pooled" = SR trên mọi bản đồ val gộp lại; "per_level" = trung bình SR của từng cấp (mỗi
        # bộ dữ liệu nặng như nhau khi các ô cấp có số bản đồ val khác nhau)
        if val_key not in ("pooled", "per_level"):
            raise ValueError("val_key must be 'pooled' or 'per_level'")

        self.config_path = Path(config_path).resolve()
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)

        self.use_novelty = use_novelty
        self.use_curriculum = use_curriculum
        self.maps_per_eval = maps_per_eval
        self.max_generations = max_generations
        self.seed = int(seed)
        self.workers = workers
        self.val_every = val_every
        self.val_top_k = val_top_k
        self.novelty_space = novelty_space
        self.fixed_lambda = fixed_lambda
        self.progress = progress
        self.verbose = verbose
        self.novelty_rule = novelty_rule
        self.val_key = val_key
        self.novelty_rng = novelty_rng
        self.probe_episodes = 0
        # levels: các ô cấp trong data_dir (mặc định 1–4). Thêm ô (ví dụ 5 = BARN, 6 = mê cung Lehman) để học
        # trên nhiều bộ dữ liệu; UniformSchedule bốc maps_per_eval // số ô bản đồ mỗi ô.
        self.levels = tuple(int(x) for x in levels) if levels else LEVELS

        # NEAT config
        self.neat_config = neat.Config(
            neat.DefaultGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            str(self.config_path),
        )
        n_in = self.neat_config.genome_config.num_inputs
        if n_in != OBS_DIM:              # N + 3 (Waffle bản 2: N + 5)
            hint = "file gốc configs/neat_*.ini" if LIDAR_NUM_RAYS == 12 else f"configs/neat_*_n{LIDAR_NUM_RAYS}.ini"
            if WAFFLE_V2:
                hint = "configs/neat_*_v2.ini"
            raise ValueError(
                f"{self.config_path.name}: num_inputs = {n_in}, nhưng cảm biến ({LIDAR_MODE}, N = "
                f"{LIDAR_NUM_RAYS}) cho {OBS_DIM} đầu vào; dùng {hint} hoặc đặt NEAT_LIDAR_N cho đúng"
            )

        # Công tắc đợt 13 (mặc định tắt; xem docstring của module)
        sw = check_dot13_switches(self.neat_config.genome_config.num_hidden, crossover_flag=crossover_flag, nd=nd,
                                  phase_period=phase_period, initial_connections=initial_connections,
                                  renumber_innovations=renumber_innovations, gen_stats=gen_stats,
                                  fallback_fatal=fallback_fatal)
        self.crossover_flag = sw["crossover_flag"]
        self.nd = sw["nd"]
        self.phase_period = sw["phase_period"]
        self.initial_connections = sw["initial_connections"]
        self.renumber_innovations = sw["renumber_innovations"]
        self.gen_stats = sw["gen_stats"]
        self.fallback_fatal = sw["fallback_fatal"]
        self._dot13_on = sw["on"]
        if self.nd:
            self._struct_plan: Optional[tuple] = ("nd", False)
        elif self.gen_stats or self.phase_period is not None:
            self._struct_plan = ("count", self.crossover_flag == "fitter")
        elif self.crossover_flag == "fitter":
            self._struct_plan = ("h8", False)
        else:
            self._struct_plan = None
        self._struct_mode: Optional[str] = None      # mode của nd_ops khi đang cài trong run()
        self._phase = None                            # reporter PeriodicStructure (H7)
        self.initial_innovations: Optional[dict] = None
        self.initial_check: Optional[dict] = None
        self.gen_stats_rows: list = []
        self._struct_run_log: Optional[dict] = None
        self._struct_total = {"offspring": 0, "struct_offspring": 0}
        self._fallback_seen = 0

        # L21: suy ra kiểu mạng từ config thay vì mặc định True
        if is_recurrent is None:
            is_recurrent = not bool(self.neat_config.genome_config.feed_forward)
        self.is_recurrent = is_recurrent

        # L14: một bộ sinh số có seed cho mọi lựa chọn ngẫu nhiên của runner
        self.rng = np.random.default_rng(self.seed)

        # Lịch học: curriculum (L10, L34) hoặc đều trên 4 cấp (L05)
        if use_curriculum:
            if max_gens_per_level == "auto":
                max_gens_per_level = auto_max_gens_per_level(max_generations)
            self.schedule = CurriculumManager(
                data_dir, rng=self.rng, max_gens_per_level=max_gens_per_level,
                promotion_threshold=promotion_threshold, levels=self.levels,
            )
        else:
            self.schedule = UniformSchedule(data_dir, rng=self.rng, levels=self.levels)

        # Bản đồ val của cả 4 cấp, dùng để chọn champion (L02)
        val = self.schedule.all_val_maps()
        self.val_maps = [p for lvl in sorted(val) for p in val[lvl]]
        self.val_levels = [lvl for lvl in sorted(val) for _ in val[lvl]]

        # Novelty (L06–L09): bản đồ probe cố định = bản đồ train đầu tiên của mỗi cấp
        if use_novelty and novelty_space == "probe":
            train = self.schedule.all_train_maps()
            self.probe_maps = [train[lvl][0] for lvl in self.levels]
        else:
            self.probe_maps = []
        # Thang cố định của novelty (L08): khoảng cách lớn nhất có thể giữa hai descriptor
        # 2K chiều trong hình hộp đơn vị, sqrt(2K), nên điểm novelty chuẩn hóa không bị cắt.
        n_desc_maps = len(self.probe_maps) or maps_per_eval
        if not use_novelty:
            self.archive = None
        elif novelty_rule == "lehman":
            self.archive = LehmanArchive(n_maps=n_desc_maps)
        else:
            self.archive = NoveltyArchive(rng=self.rng if self.novelty_rng == "shared"
                                          else np.random.default_rng([self.seed, NOVELTY_RNG_TAG]))
        self.hybrid_mgr = (
            AdaptiveHybridManager(fixed_lambda=fixed_lambda, fitness_scale=max_episode_fitness(progress),
                                  novelty_scale=float(np.sqrt(2 * n_desc_maps)))
            if use_novelty else None
        )

        self.opts = {"progress": progress, "geo_cache": geo_cache_dir or DEFAULT_CACHE_DIR}

        # Champion theo validation (L02)
        self.champion = None
        self.champion_key: Optional[tuple] = None
        self.champion_gen: Optional[int] = None
        self.champion_val: Optional[dict] = None
        # Waffle bản 2: nhóm ứng viên qua mọi lần kiểm, chọn cuối lượt (champion_pool.py)
        self.pool: Optional[CandidatePool] = CandidatePool(POOL_SIZE) if WAFFLE_V2 else None
        self.champion_select: Optional[dict] = None

        # Logging
        self._gen: int = 0
        self.history: list[dict] = []
        self.train_episodes: int = 0
        self.wall_seconds: float = 0.0
        self._population = None
        self._evaluator: Optional[ParallelEvaluator] = None

        # Tạo thư mục ra sau cùng: tham số sai hay thiếu dữ liệu ở mọi bước trên thì không để lại thư mục rỗng
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ================================================================== #
    #  Main entry point                                                    #
    # ================================================================== #

    def run(self) -> neat.DefaultGenome:
        """Run the full evolutionary loop and return the validated champion."""
        random.seed(self.seed)
        np.random.seed(self.seed)
        population = neat.Population(self.neat_config, seed=self.seed)
        # L30, không làm gì khi num_hidden = 0. Đợt 13: chỉ đánh lại innovation khi bật renumber_innovations (mạng đầu
        # dày); tắt thì đúng bản đợt 12 (chỉ đổi khóa nút ẩn)
        unify_initial_hidden_keys(population, self.neat_config, renumber_innovations=self.renumber_innovations)
        self._population = population
        # Đợt 13: kiểm bảng innovation của mạng đầu (đúng initial_connections mục, chung cho mọi genome; mạng có nút ẩn
        # thì kiểm thêm 1 loài và lai thử đủ gen tương đồng), rồi ghi initial_innovations.json. Không rút số ngẫu nhiên
        if self.initial_connections is not None:
            if self.neat_config.genome_config.num_hidden > 0:
                self.initial_innovations = check_initial_alignment(population, self.neat_config,
                                                                   expected=self.initial_connections)
            else:
                self.initial_innovations = check_initial_table(population, expected=self.initial_connections)
            self._write_initial_innovations()

        # Add reporters
        if self.verbose:
            population.add_reporter(neat.StdOutReporter(False))
        stats = neat.StatisticsReporter()
        population.add_reporter(stats)
        try:
            # Đợt 13: patch neat-python (H8 / gói ND / bộ đếm) và reporter xen kẽ pha (H7), chỉ khi bật công tắc; gỡ
            # trong finally (patch ở mức lớp, có hiệu lực cho cả tiến trình)
            if self._struct_plan is not None:
                mode, h8 = self._struct_plan
                self._struct_mode = mode
                nd_ops.install(mode, h8=h8)
                nd_ops.COUNTS.generation = 1
            if self.phase_period is not None:
                self._phase = PeriodicStructure(self.neat_config.genome_config, self.phase_period)
                population.add_reporter(self._phase)

            t0 = time.time()
            # with: Pool của bộ đánh giá được đóng cả khi có lỗi (kết thúc bình thường thì close() rồi __exit__)
            with make_evaluator(self.workers, self.backend, **self.backend_options) as self._evaluator:
                self.backend_used = backend_label(self._evaluator)
                if self.verbose and self.backend_used != "cpu":     # đường mặc định không in thêm gì
                    print(f"Backend đánh giá thực dùng: {self.backend_used}", flush=True)
                library_best = population.run(self._eval_genomes, n=self.max_generations)
                if self.pool is not None and len(self.pool):
                    self._final_select()
                self._evaluator.close()
        finally:
            if self._phase is not None:
                self._phase.restore()
            if self._struct_mode is not None:
                self._struct_run_log = (self._evaluated_run_log(nd_ops.COUNTS.run_log()) if self._struct_mode != "h8"
                                        else None)
                nd_ops.uninstall()
        self.wall_seconds = time.time() - t0

        champion = self.champion if self.champion is not None else library_best
        self._save(champion, library_best)
        return champion

    # ================================================================== #
    #  Per-generation evaluation callback                                  #
    # ================================================================== #

    def _tasks(self, genomes: list, map_paths: list[str]) -> list[tuple]:
        cfg = str(self.config_path)
        return [(neat_spec(g, cfg, self.is_recurrent), map_paths, self.opts) for g in genomes]

    def _eval_genomes(
        self,
        genomes: list[tuple[int, neat.DefaultGenome]],
        config: neat.Config,
    ):
        """Evaluate all genomes in the population (called by neat-python)."""
        self._gen += 1
        gen = self._gen
        t0 = time.time()
        # Đợt 13: số con đổi cấu trúc của lần sinh sản đã tạo quần thể này (không rút số ngẫu nhiên); pha H7
        struct_counts, phase_struct = None, None
        if self._struct_mode in ("nd", "count"):
            struct_counts = nd_ops.COUNTS.take()
            nd_ops.COUNTS.generation = gen + 1       # con sinh ở cuối thế hệ này thuộc thế hệ gen + 1
            self._struct_total["offspring"] += struct_counts["offspring"]
            self._struct_total["struct_offspring"] += struct_counts["struct_offspring"]
            if self._phase is not None:
                phase_struct = self._phase.note_counts(gen, struct_counts["struct_offspring"])

        # ── Bản đồ của thế hệ này, dùng chung cho cả quần thể ─────────
        train_paths = self.schedule.get_train_maps(k=self.maps_per_eval)
        self.schedule.tick()
        n_train = len(train_paths)
        objs = [g for _, g in genomes]

        # ── Đánh giá song song (L13); bản đồ probe chạy cùng lượt ─────
        results = self._evaluator.map(self._tasks(objs, train_paths + self.probe_maps))
        self._check_fallback("học")
        self.train_episodes += len(objs) * n_train
        self.probe_episodes += len(objs) * len(self.probe_maps)

        raw = np.array([np.mean([r["fitness"] for r in res[:n_train]]) for res in results])
        solved = np.array([np.mean([r["success"] for r in res[:n_train]]) for res in results])
        steps = np.array([np.mean([r["steps"] for r in res[:n_train]]) for res in results])
        collisions = np.array([any(r["collision"] for r in res[:n_train]) for res in results])

        # ── Novelty scoring & hybrid combination ──────────────────────
        nov_stats = None
        if self.use_novelty:
            if self.probe_maps:      # L07: hành vi đo trên bản đồ probe cố định, giữ archive
                beh = np.array([behavior_descriptor([r["final_pos"] for r in res[n_train:]]) for res in results])
                use_archive = True
            else:                    # L07: chỉ so trong quần thể hiện tại (cùng bộ bản đồ)
                beh = np.array([behavior_descriptor([r["final_pos"] for r in res[:n_train]]) for res in results])
                use_archive = False
            novelty = self.archive.compute_novelty(beh, population_behaviors=beh, use_archive=use_archive)
            if self.novelty_rule == "lehman":
                self.archive.update(beh, novelty)
                final_scores = np.asarray(novelty, dtype=np.float64)   # novelty thô: chọn lọc chỉ theo novelty
            elif use_archive:
                if self.archive.size == 0:
                    self.archive.calibrate(novelty)   # ngưỡng ban đầu theo đúng thang của descriptor
                for b, s in zip(beh, novelty):
                    self.archive.try_add(b, s)
                self.archive.end_generation()
            if self.novelty_rule != "lehman":
                self.hybrid_mgr.update(float(np.max(raw)))
                final_scores = self.hybrid_mgr.combine_scores(raw, novelty, steps, collisions)
                if self.gen_stats:           # đợt 14: số đo novelty của thế hệ cho gen_stats.json (chỉ đọc)
                    nov_stats = novelty_generation_stats(raw, final_scores, novelty, steps, collisions, self.archive,
                                                         self.hybrid_mgr)
                    nov_stats["train_maps_sha1"] = train_maps_sha1(train_paths)
        else:
            final_scores = raw

        # ── Assign fitness ────────────────────────────────────────────
        for g, s in zip(objs, final_scores):
            g.fitness = float(s)

        # ── Curriculum: xét lên cấp bằng top-k theo fitness THÔ (L10) ──
        promotion = None
        level_val_sr = None
        if self.use_curriculum and self.schedule.should_evaluate(gen) and not self.schedule.is_max_level:
            top = self._top_k(objs, raw, self.val_top_k)
            res = self._evaluator.map(self._tasks(top, self.schedule.get_val_maps()))
            self._check_fallback("xét lên cấp")
            level_val_sr = float(max(np.mean([r["success"] for r in rr]) for rr in res))
            promotion = self.schedule.check_promotion(level_val_sr, generation=gen)
            if promotion and self.hybrid_mgr is not None:
                self.hybrid_mgr.reset()     # L09: thang fitness đổi khi lên cấp

        # ── Chọn champion trên val của cả 4 cấp (L02) ─────────────────
        champ_check = None
        if gen % self.val_every == 0 or gen == self.max_generations:
            champ_check = self._champion_check(objs, raw, gen)

        # ── Log ───────────────────────────────────────────────────────
        n_species = len(self._population.species.species) if self._population is not None else None
        gen_log = {
            "generation": gen,
            "level": self.schedule.current_level,
            "best_raw_fitness": float(np.max(raw)),
            "mean_raw_fitness": float(np.mean(raw)),
            "best_solved": float(np.max(solved)),
            "mean_solved": float(np.mean(solved)),
            "best_score": float(np.max(final_scores)),
            "mean_score": float(np.mean(final_scores)),
            "n_species": n_species,
            "archive_size": self.archive.size if self.archive else 0,
            "lambda": 0.0 if self.novelty_rule == "lehman" else (self.hybrid_mgr.current_lambda if self.hybrid_mgr else 1.0),
            "level_val_sr": level_val_sr,
            "promotion": promotion,
            "champion_check": champ_check,
            "seconds": round(time.time() - t0, 2),
        }
        self.history.append(gen_log)
        if self.gen_stats:              # đợt 13: file riêng gen_stats.json, chỉ đọc genome
            row = {"generation": gen, "n_species": n_species}
            row.update(population_stats(objs, raw, self.neat_config.genome_config.output_keys))
            row["phase_period"] = self.phase_period
            row["phase_structural_population"] = phase_struct
            row["phase_structural_next"] = (self._phase.structural_after(gen - 1) if self._phase is not None
                                            else None)
            if struct_counts is not None:
                row["offspring"] = struct_counts["offspring"]
                row["struct_offspring"] = struct_counts["struct_offspring"]
                row["ops"] = {k: v for k, v in struct_counts.items() if k not in ("offspring", "struct_offspring")}
            if nov_stats is not None:   # đợt 14: chỉ nhánh novelty lai (giữ hàng của nhánh khác y nguyên)
                row["novelty"] = nov_stats
            self.gen_stats_rows.append(row)

        if self.verbose:
            lam = f"  lambda={gen_log['lambda']:.2f}" if self.use_novelty else ""
            promo = f"  PROMOTED -> L{self.schedule.current_level} ({promotion})" if promotion else ""
            champ = f"  val_SR={champ_check['best_val_sr']:.2f}" if champ_check else ""
            d13 = ""
            if struct_counts is not None:   # đợt 13: số con đổi cấu trúc (S: quần thể sinh trong pha cấu trúc của H7)
                d13 = f"  struct={struct_counts['struct_offspring']}" + ("S" if phase_struct else "")
            print(
                f"  Gen {gen:4d} | L{gen_log['level']} | best_raw={gen_log['best_raw_fitness']:.2f} "
                f"mean_raw={gen_log['mean_raw_fitness']:.2f} solved={gen_log['best_solved']:.2f} "
                f"species={n_species}{lam}{promo}{champ}{d13} | {gen_log['seconds']:.1f}s",
                flush=True,
            )

    # ================================================================== #
    #  Validation                                                          #
    # ================================================================== #

    @staticmethod
    def _top_k(genomes: list, raw: np.ndarray, k: int) -> list:
        order = np.argsort(-raw, kind="stable")[:k]
        return [genomes[i] for i in order]

    def _champion_check(self, genomes: list, raw: np.ndarray, gen: int) -> dict:
        """Chấm top-k (theo fitness thô) trên toàn bộ bản đồ val; giữ genome tốt nhất (L02)."""
        top = self._top_k(genomes, raw, self.val_top_k)
        res = self._evaluator.map(self._tasks(top, self.val_maps))
        self._check_fallback("kiểm val")
        best_here = -1.0
        for g, rr in zip(top, res):
            # khóa (SR val, fitness val); per_level: mỗi cấp (bộ dữ liệu) nặng như nhau (champion_pool.val_score)
            key, per_level = val_score(rr, self.val_levels, self.val_key == "per_level")
            best_here = max(best_here, key[0])
            if self.champion_key is None or key > self.champion_key:
                self.champion = copy.deepcopy(g)
                self.champion_key = key
                self.champion_gen = gen
                self.champion_val = per_level
            if self.pool is not None:
                self.pool.offer(g.key, key, lambda g=g: copy.deepcopy(g),
                                {"generation": gen, "genome_key": int(g.key), "val_per_level": per_level})
        return {"best_val_sr": round(best_here, 4), "champion_generation": self.champion_gen,
                "champion_val_sr": round(self.champion_key[0], 4) if self.champion_key else None}

    def _final_select(self):
        """Bản 2: chấm lại các ứng viên trên val + toàn bộ bản đồ học, champion = SR gộp cao nhất, hòa thì fitness."""
        t0 = time.time()
        train = self.schedule.all_train_maps()
        train_all = [p for lvl in self.levels for p in train[lvl]]
        maps = list(self.val_maps) + train_all
        res = self._evaluator.map(self._tasks(self.pool.objs, maps))
        self._check_fallback("chọn champion cuối")
        best, self.champion_select = final_select_record(self.pool, res, len(self.val_maps), len(train_all),
                                                         self.progress, self.champion_gen, self.val_key == "pooled", t0)
        it = self.pool.items[best]
        self.champion = it["obj"]
        self.champion_key = it["key"]
        self.champion_gen = it["meta"]["generation"]
        self.champion_val = it["meta"]["val_per_level"]
        if self.verbose:
            row = self.champion_select["candidates"][best]
            print(f"  Chọn champion (bản 2): {len(self.pool)} ứng viên x {len(maps)} bản đồ -> ứng viên {best + 1} "
                  f"(thế hệ {self.champion_gen}), SR gộp {row['rescore_sr']:.3f}, fitness "
                  f"{row['rescore_fitness']:.3f} | {time.time() - t0:.1f}s", flush=True)

    # ================================================================== #
    #  Helpers                                                             #
    # ================================================================== #

    def _check_fallback(self, where: str) -> None:
        """Đợt 13, fallback_fatal: evaluator theo lô báo tác vụ phải chạy lại bằng đường từng lượt (cùng số nhưng chậm,
        thường do trọng số np.float64) thì dừng lượt chạy. Tắt công tắc thì không làm gì."""
        if not self.fallback_fatal:
            return
        st = getattr(self._evaluator, "stats", None)
        n = int(st.get("fallback_tasks", 0)) if isinstance(st, dict) else 0
        self._fallback_seen = n
        if n > 0:
            reason = getattr(getattr(self._evaluator, "_engine", None), "fallback_reason", None)
            raise RuntimeError(f"fallback_fatal: {n} tác vụ không chạy được theo lô (lúc {where}, thế hệ {self._gen}); "
                               f"lý do đầu tiên: {reason}")

    def _evaluated_run_log(self, log: dict) -> dict:
        """Đợt 13: Population.run của neat-python chạy thêm một lần sinh sản sau thế hệ được chấm cuối cùng; quần thể đó
        không bao giờ được chấm. Gen và nút chèn sinh ở lần đó (nhãn thế hệ = số thế hệ đã chấm + 1) được tách khỏi hai
        bảng tuổi gen / nút chèn, chỉ ghi số đếm. Chỉ đọc bộ đếm (không rút số ngẫu nhiên)."""
        last = int(self._gen)
        out, dropped = {}, {}
        for key in ("innovation_birth", "inserted_nodes"):
            keep, n = {}, 0
            for k, v in (log.get(key) or {}).items():
                g = v if key == "innovation_birth" else (v or {}).get("generation")
                if g is not None and g > last:
                    n += 1
                else:
                    keep[k] = v
            out[key], dropped[key] = keep, n
        out["unevaluated_reproduction"] = {
            "generation_label": last + 1, "innovation_birth": dropped["innovation_birth"],
            "inserted_nodes": dropped["inserted_nodes"],
            "note": "lần sinh sản neat-python chạy sau thế hệ được chấm cuối; quần thể đó không được chấm nên gen và nút "
                    "chèn của nó bị bỏ khỏi innovation_birth / inserted_nodes (chỉ ghi số đếm)"}
        return out

    def _write_initial_innovations(self) -> None:
        """Đợt 13: bảng innovation của mạng đầu, làm mốc cho C2 và phép cắt bỏ (ghi ngay khi bắt đầu lượt)."""
        gc = self.neat_config.genome_config
        rows = sorted([[int(k[0]), int(k[1]), int(v)] for k, v in self.initial_innovations.items()], key=lambda r: r[2])
        self.initial_check = {"n_connections": len(rows), "expected": self.initial_connections,
                              "num_hidden": int(gc.num_hidden), "renumbered": self.renumber_innovations,
                              "aligned_one_species": True if gc.num_hidden > 0 else None,
                              "file": "initial_innovations.json"}
        doc = {"num_inputs": int(gc.num_inputs), "num_outputs": int(gc.num_outputs), "num_hidden": int(gc.num_hidden),
               "initial_connection": str(gc.initial_connection), "feed_forward": bool(gc.feed_forward),
               "renumbered": self.renumber_innovations, "n_connections": len(rows), "seed": self.seed,
               "connections": rows}
        with open(self.output_dir / "initial_innovations.json", "w", encoding="utf-8", newline="\n") as f:
            json.dump(doc, f, indent=1)

    def _dot13_summary(self) -> dict:
        gc = self.neat_config.genome_config
        out = {"switches": {"crossover_flag": self.crossover_flag, "nd": self.nd, "phase_period": self.phase_period,
                            "initial_connections": self.initial_connections,
                            "renumber_innovations": self.renumber_innovations, "gen_stats": self.gen_stats,
                            "fallback_fatal": self.fallback_fatal},
               "struct_mode": self._struct_mode,
               "crossover_rule": "cờ theo cha mẹ tốt hơn (H8)" if self.crossover_flag == "fitter"
               else "luật ép tắt 75 % của neat-python",
               "initial_check": self.initial_check,
               "struct_offspring_total": self._struct_total["struct_offspring"] if self._struct_mode in ("nd", "count")
               else None,
               "offspring_total": self._struct_total["offspring"] if self._struct_mode in ("nd", "count") else None,
               "fallback_tasks": self._fallback_seen if self.fallback_fatal else None,
               "config_rates_file": {k: getattr(gc, k) for k in ("node_add_prob", "node_delete_prob", "conn_add_prob",
                                                                 "conn_delete_prob", "enabled_mutate_rate")},
               "phase": self._phase.summary(self.max_generations) if self._phase is not None else None}
        if self.gen_stats:
            out["gen_stats_file"] = "gen_stats.json"
        return out

    def _dot14_summary(self) -> dict:
        """Đợt 14: cài đặt novelty của lượt chạy (bất biến cơ chế cho chuỗi và script phân tích). Chỉ đọc."""
        hm = self.hybrid_mgr
        return {"novelty_rng": self.novelty_rng, "novelty_rng_seed": [self.seed, NOVELTY_RNG_TAG],
                "novelty_rule": self.novelty_rule, "novelty_space": self.novelty_space,
                "probe_maps": [{"level": int(lvl), "file": Path(p).name} for lvl, p in zip(self.levels, self.probe_maps)],
                "probe_episodes": int(self.probe_episodes),
                "hybrid": {"fixed_lambda": hm.fixed_lambda, "start_lambda": hm.start_lambda,
                           "base_lambda": hm.base_lambda, "exploration_lambda": hm.exploration_lambda,
                           "stagnation_limit": hm.stagnation_limit, "window": hm.window,
                           "fitness_scale": hm.fitness_scale, "novelty_scale": hm.novelty_scale},
                "archive": {"k": self.archive.k, "max_size": self.archive.max_size,
                            "final_size": self.archive.size, "final_threshold": float(self.archive.threshold)}}

    def _save(self, champion, library_best):
        out = self.output_dir
        for name, obj in (("champion_genome.pkl", champion), ("winner_genome.pkl", champion),
                          ("library_best_genome.pkl", library_best)):
            with open(out / name, "wb") as f:
                pickle.dump(obj, f)
        shutil.copyfile(self.config_path, out / "neat_config.ini")
        with open(out / "training_history.json", "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)
        summary = {
            "config": str(self.config_path),
            "seed": self.seed,
            "recurrent": self.is_recurrent,
            "novelty": self.use_novelty,
            "novelty_space": self.novelty_space if self.use_novelty else None,
            "fixed_lambda": self.fixed_lambda,
            "schedule": self.schedule.name,
            "progress": self.progress,
            "maps_per_eval": self.maps_per_eval,
            "pop_size": self.neat_config.pop_size,
            "generations": self._gen,
            "train_episodes": self.train_episodes,
            "highest_level_trained": self.schedule.highest_level,
            "promotions": self.schedule.promotions,
            "champion_generation": self.champion_gen,
            "champion_val": self.champion_val,
            "champion_val_mean": self.champion_key[0] if self.champion_key else None,
            "champion_nodes": len(champion.nodes) if champion is not None else None,
            "champion_connections": sum(1 for c in champion.connections.values() if c.enabled) if champion is not None else None,
            "wall_seconds": round(self.wall_seconds, 1),
            "workers": self.workers,
        }
        if self.novelty_rule != "project":     # chỉ ghi khi khác mặc định (giữ summary cũ y nguyên)
            summary["novelty_rule"] = self.novelty_rule
            summary["archive_final"] = {"size": self.archive.size, "threshold": self.archive.threshold}
        if self.val_key != "pooled":
            summary["val_key"] = self.val_key
        if self.levels != LEVELS:
            summary["levels"] = list(self.levels)
        sensor = sensor_summary()
        if sensor is not None:                 # cảm biến khác mặc định 12 tia điểm
            summary["sensor"] = sensor
        if self.backend_used not in (None, "cpu"):   # chạy theo lô (cùng kết quả), chỉ ghi khi khác mặc định
            summary["backend"] = self.backend_used
        if self.champion_select is not None:         # Waffle bản 2: chọn champion bằng nhóm ứng viên
            summary["champion_select"] = self.champion_select
        if self.novelty_rng != "shared":             # đợt 14: chỉ ghi khi bật (giữ summary cũ y nguyên)
            summary["dot14"] = self._dot14_summary()
        if self._dot13_on:                           # đợt 13: chỉ ghi khi bật công tắc (giữ summary cũ y nguyên)
            summary["dot13"] = self._dot13_summary()
            if self.gen_stats:
                with open(out / "gen_stats.json", "w", encoding="utf-8", newline="\n") as f:
                    json.dump({"schema": "dot13-gen-stats-1", "switches": summary["dot13"]["switches"],
                               "rows": self.gen_stats_rows, "struct_run_log": self._struct_run_log}, f, indent=1)
        with open(out / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

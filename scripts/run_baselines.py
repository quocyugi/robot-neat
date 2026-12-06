"""
Run Baselines — B1, B2 (GA mạng cố định), B5 (APF)
====================================================================================
Sửa lỗi L04: trước đây SimpleGA, APFController
không được gọi ở đâu. Script này huấn luyện và chấm các baseline theo CÙNG giao
thức với NEATRunner, để phép so Q1 công bằng:
  - cùng lịch học (--schedule uniform|curriculum, cùng lớp với NEAT, L34),
  - cùng số bản đồ mỗi thế hệ, dùng chung cho cả quần thể,
  - cùng fitness (tiến độ geodesic, L26), cùng ngân sách pop × thế hệ × bản đồ,
  - champion chọn trên val của cả 4 cấp (top-5 theo fitness, mỗi --val-every thế hệ),
  - chấm champion trên cùng các tập test (src.experiments.evaluation).

Usage
-----
    python scripts/run_baselines.py --baseline ga_b1 --seed 0 --generations 150 --workers 4
    python scripts/run_baselines.py --baseline ga_b2 --seed 0
    python scripts/run_baselines.py --baseline apf                  # B5: không học, chỉ chấm

Kết quả: output/baselines/<baseline>/seed_<seed>/ gồm champion_params.npz,
summary.json, training_history.json, test_results.json.

Cảm biến theo biến môi trường NEAT_LIDAR_MODE / NEAT_LIDAR_N (đặt trước khi chạy script,
xem src/env/kinematics.py). Lớp vào của GA là N + 3 (mặc định N = 12: [15, 8, 2] và
[15, 16, 8, 2]); summary.json ghi "sensor" khi cảm biến khác mặc định 12 tia điểm.

--backend batch | gpu chạy các lượt theo lô (src/batch, cùng kết quả từng bit với mặc định cpu);
summary.json và test_results.json ghi "backend" khi khác mặc định.

Đợt 13 (port cờ của đợt 10, bench_code_r10/scripts/run_baselines.py): --mutation-power X = σ đột biến Gauss của
SimpleGA (mặc định None = không truyền gì, SimpleGA dùng 0,02 như đợt 12: lời gọi, chuỗi số ngẫu nhiên và summary.json
trùng từng byte đợt 12). Có đặt thì summary.json ghi "mutation_power". Đổi σ không đổi số lần rút số ngẫu nhiên mỗi thế
hệ, nên cùng seed thì cùng quần thể đầu và cùng chuỗi bản đồ học với lượt σ 0,02. Không chép --schedule-rng.
--khong-in-test (đợt 13, niêm phong t100): không in bảng chấm các tập test ra stdout (số vẫn ghi vào test_results.json);
không đặt thì in như đợt 12. Chỉ đổi phần in, không đổi phép tính hay file nào.
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src.baselines.fixed_ga import SimpleGA  # noqa: E402
from src.env.geodesic import DEFAULT_CACHE_DIR  # noqa: E402
from src.env.kinematics import OBS_DIM, WAFFLE_V2, sensor_summary  # noqa: E402
from src.experiments.evaluation import evaluate_sets, find_sets, format_report  # noqa: E402
from src.neat_engine.champion_pool import POOL_SIZE, CandidatePool, params_uid, select_final  # noqa: E402
from src.neat_engine.curriculum import CurriculumManager, UniformSchedule, list_maps  # noqa: E402
from src.neat_engine.parallel import (EVAL_BACKENDS, ParallelEvaluator, backend_label, make_evaluator,  # noqa: E402
                                      mlp_spec, resolve_backend)

LAYERS = {"ga_b1": [OBS_DIM, 8, 2], "ga_b2": [OBS_DIM, 16, 8, 2]}   # OBS_DIM = N + 3 (mặc định 15; Waffle bản 2: N + 5)


def train(args, ev: ParallelEvaluator, out_dir: Path) -> tuple[np.ndarray, list[int], dict]:
    random.seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    layers = LAYERS[args.baseline]
    lv = {"levels": tuple(int(x) for x in args.levels.split(","))} if args.levels else {}   # mặc định: 4 ô cấp
    if args.schedule == "curriculum":
        schedule = CurriculumManager(args.data_dir, rng=rng, max_gens_per_level=max(10, math.ceil(args.generations / 5)), **lv)
    else:
        schedule = UniformSchedule(args.data_dir, rng=rng, **lv)
    val = schedule.all_val_maps()
    val_paths = [p for lvl in sorted(val) for p in val[lvl]]
    val_levels = np.array([lvl for lvl in sorted(val) for _ in val[lvl]])
    mutation_power = getattr(args, "mutation_power", None)          # đợt 13: None = như đợt 12
    ga_kw = {} if mutation_power is None else {"mutation_power": float(mutation_power)}
    ga = SimpleGA(layers, pop_size=args.pop, rng=rng, **ga_kw)
    opts = {"progress": "geodesic", "geo_cache": args.geo_cache or DEFAULT_CACHE_DIR}

    champion, champion_key, champion_gen, champion_val = None, None, None, None
    pool = CandidatePool(POOL_SIZE) if WAFFLE_V2 else None      # Waffle bản 2: như NEATRunner (champion_pool.py)
    history, episodes, t_start = [], 0, time.time()
    for gen in range(1, args.generations + 1):
        t0 = time.time()
        maps = schedule.get_train_maps(args.maps_per_eval)
        schedule.tick()
        res = ev.map([(mlp_spec(p, layers), maps, opts) for p in ga.population])
        fit = np.array([np.mean([r["fitness"] for r in rr]) for rr in res])
        solved = np.array([np.mean([r["success"] for r in rr]) for rr in res])
        ga.fitnesses = fit
        episodes += len(ga.population) * len(maps)

        promotion = None
        if isinstance(schedule, CurriculumManager) and schedule.should_evaluate(gen) and not schedule.is_max_level:
            top = np.argsort(-fit, kind="stable")[:5]
            rr = ev.map([(mlp_spec(ga.population[i], layers), schedule.get_val_maps(), opts) for i in top])
            promotion = schedule.check_promotion(max(np.mean([r["success"] for r in x]) for x in rr), generation=gen)

        check = None
        if gen % args.val_every == 0 or gen == args.generations:
            top = np.argsort(-fit, kind="stable")[:5]
            rr = ev.map([(mlp_spec(ga.population[i], layers), val_paths, opts) for i in top])
            best_here = -1.0
            for i, x in zip(top, rr):
                succ = np.array([r["success"] for r in x], dtype=float)
                if args.val_key == "per_level":     # mỗi cấp (bộ dữ liệu) nặng như nhau
                    sr = float(np.mean([succ[val_levels == l].mean() for l in sorted(set(val_levels.tolist()))]))
                else:
                    sr = float(succ.mean())
                key = (sr, float(np.mean([r["fitness"] for r in x])))
                best_here = max(best_here, key[0])
                if champion_key is None or key > champion_key:
                    champion, champion_key, champion_gen = ga.population[i].copy(), key, gen
                    champion_val = {int(l): round(float(succ[val_levels == l].mean()), 4) for l in sorted(set(val_levels.tolist()))}
                if pool is not None:
                    pv = {int(l): round(float(succ[val_levels == l].mean()), 4) for l in sorted(set(val_levels.tolist()))}
                    pool.offer(params_uid(ga.population[i]), key, lambda i=i: ga.population[i].copy(),
                               {"generation": gen, "val_per_level": pv})
            check = round(best_here, 4)

        history.append({"generation": gen, "level": schedule.current_level, "best_fitness": float(fit.max()),
                        "mean_fitness": float(fit.mean()), "best_solved": float(solved.max()),
                        "promotion": promotion, "val_check": check, "seconds": round(time.time() - t0, 2)})
        print(f"  Gen {gen:4d} | L{schedule.current_level} | best={fit.max():.2f} mean={fit.mean():.2f} "
              f"solved={solved.max():.2f}" + (f"  PROMOTED ({promotion})" if promotion else "")
              + (f"  val_SR={check:.2f}" if check is not None else "") + f" | {time.time() - t0:.1f}s", flush=True)
        ga.evolve()

    champion_select = None
    if pool is not None and len(pool):          # chấm lại nhóm ứng viên trên val + toàn bộ bản đồ học
        t_sel = time.time()
        train_all = [p for lvl in schedule.levels for p in list_maps(args.data_dir, "train", lvl)]
        rr = ev.map([(mlp_spec(c, layers), val_paths + train_all, opts) for c in pool.objs])
        best, table = select_final(pool, rr, len(val_paths))
        it = pool.items[best]
        old_rule_gen = champion_gen
        champion, champion_key = it["obj"], it["key"]
        champion_gen, champion_val = it["meta"]["generation"], it["meta"]["val_per_level"]
        champion_select = {
            "rule": "nhóm tối đa 10 ứng viên theo (SR val, fitness val) qua mọi lần kiểm (top-5 theo fitness học mỗi "
                    "lần); chấm lại trên val + toàn bộ bản đồ học; champion = SR gộp cao nhất, hòa thì fitness "
                    "trung bình; không dùng tập test",
            "pool_size": pool.size, "n_candidates": len(pool), "n_val": len(val_paths), "n_train": len(train_all),
            "progress": opts["progress"], "chosen_index": best, "chosen_rank_val": best + 1,
            "chosen_generation": champion_gen, "old_rule_generation": old_rule_gen, "same_as_old_rule": best == 0,
            "val_consistent": all(abs(r["rescore_val_sr"] - r["val_sr"]) < 1e-9 for r in table)
            if args.val_key == "pooled" else None,
            "seconds": round(time.time() - t_sel, 1), "candidates": table}
        print(f"  Chọn champion (bản 2): {len(pool)} ứng viên x {len(val_paths) + len(train_all)} bản đồ -> ứng viên "
              f"{best + 1} (thế hệ {champion_gen}), SR gộp {table[best]['rescore_sr']:.3f}, fitness "
              f"{table[best]['rescore_fitness']:.3f} | {time.time() - t_sel:.1f}s", flush=True)
    np.savez(out_dir / "champion_params.npz", params=champion, layers=np.array(layers))
    summary = {"baseline": args.baseline, "layers": layers, "seed": args.seed, "schedule": schedule.name,
               "pop": args.pop, "generations": args.generations, "maps_per_eval": args.maps_per_eval,
               "train_episodes": episodes, "highest_level_trained": schedule.highest_level,
               "promotions": schedule.promotions, "champion_generation": champion_gen,
               "champion_val": champion_val, "champion_val_mean": champion_key[0] if champion_key else None,
               "wall_seconds": round(time.time() - t_start, 1)}
    if args.val_key != "pooled":
        summary["val_key"] = args.val_key
    if args.levels:
        summary["levels"] = [int(x) for x in args.levels.split(",")]
    if mutation_power is not None:              # đợt 13: chỉ ghi khi có đặt
        summary["mutation_power"] = float(mutation_power)
    if champion_select is not None:
        summary["champion_select"] = champion_select
    with open(out_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    return champion, layers, summary


def main():
    from src.console import utf8_stdout
    utf8_stdout()
    ap = argparse.ArgumentParser(description="Huấn luyện và chấm các baseline B1, B2, B5")
    ap.add_argument("--baseline", required=True, choices=["ga_b1", "ga_b2", "apf"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--generations", type=int, default=150)
    ap.add_argument("--pop", type=int, default=150)
    ap.add_argument("--maps-per-eval", type=int, default=8)
    ap.add_argument("--schedule", choices=["uniform", "curriculum"], default="uniform")
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--data-dir", default="data/maps")
    ap.add_argument("--geo-cache", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--levels", type=str, default=None,
                    help="các ô cấp trong --data-dir, ví dụ 1 (chỉ một bộ) hoặc 1,2,3,4,5,6 (mặc định 1,2,3,4)")
    ap.add_argument("--val-key", choices=["pooled", "per_level"], default="pooled",
                    help="khóa chọn champion: SR gộp mọi bản đồ val (mặc định) hoặc trung bình SR từng cấp")
    ap.add_argument("--backend", choices=list(EVAL_BACKENDS), default=None,
                    help="cách đánh giá: cpu (mặc định, hoặc theo NEAT_EVAL_BACKEND), batch (NumPy theo lô), "
                         "gpu (theo lô, LiDAR + va chạm trên GPU); batch và gpu cho cùng kết quả từng bit")
    ap.add_argument("--inexact", action="store_true",
                    help="chỉ với --backend gpu: hàm siêu việt trên GPU, KHÔNG trùng bit; không dùng cho benchmark")
    ap.add_argument("--mutation-power", type=float, default=None,
                    help="đợt 13: σ đột biến Gauss của GA (mặc định: không đặt, SimpleGA dùng 0,02)")
    ap.add_argument("--khong-in-test", action="store_true",
                    help="đợt 13: không in bảng chấm các tập test ra stdout (t100 niêm phong; số vẫn ở test_results.json)")
    args = ap.parse_args()
    if args.inexact and resolve_backend(args.backend) != "gpu":
        ap.error("--inexact chỉ dùng với --backend gpu")
    if args.mutation_power is not None:
        if args.baseline not in LAYERS:
            ap.error(f"--mutation-power chỉ dùng với baseline có học {tuple(LAYERS)}")
        if not args.mutation_power > 0:
            ap.error("--mutation-power phải > 0")

    trained = args.baseline in LAYERS
    out_dir = Path(args.output_dir or (f"output/baselines/{args.baseline}" + (f"/seed_{args.seed}" if trained else "")))
    out_dir.mkdir(parents=True, exist_ok=True)
    sets = find_sets(args.data_dir)

    with make_evaluator(args.workers, args.backend, **({"exact": False} if args.inexact else {})) as ev:
        backend = backend_label(ev)
        if backend != "cpu":               # đường mặc định không in thêm gì
            print(f"Backend đánh giá thực dùng: {backend}", flush=True)
        if trained:
            params, layers, summary = train(args, ev, out_dir)
            spec = mlp_spec(params, layers)
        else:
            spec, summary = {"kind": args.baseline}, {"baseline": args.baseline}
        report = evaluate_sets(spec, sets, evaluator=ev)
        ev.close()

    sensor = sensor_summary()
    if sensor is not None:                 # cảm biến khác mặc định 12 tia điểm
        summary["sensor"] = sensor
    if backend != "cpu":                   # chạy theo lô (cùng kết quả), chỉ ghi khi khác mặc định
        summary["backend"] = backend
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    result = {"policy": args.baseline, "results": report}
    if backend != "cpu":                   # như summary.json: chỉ ghi khi khác mặc định
        result["backend"] = backend
    with open(out_dir / "test_results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n{args.baseline} (seed {args.seed})")
    if args.khong_in_test:                 # đợt 13: số chấm test không vào log (t100 niêm phong)
        print("(bảng chấm các tập test không in ra log: t100 niêm phong; số ở test_results.json)")
    else:
        print(format_report(report))
    print(f"\nĐã ghi {out_dir}")


if __name__ == "__main__":
    main()

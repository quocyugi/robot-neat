"""
Kiểm thử phần mới của đợt 14: bảng nhánh dot14_branches và công tắc novelty_rng của NEATRunner
==============================================================================================
Chạy:  python -B -X utf8 tests/test_dot14.py         (chạy bằng python như trên, không qua pytest; không dùng GPU)

Biến môi trường đọc lúc import src, nên các phép thử chạy trong tiến trình con với Waffle bản 2 và hằng fitness B như job
đợt 14 (NEAT_ROBOT=waffle NEAT_LIDAR_MODE=sector NEAT_LIDAR_N=12 NEAT_WAFFLE_V2=1, NEAT_V2_COLL / NEAR / OFFSET /
TIMEOUT / IDLE = 4 / 2 / 10 / 4 / 2). NEATRunner chạy với bộ chấm giả (kết quả mỗi lượt suy tất định từ mã băm genome và
tên bản đồ, không mô phỏng robot) trên dữ liệu cấp 1–4 của repo (data/maps), 16 bản đồ học mỗi thế hệ (4 mỗi cấp) như job
đợt 14, 4 thế hệ, seed 1000:
- bảng nhánh: N2, N5, N6 nguyên bảng đợt 13; NS5, NS6 = N5, N6 + novelty lai với novelty_rng="own"; số kết nối của mạng
  đầu; tên báo cáo; nạp được từ đường dẫn file khi không import được src (script phân tích);
- novelty_rng sai, hoặc "own" mà không phải novelty lai, bị từ chối trước khi tạo thư mục ra;
- "own": N5 và NS5 cùng seed có cùng quần thể đầu và cùng chuỗi bản đồ học ở mọi thế hệ; "shared" (như M5) làm chuỗi bản
  đồ khác N5 từ thế hệ 2;
- summary.json có khóa "dot14" chỉ khi bật "own"; gen_stats.json có khối "novelty" ở nhánh novelty, mã băm bản đồ học
  từng thế hệ khớp chuỗi bản đồ N5 đã chạy (tính lại độc lập); số đo novelty của một thế hệ trên ca nhỏ tính tay.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from _common import child_json, collect_tests, raises, result_row, run_tests, sub_env  # noqa: E402

# Waffle bản 2 + hằng fitness B (job đợt 14 đặt bằng --env); mọi biến NEAT_* khác bị bỏ khỏi môi trường tiến trình con
V14_ENV = {"NEAT_ROBOT": "waffle", "NEAT_LIDAR_MODE": "sector", "NEAT_LIDAR_N": "12", "NEAT_WAFFLE_V2": "1",
           "NEAT_V2_COLL": "4", "NEAT_V2_NEAR": "2", "NEAT_V2_OFFSET": "10", "NEAT_V2_TIMEOUT": "4", "NEAT_V2_IDLE": "2"}
DATA = ROOT / "data" / "maps"
LEVELS = (1, 2, 3, 4)
MAPS = 16                 # bản đồ học mỗi thế hệ (job đợt 14: --maps-per-eval 16, 4 mỗi cấp)
GENS = 4
SEED = 1000


# ── bộ chấm giả ──────────────────────────────────────────────────────────────
def rel(path) -> str:
    """"level_k/tên file" của một bản đồ (cách train_maps_sha1 ghi tên bản đồ)."""
    p = Path(path)
    return f"{p.parent.name}/{p.name}"


def genome_hash(g) -> str:
    """Mã băm khóa và giá trị của mọi nút (bias, response) và kết nối (trọng số, bật / tắt) của genome: cùng mã băm nghĩa
    là các giá trị này trùng từng bit."""
    nodes = [[int(k), float(n.bias).hex(), float(n.response).hex()] for k, n in sorted(g.nodes.items())]
    conns = [[int(a), int(b), float(c.weight).hex(), bool(c.enabled)] for (a, b), c in sorted(g.connections.items())]
    return hashlib.sha256(json.dumps([nodes, conns]).encode()).hexdigest()


def fake_episode(h: str, path) -> dict:
    """Kết quả giả của genome có mã băm h trên một bản đồ: chỉ phụ thuộc (h, tên bản đồ)."""
    d = hashlib.sha256(f"{h}|{rel(path)}".encode()).digest()
    u = [int.from_bytes(d[i:i + 4], "little") / 4294967296.0 for i in range(0, 28, 4)]
    success = u[0] < 0.35
    collision = not success and u[1] < 0.3
    return {"fitness": 3.0 + 10.0 * u[2] + (15.0 if success else 0.0) - (2.0 if collision else 0.0),
            "success": success, "collision": collision, "steps": int(40 + 460 * u[3]),
            "final_pos": (10.0 * u[4], 10.0 * u[5]), "length": 20.0 * u[6], "l_opt": 5.0}


class FakeEvaluator:
    """Thay make_evaluator của runner. Ghi lại mỗi lần chấm: bản đồ ("level_k/tên file") và mã băm genome theo thứ tự tác
    vụ. stats có fallback_tasks = 0 cho công tắc fallback_fatal của các nhánh."""
    backend = "cpu"

    def __init__(self):
        self.stats = {"fallback_tasks": 0}
        self.calls: list = []

    def map(self, tasks):
        hashes = [genome_hash(spec["genome"]) for spec, _, _ in tasks]
        self.calls.append({"maps": [rel(p) for p in tasks[0][1]], "genomes": hashes})
        return [[fake_episode(h, p) for p in paths] for h, (_, paths, _) in zip(hashes, tasks)]

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


# ── lượt chạy dùng chung ─────────────────────────────────────────────────────
# tên lượt -> (nhánh của bảng đợt 14, công tắc thay trong runner_kwargs)
VARIANTS = {"N5": ("N5", {}), "NS5": ("NS5", {}), "NS5_shared": ("NS5", {"novelty_rng": "shared"})}
_RUNS: dict = {}
_TMP = None


def tmp() -> Path:
    global _TMP
    if _TMP is None:
        _TMP = tempfile.TemporaryDirectory(prefix="test_dot14_")
    return Path(_TMP.name)


def jload(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def config_of(spec: dict) -> Path:
    """File cấu hình NEAT của một nhánh như job đợt 14 dựng (Waffle bản 2: thêm đuôi _v2)."""
    return ROOT / spec["config_file"].replace(".ini", "_v2.ini")


def first_train_map(level: int) -> str:
    """Tên bản đồ học đầu tiên (theo thứ tự tên) của một cấp, tức bản đồ probe của cấp đó."""
    return sorted(p.name for p in (DATA / "train" / f"level_{level}").glob("*.json"))[0]


def run(variant: str) -> dict:
    """Chạy lượt `variant` của VARIANTS với bộ chấm giả (chạy một lần, các phép thử sau dùng lại): GENS thế hệ, MAPS bản đồ
    học mỗi thế hệ, seed SEED, kiểm val mỗi 2 thế hệ. Trả các lần chấm của bước học (theo thế hệ), summary.json,
    training_history.json và các hàng của gen_stats.json."""
    if variant in _RUNS:
        return _RUNS[variant]
    from src.neat_engine import dot14_branches as D14B
    from src.neat_engine import nd_ops
    from src.neat_engine import runner as R
    name, override = VARIANTS[variant]
    spec = D14B.branch_spec(name)
    out = tmp() / variant
    fake = FakeEvaluator()
    saved = R.make_evaluator
    R.make_evaluator = lambda *a, **k: fake
    try:
        R.NEATRunner(config_of(spec), DATA, out, use_novelty=spec["use_novelty"], use_curriculum=spec["use_curriculum"],
                     is_recurrent=spec["is_recurrent"], max_generations=GENS, maps_per_eval=MAPS, seed=SEED, workers=1,
                     val_every=2, verbose=False, **dict(spec["runner_kwargs"], **override)).run()
    finally:
        R.make_evaluator = saved
        nd_ops.uninstall()
    # bước học chấm MAPS bản đồ (nhánh novelty thêm 4 bản đồ probe); kiểm val chấm 100, chọn champion cuối 1.100
    train = [c for c in fake.calls if len(c["maps"]) in (MAPS, MAPS + len(LEVELS))]
    _RUNS[variant] = {"train": train, "summary": jload(out / "summary.json"),
                      "history": jload(out / "training_history.json"),
                      "gen_stats": jload(out / "gen_stats.json")["rows"]}
    return _RUNS[variant]


# ── 1. bảng nhánh ────────────────────────────────────────────────────────────
def test_branch_table():
    from src.neat_engine import dot13_branches as D13B
    from src.neat_engine import dot14_branches as D14B
    assert D14B.NEAT_BRANCHES == ("N2", "N5", "N6", "NS5", "NS6") and set(D14B.BRANCHES) == set(D14B.NEAT_BRANCHES)
    assert D14B.NOVELTY_NEAT == ("NS5", "NS6") and D14B.NOVELTY_BASE == {"NS5": "N5", "NS6": "N6"}
    for k in D14B.OLD_NEAT:                            # nhánh cũ: nguyên bảng đợt 13, không novelty
        a = D14B.branch_spec(k)
        assert a == D13B.branch_spec(k), k
        assert a["use_novelty"] is False and "novelty_rng" not in a["runner_kwargs"], k
    for k, base in D14B.NOVELTY_BASE.items():          # nhánh novelty = nhánh gốc + novelty lai, novelty_rng="own"
        a, b = D14B.branch_spec(k), D13B.branch_spec(base)
        assert a["use_novelty"] is True and a["use_curriculum"] is False, k
        assert a["runner_kwargs"] == dict(b["runner_kwargs"], novelty_rng="own"), k
        assert dict(a, use_novelty=False, runner_kwargs=None) == dict(b, runner_kwargs=None), k
    assert D14B.INITIAL_CONNECTIONS == {"N2": 36, "N5": 152, "N6": 152, "NS5": 152, "NS6": 152}
    for k in D14B.NEAT_BRANCHES:
        assert D14B.branch_spec(k)["runner_kwargs"]["initial_connections"] == D14B.INITIAL_CONNECTIONS[k], k
    assert D14B.REPORT_ORDER == ("N2", "N5", "N6", "NS5", "NS6", "GA")
    assert set(D14B.REPORT_NAMES) == set(D14B.DIR_NAMES) == set(D14B.REPORT_ORDER)
    assert len(set(D14B.REPORT_NAMES.values())) == 6 and len(set(D14B.DIR_NAMES.values())) == 6
    assert all(D14B.REPORT_NAMES[k] == D13B.REPORT_NAMES[k] for k in D14B.OLD_NEAT)
    assert D14B.GA_SIGMA == 0.01 and D14B.REPORT_NAMES["GA"] == "GA B1 σ 0,01"
    # branch_spec trả bản sao; nhánh không thuộc đợt 14 thì KeyError
    s = D14B.branch_spec("NS5")
    s["runner_kwargs"]["novelty_rng"] = "shared"
    assert D14B.branch_spec("NS5")["runner_kwargs"]["novelty_rng"] == "own"
    raises(KeyError, lambda: D14B.branch_spec("N1"), "N1 không thuộc đợt 14")


def test_branch_table_loads_from_file_without_src():
    """Script phân tích nạp dot14_branches từ đường dẫn file khi không import được src (python -I, thư mục khác)."""
    code = ("import importlib.util as u, json, sys\n"
            "s = u.spec_from_file_location('d14', sys.argv[1])\n"
            "m = u.module_from_spec(s)\n"
            "s.loader.exec_module(m)\n"
            "print(json.dumps([m.INITIAL_CONNECTIONS, m.branch_spec('NS6'), m.REPORT_NAMES['N5'], 'src' in sys.modules]))")
    r = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", "-c", code,
                        str(ROOT / "src" / "neat_engine" / "dot14_branches.py")],
                       cwd=str(tmp()), env=sub_env(), capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr[-1500:]
    conns, ns6, name_n5, has_src = json.loads(r.stdout.strip().splitlines()[-1])
    assert has_src is False, "phép thử phải chạy khi không import được src"
    assert conns == {"N2": 36, "N5": 152, "N6": 152, "NS5": 152, "NS6": 152}, conns
    assert ns6["use_novelty"] is True and ns6["runner_kwargs"]["novelty_rng"] == "own", ns6
    assert ns6["runner_kwargs"]["phase_period"] == 5 and name_n5 == "NEAT khởi đầu cỡ GA", (ns6, name_n5)


# ── 2. novelty_rng sai bị từ chối trước khi tạo thư mục ra ───────────────────
def test_novelty_rng_rejected_before_output_dir():
    from src.neat_engine import dot14_branches as D14B
    from src.neat_engine.runner import NEATRunner
    spec = D14B.branch_spec("NS5")
    kw = {k: v for k, v in spec["runner_kwargs"].items() if k != "novelty_rng"}

    def make(out, **case):
        return NEATRunner(config_of(spec), DATA, out, use_curriculum=False, seed=SEED, verbose=False, **kw, **case)

    bad = [{"use_novelty": True, "novelty_rng": v} for v in ("own ", "OWN", "rieng", "", None)]
    bad += [{"use_novelty": False, "novelty_rng": "own"},                                  # không bật novelty
            {"use_novelty": True, "novelty_rng": "own", "novelty_rule": "lehman"},        # novelty thuần Lehman
            {"use_novelty": True, "novelty_rng": "own", "novelty_space": "population"}]   # không archive probe
    for i, case in enumerate(bad):
        out = tmp() / f"tu_choi_{i}" / "out"
        e = raises(ValueError, lambda: make(out, **case), f"không từ chối {case}")
        assert "novelty_rng" in str(e), (case, str(e))
        assert not out.parent.exists(), f"đã tạo thư mục ra dù từ chối {case}"
    good = [{"use_novelty": False}, {"use_novelty": False, "novelty_rng": "shared"},
            {"use_novelty": True, "novelty_rng": "shared"}, {"use_novelty": True, "novelty_rng": "own"}]
    for i, case in enumerate(good):
        out = tmp() / f"nhan_{i}"
        r = make(out, **case)
        assert out.is_dir() and r.novelty_rng == case.get("novelty_rng", "shared"), case


# ── 3. "own": cùng quần thể đầu, cùng chuỗi bản đồ học; "shared" thì khác ─────
def test_own_rng_same_population_and_maps():
    a, b, c = run("N5")["train"], run("NS5")["train"], run("NS5_shared")["train"]
    assert len(a) == len(b) == len(c) == GENS, (len(a), len(b), len(c))
    probes = [f"level_{lvl}/{first_train_map(lvl)}" for lvl in LEVELS]
    per_level = [f"level_{lvl}" for lvl in LEVELS for _ in range(MAPS // len(LEVELS))]
    for g, (x, y) in enumerate(zip(a, b), start=1):
        assert [m.split("/")[0] for m in x["maps"]] == per_level, f"thế hệ {g}: không đủ 4 bản đồ mỗi cấp"
        assert y["maps"] == x["maps"] + probes, f"thế hệ {g}: bản đồ học (hoặc probe) của NS5 khác N5"
    assert len({tuple(x["maps"]) for x in a}) == GENS, "bản đồ học không đổi giữa các thế hệ (phép thử vô nghĩa)"
    assert a[0]["genomes"] == b[0]["genomes"] == c[0]["genomes"], "quần thể đầu khác nhau"
    assert len(set(a[0]["genomes"])) == len(a[0]["genomes"]), "quần thể đầu có genome trùng nhau (đáng ngờ)"
    assert any(x["genomes"] != y["genomes"] for x, y in zip(a[1:], b[1:])), "novelty không đổi quần thể (đáng ngờ)"
    h5, hs = run("N5")["history"][0], run("NS5")["history"][0]
    assert (h5["best_raw_fitness"], h5["mean_raw_fitness"]) == (hs["best_raw_fitness"], hs["mean_raw_fitness"])
    # "shared" (như M5): archive rút số từ bộ sinh số của lịch bản đồ ở thế hệ 1, nên bản đồ học khác N5 từ thế hệ 2
    assert c[0]["maps"] == b[0]["maps"] and all(z["maps"][MAPS:] == probes for z in c)
    assert c[1]["maps"][:MAPS] != a[1]["maps"], "novelty_rng='shared' vẫn trùng chuỗi bản đồ của N5"


# ── 4. summary.json và gen_stats.json ────────────────────────────────────────
def test_dot14_summary_and_gen_stats():
    n5, ns5, sh = run("N5"), run("NS5"), run("NS5_shared")
    s5, ss, ssh = n5["summary"], ns5["summary"], sh["summary"]
    assert "dot14" not in s5 and s5["novelty"] is False, "nhánh không novelty không được có khóa dot14"
    assert "dot14" not in ssh and ssh["novelty"] is True, "novelty_rng='shared' không được có khóa dot14"
    assert ss["novelty"] is True and ss["novelty_space"] == "probe" and ss["fixed_lambda"] is None
    d = ss["dot14"]
    assert d["novelty_rng"] == "own" and d["novelty_rng_seed"] == [SEED, 14], d
    assert (d["novelty_rule"], d["novelty_space"]) == ("project", "probe"), d
    assert d["probe_maps"] == [{"level": lvl, "file": first_train_map(lvl)} for lvl in LEVELS], d["probe_maps"]
    # số lượt đếm lại từ bộ chấm giả: lượt probe ghi riêng, không tính vào lượt học
    n_genomes = sum(len(x["genomes"]) for x in ns5["train"])
    assert d["probe_episodes"] == n_genomes * len(LEVELS), (d["probe_episodes"], n_genomes)
    for s, r in ((s5, n5), (ss, ns5)):
        assert s["train_episodes"] == sum(len(x["genomes"]) for x in r["train"]) * MAPS, s["train_episodes"]
    hy = d["hybrid"]       # fitness B: 10 (tiến độ) + 10 (tới đích) + 5 (thời gian) + OFFSET 10 = 35; novelty: sqrt(2 x 4)
    assert hy["fitness_scale"] == 35.0 and abs(hy["novelty_scale"] - 8 ** 0.5) < 1e-12, hy
    assert hy["fixed_lambda"] is None and (hy["start_lambda"], hy["base_lambda"], hy["exploration_lambda"]) == \
        (0.5, 0.6, 0.2), hy
    ar = d["archive"]
    assert ar["k"] == 15 and ar["max_size"] == 2000, ar
    assert ar["final_size"] == ns5["history"][-1]["archive_size"] >= 1, ar
    assert ss["dot13"]["switches"] == s5["dot13"]["switches"] and "novelty_rng" not in ss["dot13"]["switches"]
    # gen_stats.json: khối "novelty" chỉ ở nhánh novelty; mã băm bản đồ học từng thế hệ khớp chuỗi bản đồ N5 đã chạy
    assert len(n5["gen_stats"]) == GENS and all("novelty" not in row for row in n5["gen_stats"])
    rows = ns5["gen_stats"]
    assert [row["generation"] for row in rows] == list(range(1, GENS + 1))
    keys = {"lambda", "archive_size", "archive_threshold", "novelty_mean", "novelty_max", "mc_penalized",
            "spearman_score_raw", "top_overlap", "top_n", "train_maps_sha1"}
    for row, call in zip(rows, n5["train"]):
        nv = row["novelty"]
        assert set(nv) == keys, sorted(nv)
        assert nv["train_maps_sha1"] == hashlib.sha1("\n".join(call["maps"]).encode("utf-8")).hexdigest(), \
            f"thế hệ {row['generation']}: mã băm bản đồ học của NS5 khác chuỗi bản đồ N5"
        assert nv["top_n"] == 30 and 0 <= nv["top_overlap"] <= 30, nv
    hist = ns5["history"]
    assert [row["novelty"]["lambda"] for row in rows] == [h["lambda"] for h in hist]
    assert [row["novelty"]["archive_size"] for row in rows] == [h["archive_size"] for h in hist]
    assert rows[0]["novelty"]["lambda"] == 0.6, "λ của thế hệ 1 là 0,6 (cập nhật trước khi trộn điểm)"
    assert ar["final_threshold"] == rows[-1]["novelty"]["archive_threshold"]
    # "shared": vẫn ghi khối novelty (gen_stats bật), mã băm bản đồ học thế hệ 2 khác N5
    rsh = sh["gen_stats"]
    assert all("novelty" in row for row in rsh)
    assert rsh[1]["novelty"]["train_maps_sha1"] != rows[1]["novelty"]["train_maps_sha1"]


def test_novelty_generation_stats_and_train_maps_sha1():
    """Số đo novelty của một thế hệ trên ca nhỏ tính tay; mã băm bản đồ học theo đúng thứ tự "level_k/tên file"."""
    from types import SimpleNamespace
    from src.neat_engine.runner import novelty_generation_stats, train_maps_sha1
    archive, hybrid = SimpleNamespace(size=7, threshold=0.25), SimpleNamespace(current_lambda=0.2)
    raw = [9.0, 8.0, 1.0, 2.0, 3.0, 7.0]       # hạng 6 5 1 2 3 4; top-3: cá thể 0, 1, 5
    scores = [9.0, 1.0, 8.0, 2.0, 3.0, 7.0]    # hạng 6 1 5 2 3 4; top-3: cá thể 0, 2, 5
    novelty = [0.1, 0.2, 0.3, 0.4, 0.5, 0.9]
    steps = [10, 29, 30, 5, 100, 12]
    collisions = [True, True, True, False, False, True]   # va chạm trước bước 30: cá thể 0, 1, 5
    st = novelty_generation_stats(raw, scores, novelty, steps, collisions, archive, hybrid, top_n=3)
    assert set(st) == {"lambda", "archive_size", "archive_threshold", "novelty_mean", "novelty_max", "mc_penalized",
                       "spearman_score_raw", "top_overlap", "top_n"}, sorted(st)
    assert (st["lambda"], st["archive_size"], st["archive_threshold"]) == (0.2, 7, 0.25), st
    assert abs(st["novelty_mean"] - 0.4) < 1e-12 and st["novelty_max"] == 0.9, st
    assert st["mc_penalized"] == 3, st
    assert abs(st["spearman_score_raw"] - 3 / 35) < 1e-12, st     # 1 - 6 x 32 / (6 x 35), không có hạng bằng nhau
    assert (st["top_n"], st["top_overlap"]) == (3, 2), st
    # quần thể nhỏ hơn top_n; fitness thật như nhau thì không tính tương quan hạng
    st = novelty_generation_stats([1.0] * 4, [4.0, 3.0, 2.0, 1.0], [0.0] * 4, [100] * 4, [False] * 4, archive, hybrid)
    assert (st["top_n"], st["top_overlap"], st["spearman_score_raw"], st["mc_penalized"]) == (4, 4, None, 0), st
    paths = [str(DATA / "train" / "level_2" / "b.json"), "x/level_1/a.json"]
    assert train_maps_sha1(paths) == hashlib.sha1(b"level_2/b.json\nlevel_1/a.json").hexdigest()
    assert train_maps_sha1(paths[::-1]) != train_maps_sha1(paths)


# ── chạy ─────────────────────────────────────────────────────────────────────
def inner():
    from src.console import utf8_stdout
    utf8_stdout()
    rows = [result_row(name, err) for name, err, _ in run_tests(collect_tests(globals(), sort=False))]
    print("@@RESULT@@" + json.dumps(rows, ensure_ascii=False), flush=True)


def main():
    from src.console import utf8_stdout
    utf8_stdout()
    r, rows = child_json([Path(__file__).resolve(), "--inner"], V14_ENV, "@@RESULT@@")
    if r.returncode != 0 or rows is None:
        print(f"  FAIL  tiến trình con lỗi (mã {r.returncode}): {r.stderr[-2000:]}")
        sys.exit(1)
    failed = 0
    for row in rows:
        if row["ok"]:
            print(f"  OK    {row['test']}")
        else:
            failed += 1
            print(f"  FAIL  {row['test']}: {row['error']}\n{row.get('trace', '')}")
    print(f"\n{len(rows) - failed}/{len(rows)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    if "--inner" in sys.argv:
        inner()
    else:
        main()

"""
Chọn champion kiểu bản 2 (NEAT_WAFFLE_V2=1): nhóm ứng viên + chấm lại cuối lượt
================================================================================
Dùng chung cho NEATRunner (src/neat_engine/runner.py) và GA (scripts/run_baselines.py), để hai họ so công bằng.

- Mỗi lần kiểm (mỗi val_every thế hệ và thế hệ cuối), top-k genome theo fitness học (như cũ, k = 5) được chấm trên
  toàn bộ bản đồ val; ứng viên được đưa vào CandidatePool với khóa (SR val, fitness val trung bình).
- CandidatePool giữ tối đa `size` (10) ứng viên tốt nhất theo khóa qua MỌI lần kiểm; khóa bằng nhau thì ứng viên vào
  trước đứng trước (sắp xếp ổn định); một ứng viên đã có (cùng uid: khóa genome NEAT, hoặc băm vectơ trọng số GA)
  không vào lần nữa (đánh giá tất định nên khóa của nó không đổi). Ứng viên đứng đầu chính là champion theo luật cũ.
- Cuối lượt: chấm lại mọi ứng viên trên val + toàn bộ bản đồ học (P1: 50 + 150 bản đồ), champion = SR gộp cao nhất trên
  các bản đồ đó, hòa thì fitness trung bình cao hơn, vẫn hòa thì ứng viên đứng trước trong nhóm. Không dùng tập test.
Phần chung của hai bên: val_score (khóa (SR val, fitness val) của một genome ở mỗi lần kiểm, dùng cả khi tắt bản 2) và
final_select_record (chọn cuối lượt + khối champion_select của summary.json), để luật và các khóa JSON chỉ viết một lần.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any, Callable, Optional

import numpy as np

POOL_SIZE = 10
# Luật chọn ghi vào champion_select["rule"] của summary.json (NEAT và GA cùng một chuỗi)
SELECT_RULE = ("nhóm tối đa 10 ứng viên theo (SR val, fitness val) qua mọi lần kiểm (top-5 theo fitness học mỗi "
               "lần); chấm lại trên val + toàn bộ bản đồ học; champion = SR gộp cao nhất, hòa thì fitness "
               "trung bình; không dùng tập test")


def params_uid(params: np.ndarray) -> str:
    """uid của một vectơ trọng số GA: sha1 của các byte float64."""
    return hashlib.sha1(np.ascontiguousarray(params, dtype=np.float64).tobytes()).hexdigest()


def val_score(results: list[dict], val_levels, per_level: bool) -> tuple[tuple[float, float], dict[int, float]]:
    """Khóa chọn champion của một genome từ các lượt chấm trên bản đồ val (cùng thứ tự với val_levels, cấp của từng bản
    đồ): (SR, fitness val trung bình), SR gộp mọi bản đồ val, hoặc trung bình SR từng cấp khi per_level (mỗi cấp, tức
    mỗi bộ dữ liệu, nặng như nhau). Trả kèm SR từng cấp (làm tròn 4 chữ số) để ghi summary.json."""
    succ = np.array([r["success"] for r in results], dtype=float)
    levels = np.asarray(val_levels)
    ids = sorted(set(levels.tolist()))
    sr = float(np.mean([succ[levels == lvl].mean() for lvl in ids])) if per_level else float(succ.mean())
    key = (sr, float(np.mean([r["fitness"] for r in results])))
    return key, {int(lvl): round(float(succ[levels == lvl].mean()), 4) for lvl in ids}


class CandidatePool:
    """Tối đa `size` ứng viên tốt nhất theo khóa (SR val, fitness val)."""

    def __init__(self, size: int = POOL_SIZE):
        self.size = int(size)
        self.items: list[dict] = []

    def offer(self, uid, key: tuple, make_obj: Callable[[], Any], meta: Optional[dict] = None) -> bool:
        """Đưa một ứng viên vào nhóm nếu nó mới và lọt top; make_obj() chỉ được gọi khi nhận (bản sao genome)."""
        if any(it["uid"] == uid for it in self.items):
            return False
        key = tuple(float(k) for k in key)
        if len(self.items) >= self.size and not key > self.items[-1]["key"]:
            return False
        self.items.append({"uid": uid, "key": key, "obj": make_obj(), "meta": dict(meta or {})})
        self.items.sort(key=lambda it: it["key"], reverse=True)       # ổn định: khóa bằng nhau giữ thứ tự vào
        del self.items[self.size:]
        return True

    def __len__(self) -> int:
        return len(self.items)

    @property
    def objs(self) -> list:
        return [it["obj"] for it in self.items]


def rescore_key(results: list[dict]) -> tuple[float, float]:
    """(SR gộp, fitness trung bình) trên các lượt chấm lại của một ứng viên."""
    succ = np.array([r["success"] for r in results], dtype=float)
    fit = np.array([r["fitness"] for r in results], dtype=float)
    return float(succ.mean()), float(fit.mean())


def select_final(pool: CandidatePool, results: list[list[dict]], n_val: int) -> tuple[int, list[dict]]:
    """Chọn champion từ kết quả chấm lại (theo thứ tự pool.items, mỗi ứng viên: n_val lượt val rồi các lượt bản đồ học).

    Trả (chỉ số được chọn, bảng ứng viên để ghi summary.json)."""
    if len(results) != len(pool.items) or not results:
        raise ValueError("số kết quả chấm lại khác số ứng viên")
    table, keys = [], []
    for rank, (it, rr) in enumerate(zip(pool.items, results)):
        k = rescore_key(rr)
        keys.append(k)
        val_sr, _ = rescore_key(rr[:n_val])
        train_sr, _ = rescore_key(rr[n_val:]) if len(rr) > n_val else (None, None)
        row = {"rank_val": rank + 1, "uid": it["uid"], "val_sr": round(it["key"][0], 4),
               "val_fitness": round(it["key"][1], 4), "rescore_sr": round(k[0], 4), "rescore_fitness": round(k[1], 4),
               "rescore_val_sr": round(val_sr, 4),
               "rescore_train_sr": round(train_sr, 4) if train_sr is not None else None,
               "n_rescore": len(rr)}
        row.update(it["meta"])
        table.append(row)
    best = max(range(len(keys)), key=lambda i: keys[i])      # max trả chỉ số đầu tiên khi khóa bằng nhau
    return best, table


def final_select_record(pool: CandidatePool, results: list[list[dict]], n_val: int, n_train: int, progress: str,
                        old_rule_generation: Optional[int], pooled: bool, t0: float) -> tuple[int, dict]:
    """Chọn champion cuối lượt (select_final) và dựng khối champion_select của summary.json.

    results: kết quả chấm lại theo thứ tự pool.items, mỗi ứng viên n_val lượt val rồi n_train lượt bản đồ học;
    old_rule_generation: thế hệ của champion theo luật cũ; pooled: khóa val là SR gộp (chỉ khi đó SR val chấm lại mới so
    được với SR val lúc vào nhóm, khóa val_consistent); t0: time.time() lúc bắt đầu bước chọn.
    Trả (chỉ số ứng viên được chọn trong pool.items, khối champion_select)."""
    best, table = select_final(pool, results, n_val)
    return best, {
        "rule": SELECT_RULE, "pool_size": pool.size, "n_candidates": len(pool), "n_val": n_val, "n_train": n_train,
        "progress": progress, "chosen_index": best, "chosen_rank_val": best + 1,
        "chosen_generation": pool.items[best]["meta"]["generation"], "old_rule_generation": old_rule_generation,
        "same_as_old_rule": best == 0,
        "val_consistent": all(abs(r["rescore_val_sr"] - r["val_sr"]) < 1e-9 for r in table) if pooled else None,
        "seconds": round(time.time() - t0, 1), "candidates": table,
    }

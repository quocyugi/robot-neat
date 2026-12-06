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
"""

from __future__ import annotations

import hashlib
from typing import Any, Callable, Optional

import numpy as np

POOL_SIZE = 10


def params_uid(params: np.ndarray) -> str:
    """uid của một vectơ trọng số GA: sha1 của các byte float64."""
    return hashlib.sha1(np.ascontiguousarray(params, dtype=np.float64).tobytes()).hexdigest()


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

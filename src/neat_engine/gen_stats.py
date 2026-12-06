"""
Đợt 13: thống kê mỗi thế hệ của các nhánh NEAT mới (ke_hoach_dot13.md mục 3, ý cuối "Chi tiết cài đặt đã chốt")
=============================================================================================================
Chỉ đọc genome và fitness của quần thể vừa chấm; không rút số ngẫu nhiên (không gọi random, np.random hay runner.rng),
không đổi genome. NEATRunner ghi các dòng này vào file riêng gen_stats.json (chỉ khi bật công tắc gen_stats), không thêm
khóa nào vào training_history.json.
Định nghĩa:
- mean_abs_w_enabled: trung bình |trọng số| trên MỌI kết nối đang bật của cả quần thể (gộp, không lấy trung bình của
  từng genome); mean_abs_w_enabled_genome: trung bình của trung bình từng genome (genome không có kết nối bật bị bỏ);
- mean_enabled_conns, mean_hidden_nodes: trung bình theo genome (nút ẩn = nút không phải nút ra, kể cả 8 nút ẩn của
  mạng đầu dày);
- best_*: genome có fitness học (thô) cao nhất của thế hệ, hòa thì genome đứng trước (np.argmax);
- n_species: số loài của quần thể đang chấm (như n_species của training_history).
Các trường pha H7 và số con đổi cấu trúc do runner thêm vào cùng dòng.
"""

from __future__ import annotations

import numpy as np


def genome_shape(g, output_keys) -> dict:
    enabled = [cg for cg in g.connections.values() if cg.enabled]
    hidden = sum(1 for k in g.nodes if k not in output_keys)
    return {"nodes": len(g.nodes), "hidden": hidden, "conns": len(g.connections), "enabled": len(enabled),
            "sum_abs_w_enabled": float(sum(abs(float(cg.weight)) for cg in enabled))}


def population_stats(genomes: list, raw, output_keys) -> dict:
    """genomes: list genome của quần thể vừa chấm (thứ tự của runner); raw: fitness học thô cùng thứ tự."""
    shapes = [genome_shape(g, output_keys) for g in genomes]
    n_en = sum(s["enabled"] for s in shapes)
    per_genome = [s["sum_abs_w_enabled"] / s["enabled"] for s in shapes if s["enabled"]]
    bi = int(np.argmax(np.asarray(raw, dtype=float)))
    b = shapes[bi]
    return {"pop": len(genomes),
            "mean_abs_w_enabled": (sum(s["sum_abs_w_enabled"] for s in shapes) / n_en) if n_en else None,
            "mean_abs_w_enabled_genome": (float(np.mean(per_genome)) if per_genome else None),
            "mean_enabled_conns": float(np.mean([s["enabled"] for s in shapes])),
            "mean_conns": float(np.mean([s["conns"] for s in shapes])),
            "mean_hidden_nodes": float(np.mean([s["hidden"] for s in shapes])),
            "best_genome_key": int(genomes[bi].key),
            "best_raw_fitness": float(np.asarray(raw, dtype=float)[bi]),
            "best_hidden_nodes": int(b["hidden"]), "best_enabled_conns": int(b["enabled"]),
            "best_conns": int(b["conns"]),
            "best_mean_abs_w_enabled": (b["sum_abs_w_enabled"] / b["enabled"]) if b["enabled"] else None}

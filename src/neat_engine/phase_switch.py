"""
Đợt 13: xen kẽ pha chỉ trọng số và pha cấu trúc (H7; ke_hoach_dot13.md mục 3, "Chi tiết cài đặt đã chốt")
=====================================================================================================
Tổng quát hóa reporter OpenStructure của đợt 10 (ket_qua_benchmark/dot10/bench_code_r10/src/neat_engine/
structure_switch.py, mở cấu trúc một lần) thành lịch tuần hoàn:
- lúc dựng (ngay sau neat.Population, trước lần sinh sản đầu tiên): lưu giá trị của nhánh cho năm tỉ lệ cấu trúc
  node_add_prob, node_delete_prob, conn_add_prob, conn_delete_prob, enabled_mutate_rate của genome_config, rồi đặt chúng
  về 0;
- trong post_evaluate của thế hệ g (đếm từ 0 như neat-python; post_evaluate chạy ngay trước reproduce của cùng vòng):
  năm tỉ lệ giữ giá trị gốc khi (g + 1) chia hết cho period, bằng 0 trong mọi trường hợp khác. Lần sinh sản ngay sau tạo
  quần thể của thế hệ g + 2 (đếm từ 1). Với period = 5 (4 lần sinh sản chỉ đột biến trọng số, 1 lần có đột biến cấu
  trúc): con có đột biến cấu trúc chỉ ở quần thể 6, 11, 16, ..., 146 (đếm từ 1, khi chạy 150 thế hệ); các thế hệ kiểm
  val 10, 20, ... không trùng thế hệ cấu trúc. Tỉ lệ ở thế hệ cấu trúc không tăng (đúng giá trị của nhánh).
- restore(): trả năm tỉ lệ về giá trị gốc (runner gọi trong finally).
Pha chỉ trọng số không rút thêm số ngẫu nhiên nào ngoài bản gốc: với năm tỉ lệ bằng 0 và single_structural_mutation =
True, DefaultGenome.mutate vẫn rút đúng một random() để chọn đột biến cấu trúc (không phép nào trúng); BoolAttribute
không rút số khi enabled_mutate_rate = 0 (khác pha cấu trúc: tỉ lệ 0,01 rút một số mỗi gen). Lai ghép giữ luật của nhánh.
Không có assert nào dừng lượt chạy: số con đổi cấu trúc (nd_ops.COUNTS) của từng quần thể được ghi lại; quần thể sinh
trong pha chỉ trọng số mà có con đổi cấu trúc ghi vào "violations", quần thể sinh trong pha cấu trúc mà không con nào
đổi cấu trúc ghi vào "struct_without_change" (có thể xảy ra do ngẫu nhiên, không phải lỗi).
"""

from __future__ import annotations

import neat.reporting

STRUCT_KEYS = ("node_add_prob", "node_delete_prob", "conn_add_prob", "conn_delete_prob", "enabled_mutate_rate")


def structural_populations(period: int, max_generations: int) -> list:
    """Các quần thể (đếm từ 1, 2..max_generations) do lần sinh sản có tỉ lệ cấu trúc bật tạo ra theo lịch."""
    return [p for p in range(2, int(max_generations) + 1) if (p - 1) % int(period) == 0]


class PeriodicStructure(neat.reporting.BaseReporter):
    """Bật năm tỉ lệ cấu trúc cho lần sinh sản sau thế hệ g (đếm từ 0) khi (g + 1) % period == 0, tắt trong mọi trường
    hợp khác."""

    def __init__(self, genome_config, period: int = 5):
        if isinstance(period, bool) or int(period) != period or int(period) < 2:
            raise ValueError(f"period={period!r}: phải là số nguyên từ 2 trở lên")
        self.gc = genome_config
        self.period = int(period)
        self.saved = {k: getattr(genome_config, k) for k in STRUCT_KEYS}
        for k in STRUCT_KEYS:
            setattr(genome_config, k, 0.0)
        self.generation = None
        self.applied: dict = {}               # thế hệ g (đếm từ 0) -> True nếu tỉ lệ cấu trúc bật cho lần sinh sản sau g
        self.counts: dict = {}                # quần thể (đếm từ 1) -> số con đổi cấu trúc (từ nd_ops.COUNTS)
        self.violations: list = []
        self.struct_without_change: list = []
        self.restored = False

    def structural_after(self, g0: int) -> bool:
        return (int(g0) + 1) % self.period == 0

    def start_generation(self, generation):
        self.generation = generation

    def post_evaluate(self, config, population, species, best_genome):
        g0 = self.generation
        on = self.structural_after(g0)
        for k, v in self.saved.items():
            setattr(self.gc, k, v if on else 0.0)
        self.applied[g0] = on

    def population_structural(self, gen1: int):
        """Quần thể gen1 (đếm từ 1) do lần sinh sản có tỉ lệ cấu trúc bật tạo ra? None với quần thể đầu (gen1 = 1)."""
        if int(gen1) <= 1:
            return None
        return self.applied.get(int(gen1) - 2)

    def note_counts(self, gen1: int, struct_offspring: int):
        """Ghi số con đổi cấu trúc của quần thể gen1 (đếm từ 1); trả pha của quần thể đó. Không assert."""
        phase = self.population_structural(gen1)
        self.counts[int(gen1)] = int(struct_offspring)
        if phase is False and struct_offspring > 0:
            self.violations.append(int(gen1))
        if phase is True and struct_offspring == 0:
            self.struct_without_change.append(int(gen1))
        return phase

    def restore(self) -> None:
        for k, v in self.saved.items():
            setattr(self.gc, k, v)
        self.restored = True

    def summary(self, max_generations: int) -> dict:
        applied_pops = [g0 + 2 for g0, on in sorted(self.applied.items()) if on]
        return {"period": self.period,
                "rule": "post_evaluate của thế hệ g (đếm từ 0): 5 tỉ lệ cấu trúc giữ giá trị gốc khi (g + 1) % period "
                        "== 0, bằng 0 khi khác",
                "rates_original": dict(self.saved),
                "structural_populations_planned": structural_populations(self.period, max_generations),
                "structural_populations_applied": [p for p in applied_pops if p <= int(max_generations)],
                "violations": list(self.violations),
                "struct_without_change": list(self.struct_without_change),
                "struct_offspring_by_population": {str(k): v for k, v in sorted(self.counts.items()) if v},
                "restored": self.restored}

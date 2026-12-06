"""
Các bản vá nhỏ quanh neat-python 2.0.0 cho pipeline NEAT của nhóm
===================================================================
Ba thứ neat-python 2.0.0 không tự làm, đã kiểm thử trong báo cáo (mục 8.13):

1. unify_initial_hidden_keys(population, config)
   Khi num_hidden > 0, neat-python cấp cho nút ẩn của MỖI genome ban đầu một khóa riêng
   (genome 1 có nút 2, genome 2 có nút 3, ...). Khoảng cách phân loài so gen theo khóa,
   nên mọi genome trông như khác hẳn nhau, mỗi genome thành một loài và quần thể sụp
   (lỗi "population size is less than num_species * min_species_size").
   Gọi một lần ngay sau neat.Population(config).

2. TargetSpeciesReporter(config, target=8)
   Ngưỡng tương thích cố định 3.0 chỉ tạo 1-2 loài với 15 đầu vào, vì neat-python chia
   khoảng cách cho số gen (30 kết nối ban đầu) nên khác biệt cấu trúc bị pha loãng.
   Reporter này tăng/giảm ngưỡng 0.1 sau mỗi thế hệ để giữ khoảng `target` loài
   (cách làm của rtNEAT, SharpNEAT, goNEAT; neat-python không có tùy chọn này).

3. ValidationChampion
   population.run() trả về genome có fitness huấn luyện cao nhất, mà fitness này ồn vì
   mỗi thế hệ chỉ chạy vài bản đồ ngẫu nhiên. Lớp này chấm top-k genome trên bản đồ
   validation định kỳ và giữ genome có tỉ lệ tới đích trung bình cao nhất.

Cách dùng trong NEATRunner.run():

    population = neat.Population(self.neat_config)
    unify_initial_hidden_keys(population, self.neat_config)
    population.add_reporter(TargetSpeciesReporter(self.neat_config, target=8))
    ...
    # trong _eval_genomes, sau khi gán fitness:
    self.champion.update(self._gen, [g for _, g in genomes])
    ...
    winner = self.champion.best_genome   # thay cho giá trị population.run() trả về

Đợt 13 (ke_hoach_dot13.md, nhánh N5, N6): port từ ket_qua_benchmark/dot10/bench_code_r10/src/neat_engine/neat_fixes.py
(đợt 10): unify_initial_hidden_keys có thêm tham số renumber_innovations, cùng ba hàm kiểm initial_innovation_table,
check_initial_table, check_initial_alignment. KHÁC đợt 10 một điểm: mặc định renumber_innovations=False, tức đúng hành vi
của mã đợt 12 (chỉ đổi khóa nút ẩn). NEATRunner chỉ truyền True cho các nhánh mạng đầu dày (công tắc
renumber_innovations), nên khi tắt mọi công tắc thì mọi cấu hình, kể cả cấu hình có nút ẩn, chạy trùng từng bit đợt 12.
Số kết nối của mạng đầu với 17 đầu vào (Waffle bản 2): mạng dày 17-8-2 truyền thẳng 17·8 + 8·2 = 152; NEAT gốc hồi quy
17·2 + 2 kết nối tự nối của nút ra = 36; mạng tối giản truyền thẳng 34.
"""

from __future__ import annotations

import copy
import random
from itertools import count
from typing import Callable, Iterable, Sequence

import neat
import neat.reporting


def unify_initial_hidden_keys(population: neat.Population, config: neat.Config,
                              renumber_innovations: bool = False) -> None:
    """Đánh lại khóa nút ẩn của quần thể ban đầu thành num_outputs, num_outputs+1, ... rồi phân loài lại.

    renumber_innovations=False (mặc định): đúng bản đợt 12, chỉ đổi khóa, giữ số innovation cũ.
    renumber_innovations=True (port đợt 10, ke_hoach_dot10.md mục 3.1): neat-python 2.0 lai ghép theo SỐ INNOVATION của
    gen kết nối (không theo khóa). Gen kết nối ban đầu nhận số innovation theo cặp (nút vào, nút ra) với khóa nút ẩn RIÊNG
    của từng genome, nên nếu chỉ đổi khóa thì các gen cùng vị trí của hai genome vẫn mang số khác nhau và lai ghép không
    ghép được chúng (0/152 gen tương đồng với mạng dày 17-8-2). Vì vậy số innovation được cấp lại theo khóa mới, qua chính
    bộ theo dõi innovation của quần thể với loại "initial_connection" (cùng cặp trong cùng thế hệ thì cùng số; genome đầu
    tiên giữ nguyên số của nó). Phải gọi ngay sau neat.Population, trước lần reproduce đầu (bảng của thế hệ chỉ bị xóa ở
    reset_generation đầu reproduce). Không rút số ngẫu nhiên. Kiểm kết quả bằng check_initial_alignment.
    Chỉ chạy khi num_hidden > 0 (cấu hình num_hidden = 0 không đổi gì).
    """
    gc = config.genome_config
    if gc.num_hidden <= 0:
        return
    n_out = gc.num_outputs
    tracker = getattr(gc, "innovation_tracker", None)
    for g in population.population.values():
        hidden = sorted(k for k in g.nodes if k >= n_out)
        mapping = {old: n_out + i for i, old in enumerate(hidden)}
        nodes, conns = {}, {}
        for k, ng in g.nodes.items():
            ng.key = mapping.get(k, k)
            nodes[ng.key] = ng
        for (a, b), cg in g.connections.items():
            cg.key = (mapping.get(a, a), mapping.get(b, b))
            if renumber_innovations and tracker is not None and hasattr(cg, "innovation"):
                cg.innovation = tracker.get_innovation_number(cg.key[0], cg.key[1], "initial_connection")
            conns[cg.key] = cg
        g.nodes, g.connections = nodes, conns
    # nút mới về sau bắt đầu từ khóa chưa dùng
    gc.node_indexer = count(n_out + gc.num_hidden)
    population.species = config.species_set_type(config.species_set_config, population.reporters)
    population.species.speciate(config, population.population, population.generation)


def initial_innovation_table(population: neat.Population) -> dict:
    """Bảng {(nút vào, nút ra): innovation} của mạng đầu, lấy từ genome có khóa nhỏ nhất (chỉ đọc).

    Đợt 13: bảng này được lưu cùng lượt chạy (initial_innovations.json), làm mốc cho C2 và phép cắt bỏ (152 mục với mạng
    dày 17-8-2, 36 với mạng hồi quy tối giản của NEAT gốc và N1–N4)."""
    g = population.population[min(population.population)]
    return {k: int(cg.innovation) for k, cg in sorted(g.connections.items())}


def _require(cond, message: str) -> None:
    """Như assert, nhưng vẫn kiểm khi chạy python -O."""
    if not cond:
        raise AssertionError(message)


def check_initial_table(population: neat.Population, expected: int | None = None) -> dict:
    """Kiểm (chỉ đọc) bảng innovation của mạng đầu rồi trả bảng đó.

    Assert: mọi genome có cùng bảng {khóa: innovation}, không hai gen chung một số, và bảng có đúng `expected` mục nếu
    có. Với num_hidden = 0, hai điều đầu đúng theo cách neat-python cấp số (cùng cặp trong thế hệ đầu thì cùng số); phép
    kiểm bắt cấu hình sai số kết nối. Không rút số ngẫu nhiên, không đổi genome.
    """
    genomes = [population.population[k] for k in sorted(population.population)]
    table = initial_innovation_table(population)
    for g in genomes:
        t = {k: int(cg.innovation) for k, cg in g.connections.items()}
        _require(t == table, f"genome {g.key}: bảng {{khóa: innovation}} khác genome {genomes[0].key}")
    _require(len(set(table.values())) == len(table), "hai gen của mạng đầu chung một số innovation")
    if expected is not None:
        _require(len(table) == expected, f"mạng đầu có {len(table)} kết nối, cần {expected}")
    return table


def check_initial_alignment(population: neat.Population, config: neat.Config, expected: int | None = None) -> dict:
    """Kiểm mạng đầu dày sau unify_initial_hidden_keys có đánh lại innovation rồi trả bảng innovation.

    Assert: (1) check_initial_table: mọi genome có cùng bảng {khóa: innovation}, đúng `expected` mục nếu có, không hai
    gen chung một số; (2) neat-python xếp quần thể vào đúng 1 loài; (3) lai thử hai genome đầu: mọi gen khớp innovation và
    khóa (152/152 với mạng dày 17-8-2), con có đủ số gen đó. Phép lai thử chạy trên bản sao, trạng thái module random được
    trả lại nguyên vẹn, nên không đổi chuỗi ngẫu nhiên của lượt chạy.
    """
    table = check_initial_table(population, expected)
    genomes = [population.population[k] for k in sorted(population.population)]
    n_species = len(population.species.species)
    _require(n_species == 1, f"quần thể ban đầu có {n_species} loài, cần đúng 1")
    if len(genomes) >= 2:
        a, b = copy.deepcopy(genomes[0]), copy.deepcopy(genomes[1])
        a.fitness, b.fitness = 1.0, 0.0
        ia = {cg.innovation: cg.key for cg in a.connections.values()}
        ib = {cg.innovation: cg.key for cg in b.connections.values()}
        homologous = sum(1 for i, k in ia.items() if ib.get(i) == k)
        state = random.getstate()
        try:
            child = config.genome_type(0)
            child.configure_crossover(a, b, config.genome_config)
        finally:
            random.setstate(state)
        _require(homologous == len(table) == len(child.connections),
                 f"lai thử: {homologous}/{len(table)} gen tương đồng, con có {len(child.connections)} gen")
    return table


class TargetSpeciesReporter(neat.reporting.BaseReporter):
    """Điều chỉnh compatibility_threshold để số loài bám quanh `target`."""

    def __init__(self, config: neat.Config, target: int = 8, step: float = 0.1, min_threshold: float = 0.3):
        self.sc = config.species_set_config
        self.target, self.step, self.min_threshold = target, step, min_threshold

    def post_evaluate(self, config, population, species, best_genome):
        n = len(species.species)
        thr = self.sc.compatibility_threshold
        if n < self.target:
            thr -= self.step
        elif n > self.target:
            thr += self.step
        self.sc.compatibility_threshold = max(self.min_threshold, thr)


class ValidationChampion:
    """Giữ genome tốt nhất theo tỉ lệ tới đích trên bản đồ validation.

    score_fn(genome) -> float trả về SR trung bình trên các cấp validation
    (ví dụ: trung bình SR của 25 bản đồ val mỗi cấp, mạng reset trạng thái mỗi tập).
    """

    def __init__(self, score_fn: Callable[[neat.DefaultGenome], float], every: int = 10, top_k: int = 5):
        self.score_fn, self.every, self.top_k = score_fn, every, top_k
        self.best_genome = None
        self.best_score = -1.0
        self.best_generation = None

    def update(self, generation: int, genomes: Iterable[neat.DefaultGenome]) -> float | None:
        if generation % self.every != 0:
            return None
        top: Sequence = sorted(genomes, key=lambda g: g.fitness, reverse=True)[: self.top_k]
        best_here = -1.0
        for g in top:
            s = float(self.score_fn(g))
            best_here = max(best_here, s)
            if s >= self.best_score:
                self.best_score, self.best_genome, self.best_generation = s, copy.deepcopy(g), generation
        return best_here

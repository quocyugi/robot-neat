"""
Đợt 10: gói phức tạp hóa không phá (ND) và bộ đếm con đổi cấu trúc cho neat-python 2.0.0
=========================================================================================
Đợt 13 (ke_hoach_dot13.md): port nguyên từ ket_qua_benchmark/dot10/bench_code_r10/src/neat_engine/nd_ops.py, thêm:
  install(mode="h8")              chế độ CHỈ thay phép lai gen kết nối (H8, nhánh N2/N4 khi không cần đếm): gen khớp lấy
                                  cờ bật/tắt của cha mẹ tốt hơn (self trong cg1.crossover(cg2) của configure_crossover;
                                  hòa fitness thì neat-python lấy genome bốc lần hai làm parent1), vẫn rút đúng hai số
                                  random() như bản gốc (weight rồi enabled), không có lần rút cho luật 75 %;
  install(mode="count", h8=True)  chế độ đếm trên toán tử gốc cộng phép lai H8 (nhánh N2, N4: runner luôn đếm). Chế độ
                                  đếm không rút thêm số nào; phép lai H8 rút đúng như bản gốc khi mọi gen đang bật.
installed() trả (mode, flag75, h8). Toán tử ND, bộ đếm và chế độ "count" giữ nguyên đợt 10.
Kế hoạch đợt 10: ke_hoach_dot10.md mục 3.3 (gói ND), 3.7 (ghi thêm), phụ lục B mục 12, 13, 22.
Port từ safe_add_connection / safe_delete_connection / install / uninstall của
KQ/dot8/bench_code_v5/src/neat_engine/safe_mutation.py; phần mới: chèn nút 0,2 và 2·w chỉ trên kết nối bật kèm
khử trùng innovation trong một thế hệ, luật cờ theo cha mẹ tốt hơn, loại trừ cấu trúc–trọng số, bộ đếm.

install(mode="nd") thay các phương thức của neat.DefaultGenome / neat.DefaultConnectionGene TRONG TIẾN TRÌNH NÀY
(tiến trình cha, nơi sinh sản chạy; worker chỉ dựng mạng nên không cần):
  DefaultGenome.mutate                   như neat-python 2.0.0: một random() chọn đột biến cấu trúc (nhánh
                                         single_structural_mutation), rồi vòng nhiễu mọi gen kết nối, rồi mọi gen
                                         nút; BỎ hai vòng nhiễu khi con đã đổi cấu trúc thật (số nút, số kết nối hoặc
                                         số kết nối bật khác trước khi đột biến)  [phần 7]
  DefaultGenome.mutate_add_node          chỉ tách kết nối đang bật (không có thì không làm gì); trọng số vào 0,2,
                                         trọng số ra 2·w, bias 0; kết nối bị tách thì tắt  [phần 3]; khử trùng: bảng
                                         của thế hệ theo khóa (nút vào, nút ra) của kết nối bị tách, cho cùng
                                         (id nút, innovation vào, innovation ra); genome đã có id nút đó thì cấp mới,
                                         không ghi đè bảng  [phần 4]
  DefaultGenome.mutate_add_connection    kết nối mới trọng số 0; trúng kết nối tắt thì bật lại với trọng số 0;
                                         trúng kết nối bật thì không làm gì  [phần 2]
  DefaultGenome.mutate_delete_connection xóa một gen tắt nếu có (random.choice); nếu không thì gen bật có
                                         |trọng số| nhỏ nhất, hòa thì khóa nhỏ hơn; không xóa nút  [phần 5]
  DefaultConnectionGene.crossover        trọng số 50/50 như cũ, cờ bật/tắt lấy theo cha mẹ tốt hơn, bỏ luật ép tắt
                                         75%; vẫn rút đúng hai số random() (cho weight rồi cho enabled) như bản gốc,
                                         nên chuỗi ngẫu nhiên không đổi khi mọi gen đang bật  [phần 6]
  install(mode="nd", flag75=True) (nhánh B2f): như trên nhưng GIỮ crossover gốc (luật ép tắt 75%).
Không ghi đè mutate_delete_node (tỉ lệ 0 trong gói ND), distance và phần phân loài.

Bảng khử trùng nằm ngay trong innovation_tracker.generation_innovations dưới khóa (vào, ra, "nd_split"), nên được
xóa cùng reset_generation() ở đầu mỗi lần reproduce mà không phải sửa InnovationTracker. Mọi lựa chọn ngẫu nhiên
dùng module random như neat-python; không rút thêm số nào ngoài các bước của bản gốc.

install(mode="count"): GIỮ toán tử gốc của neat-python (R0, B0, B2o, D1); chỉ thay DefaultGenome.mutate bằng bản
chép từng dòng của neat-python 2.0.0 cộng phần đếm (không rút số ngẫu nhiên nào, không đổi genome nào), để đếm số
con đổi cấu trúc thật (mục 3.4, 3.7). Chuỗi tiến hóa trùng từng bit với khi không cài (kiểm ở
tests/test_r10_switches.py). Lần thêm kết nối không đổi gì được tách như gói ND thành "add_conn_enabled" (trúng kết
nối đang bật) và "add_conn_rejected" (chu trình, hoặc trúng kết nối tắt mà không bật lại): trong lúc gọi
mutate_add_connection gốc, neat.genome.choice được thay tạm bằng hàm ghi lại hai giá trị mà chính random.choice trả về
(nút ra rồi nút vào), cùng đối số và cùng số lần gọi, nên không rút thêm số nào.

Bộ đếm COUNTS (theo thế hệ; runner gọi COUNTS.take() đầu mỗi _eval_genomes): số con đã đột biến, số con đổi cấu
trúc thật, số theo loại thao tác (OP_KEYS); số lần tách dùng lại bộ số của bảng khử trùng. Ghi thêm cho cả lượt:
thế hệ sinh ra của mỗi innovation tạo bởi đột biến cấu trúc (tuổi gen) và mọi nút chèn (innovation vào / ra).
Trọng số, bias mới đều là float của Python (0.0, 0.2, 2.0 * w), nên mạng chạy được theo lô (src/batch) và sum()
vẫn cộng bù.
"""

from __future__ import annotations

from random import choice, random

import neat
import neat.genome as _neat_genome
from neat.genes import DefaultConnectionGene
from neat.graphs import creates_cycle

ND_NODE_IN_WEIGHT = 0.2         # 2,5 × 0,2 = 0,5: đường mới 2w·tanh(0,5·a) ≈ w·a (mục 2.5)
ND_NODE_OUT_FACTOR = 2.0
SPLIT_TABLE_TYPE = "nd_split"    # loại thứ ba trong khóa của generation_innovations: (vào, ra, "nd_split")

# Loại thao tác cấu trúc (mục 3.7), cùng nghĩa ở gói ND và ở chế độ "count": "add_conn_enabled" = thêm trúng kết nối
# đang bật (không đổi gì); "add_conn_rejected" = bị từ chối (chu trình với mạng truyền thẳng, nối hai nút ra, hoặc trúng
# kết nối tắt khi check_structural_mutation_surer() sai); "flag_flip" là đổi cờ bật/tắt trong vòng nhiễu gen
# (enabled_mutate_rate, chỉ có với toán tử gốc).
OP_KEYS = ("add_node", "add_node_none",
           "add_conn_new", "add_conn_reenable", "add_conn_enabled", "add_conn_rejected",
           "del_conn_disabled", "del_conn_enabled", "del_conn_none",
           "del_node", "del_node_none", "flag_flip")
STRUCTURAL_OPS = ("add_node", "add_conn_new", "add_conn_reenable", "del_conn_disabled", "del_conn_enabled",
                  "del_node", "flag_flip")


class StructCounter:
    """Bộ đếm của tiến trình (sinh sản chỉ chạy ở tiến trình cha). Không rút số ngẫu nhiên, không đổi genome."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        """Xóa mọi số đếm (gọi ở đầu một lượt chạy)."""
        self._clear_generation()
        self.generation = None      # thế hệ (đếm từ 1) mà các con đang sinh sẽ thuộc về; runner đặt
        self.births: dict = {}      # innovation -> thế hệ đầu tiên có gen đó (gen sinh bởi đột biến cấu trúc)
        self.inserted: dict = {}    # id nút chèn -> {"split": [vào, ra], "in": innovation, "out": innovation, "generation"}

    def _clear_generation(self) -> None:
        self.ops = dict.fromkeys(OP_KEYS, 0)
        self.offspring = 0          # số lần mutate (số con đã đột biến)
        self.struct_offspring = 0   # số con đổi cấu trúc thật
        self.split_reused = 0       # lần tách dùng lại (id nút, innovation) của bảng khử trùng
        self.split_conflict = 0     # lần tách trúng bảng nhưng genome đã có id nút đó (cấp mới, không ghi đè)

    def op(self, outcome) -> None:
        if outcome is not None:
            self.ops[outcome] += 1

    def take(self) -> dict:
        """Số đếm từ lần take() trước (tức của lần sinh sản vừa tạo quần thể hiện tại), rồi xóa về 0."""
        out = {"offspring": self.offspring, "struct_offspring": self.struct_offspring}
        out.update(self.ops)
        out["split_reused"] = self.split_reused
        out["split_conflict"] = self.split_conflict
        self._clear_generation()
        return out

    def note_new_genes(self, genome, conn_keys_before, nodes_before) -> None:
        """Ghi thế hệ sinh ra của các gen kết nối mới và các nút mới chèn (chỉ đọc genome)."""
        gen = self.generation
        for k in genome.connections.keys() - conn_keys_before:
            self.births.setdefault(genome.connections[k].innovation, gen)
        for nid in genome.nodes.keys() - nodes_before:
            if nid in self.inserted:
                continue
            ins = [k for k in genome.connections if k[1] == nid]
            outs = [k for k in genome.connections if k[0] == nid]
            if len(ins) == 1 and len(outs) == 1:
                self.inserted[nid] = {"split": [ins[0][0], outs[0][1]], "in": genome.connections[ins[0]].innovation,
                                      "out": genome.connections[outs[0]].innovation, "generation": gen}

    def run_log(self) -> dict:
        """Phần ghi cho cả lượt (JSON được): tuổi gen và nút chèn."""
        return {"innovation_birth": {str(k): v for k, v in sorted(self.births.items())},
                "inserted_nodes": {str(k): v for k, v in sorted(self.inserted.items())}}


COUNTS = StructCounter()


def _shape(g) -> tuple:
    """(số nút, số kết nối, số kết nối bật): định nghĩa "đổi cấu trúc thật" của mục 3.3 phần 7."""
    return len(g.nodes), len(g.connections), sum(1 for cg in g.connections.values() if cg.enabled)


def _sets(g) -> tuple:
    """(tập nút, tập khóa kết nối, tập khóa kết nối bật): dùng để phân loại kết cục ở chế độ "count"."""
    return (frozenset(g.nodes), frozenset(g.connections),
            frozenset(k for k, cg in g.connections.items() if cg.enabled))


# ── Gói ND ──────────────────────────────────────────────────────────────────
def nd_add_node(self, config):
    """mutate_add_node của gói ND (phần 3, 4). Trả kết cục ("add_node" / "add_node_none") để đếm."""
    enabled = [cg for cg in self.connections.values() if cg.enabled]
    if not enabled:
        return "add_node_none"
    tracker = config.innovation_tracker
    assert tracker is not None, "Innovation tracker must be set before genome mutations."
    conn_to_split = choice(enabled)
    i, o = conn_to_split.key
    table_key = (i, o, SPLIT_TABLE_TYPE)
    hit = tracker.generation_innovations.get(table_key)
    if hit is not None and hit[0] not in self.nodes:
        new_node_id, in_innovation, out_innovation = hit
        COUNTS.split_reused += 1
    else:
        if hit is not None:
            COUNTS.split_conflict += 1
        new_node_id = config.get_new_node_key(self.nodes)
        in_innovation = tracker.get_innovation_number(i, new_node_id, 'add_node_in')
        out_innovation = tracker.get_innovation_number(new_node_id, o, 'add_node_out')
        if hit is None:
            tracker.generation_innovations[table_key] = (new_node_id, in_innovation, out_innovation)
    # Như bản gốc: create_node rút giá trị khởi tạo của mọi thuộc tính (bias, response, ...), rồi bias về 0
    ng = self.create_node(config, new_node_id)
    if hasattr(ng, "bias"):
        ng.bias = 0.0
    self.nodes[new_node_id] = ng
    conn_to_split.enabled = False
    self.add_connection(config, i, new_node_id, ND_NODE_IN_WEIGHT, True, innovation=in_innovation)
    self.add_connection(config, new_node_id, o, ND_NODE_OUT_FACTOR * conn_to_split.weight, True,
                        innovation=out_innovation)
    return "add_node"


def nd_add_connection(self, config):
    """mutate_add_connection của gói ND (phần 2): như bản gốc, kết nối mới (hoặc bật lại) mang trọng số 0."""
    assert config.innovation_tracker is not None, "Innovation tracker must be set before genome mutations."
    possible_outputs = list(self.nodes)
    out_node = choice(possible_outputs)

    possible_inputs = list((set(self.nodes) - set(config.output_keys)) | set(config.input_keys))
    in_node = choice(possible_inputs)

    key = (in_node, out_node)
    if key in self.connections:
        cg = self.connections[key]
        if cg.enabled:
            return "add_conn_enabled"
        if config.check_structural_mutation_surer():
            cg.enabled = True
            cg.weight = 0.0              # bật lại mà không đổi hành vi
            return "add_conn_reenable"
        return "add_conn_rejected"

    if in_node in config.output_keys and out_node in config.output_keys:
        return "add_conn_rejected"

    if config.feed_forward and creates_cycle(list(self.connections), key):
        return "add_conn_rejected"

    innovation = config.innovation_tracker.get_innovation_number(in_node, out_node, 'add_connection')
    cg = self.create_connection(config, in_node, out_node, innovation)
    cg.weight = 0.0                      # kết nối mới không đổi hành vi lúc sinh ra
    self.connections[cg.key] = cg
    return "add_conn_new"


def nd_delete_connection(self):
    """mutate_delete_connection của gói ND (phần 5). Không xóa nút."""
    if not self.connections:
        return "del_conn_none"
    disabled = [k for k, c in self.connections.items() if not c.enabled]
    if disabled:
        key = choice(disabled)
        outcome = "del_conn_disabled"
    else:
        key = min(self.connections, key=lambda k: (abs(self.connections[k].weight), k))
        outcome = "del_conn_enabled"
    del self.connections[key]
    return outcome


def nd_crossover(self, gene2):
    """DefaultConnectionGene.crossover của gói ND (phần 6). self là gen của cha mẹ tốt hơn (parent1 của
    DefaultGenome.configure_crossover, nơi gọi cg1.crossover(cg2))."""
    assert self.key == gene2.key
    assert hasattr(gene2, 'innovation'), "Both genes must have innovation numbers"
    assert self.innovation == gene2.innovation, (
        f"Genes with same key must have same innovation number: {self.innovation} vs {gene2.innovation}")
    new_gene = self.__class__(self.key, innovation=self.innovation)
    for a in self._gene_attributes:            # weight, enabled: hai lần random() như BaseGene.crossover
        if random() > 0.5:
            setattr(new_gene, a.name, getattr(self, a.name))
        else:
            setattr(new_gene, a.name, getattr(gene2, a.name))
    new_gene.enabled = self.enabled            # cờ theo cha mẹ tốt hơn; không có luật ép tắt 75%
    return new_gene


def _nd_struct_op(self, config, kind):
    if kind == "add_node":
        return self.mutate_add_node(config)
    if kind == "del_node":
        return "del_node" if self.mutate_delete_node(config) != -1 else "del_node_none"
    if kind == "add_conn":
        return self.mutate_add_connection(config)
    return self.mutate_delete_connection()


def nd_mutate(self, config):
    """DefaultGenome.mutate của gói ND: thứ tự rút số như neat-python 2.0.0; con đổi cấu trúc thật thì bỏ vòng nhiễu
    trọng số và bias (phần 7)."""
    COUNTS.offspring += 1
    before = _shape(self)
    conn_keys, node_keys = set(self.connections), set(self.nodes)

    if config.single_structural_mutation:
        div = max(1, (config.node_add_prob + config.node_delete_prob +
                      config.conn_add_prob + config.conn_delete_prob))
        r = random()
        if r < (config.node_add_prob / div):
            COUNTS.op(_nd_struct_op(self, config, "add_node"))
        elif r < ((config.node_add_prob + config.node_delete_prob) / div):
            COUNTS.op(_nd_struct_op(self, config, "del_node"))
        elif r < ((config.node_add_prob + config.node_delete_prob +
                   config.conn_add_prob) / div):
            COUNTS.op(_nd_struct_op(self, config, "add_conn"))
        elif r < ((config.node_add_prob + config.node_delete_prob +
                   config.conn_add_prob + config.conn_delete_prob) / div):
            COUNTS.op(_nd_struct_op(self, config, "del_conn"))
    else:
        if random() < config.node_add_prob:
            COUNTS.op(_nd_struct_op(self, config, "add_node"))
        if random() < config.node_delete_prob:
            COUNTS.op(_nd_struct_op(self, config, "del_node"))
        if random() < config.conn_add_prob:
            COUNTS.op(_nd_struct_op(self, config, "add_conn"))
        if random() < config.conn_delete_prob:
            COUNTS.op(_nd_struct_op(self, config, "del_conn"))

    if _shape(self) != before:                 # con đổi cấu trúc thật: không nhiễu trọng số, bias
        COUNTS.struct_offspring += 1
        COUNTS.note_new_genes(self, conn_keys, node_keys)
        return

    # Mutate connection genes.
    for cg in self.connections.values():
        cg.mutate(config)

    # Mutate node genes (bias, response, etc.).
    for ng in self.nodes.values():
        ng.mutate(config)


# ── Chế độ "count": toán tử gốc, chỉ đếm ─────────────────────────────────────
def _classify(kind, before, after, picks=None):
    """Kết cục của một lần gọi toán tử gốc, suy từ hai ảnh (tập nút, tập kết nối, tập kết nối bật); với thêm kết nối,
    picks là hai giá trị random.choice đã trả (nút ra, nút vào) để tách lần không đổi gì thành trúng kết nối bật / bị
    từ chối."""
    n0, c0, e0 = before
    n1, c1, e1 = after
    if kind == "add_node":
        if n1 - n0:
            return "add_node"
        if c1 - c0:                    # bản gốc: genome không có kết nối thì thêm kết nối thay cho thêm nút
            return "add_conn_new"
        if e1 - e0:
            return "add_conn_reenable"
        return "add_node_none"
    if kind == "del_node":
        return "del_node" if n0 - n1 else "del_node_none"
    if kind == "add_conn":
        if c1 - c0:
            return "add_conn_new"
        if e1 - e0:
            return "add_conn_reenable"
        if picks is not None and len(picks) == 2 and (picks[1], picks[0]) in e0:
            return "add_conn_enabled"
        return "add_conn_rejected"
    removed = c0 - c1
    if not removed:
        return "del_conn_none"
    return "del_conn_enabled" if removed & e0 else "del_conn_disabled"


def _recorded_add_connection(genome, config) -> list:
    """Gọi mutate_add_connection gốc và trả các giá trị mà random.choice trả về trong lần gọi đó (nút ra, rồi nút vào).

    neat.genome.choice (tên mà mã gốc tra lúc chạy) được thay tạm bằng hàm gọi đúng hàm cũ với cùng đối số rồi ghi lại
    kết quả, nên số lần rút và giá trị rút y như khi không ghi; tên cũ được trả lại cả khi có lỗi."""
    picks: list = []
    real = _neat_genome.choice

    def recording_choice(seq):
        v = real(seq)
        picks.append(v)
        return v

    _neat_genome.choice = recording_choice
    try:
        genome.mutate_add_connection(config)
    finally:
        _neat_genome.choice = real
    return picks


def _count_struct_op(self, config, kind):
    before = _sets(self)
    picks = None
    if kind == "add_node":
        self.mutate_add_node(config)
    elif kind == "del_node":
        self.mutate_delete_node(config)
    elif kind == "add_conn":
        picks = _recorded_add_connection(self, config)
    else:
        self.mutate_delete_connection()
    COUNTS.op(_classify(kind, before, _sets(self), picks))


def count_mutate(self, config):
    """neat.DefaultGenome.mutate của neat-python 2.0.0, chép từng dòng, cộng phần đếm (không rút thêm số ngẫu nhiên,
    không đổi genome)."""
    COUNTS.offspring += 1
    start = _sets(self)

    if config.single_structural_mutation:
        div = max(1, (config.node_add_prob + config.node_delete_prob +
                      config.conn_add_prob + config.conn_delete_prob))
        r = random()
        if r < (config.node_add_prob / div):
            _count_struct_op(self, config, "add_node")
        elif r < ((config.node_add_prob + config.node_delete_prob) / div):
            _count_struct_op(self, config, "del_node")
        elif r < ((config.node_add_prob + config.node_delete_prob +
                   config.conn_add_prob) / div):
            _count_struct_op(self, config, "add_conn")
        elif r < ((config.node_add_prob + config.node_delete_prob +
                   config.conn_add_prob + config.conn_delete_prob) / div):
            _count_struct_op(self, config, "del_conn")
    else:
        if random() < config.node_add_prob:
            _count_struct_op(self, config, "add_node")

        if random() < config.node_delete_prob:
            _count_struct_op(self, config, "del_node")

        if random() < config.conn_add_prob:
            _count_struct_op(self, config, "add_conn")

        if random() < config.conn_delete_prob:
            _count_struct_op(self, config, "del_conn")

    mid = _sets(self)

    # Mutate connection genes.
    for cg in self.connections.values():
        cg.mutate(config)

    # Mutate node genes (bias, response, etc.).
    for ng in self.nodes.values():
        ng.mutate(config)

    end = _sets(self)
    if end[2] != mid[2]:
        COUNTS.op("flag_flip")
    if end != start:
        COUNTS.struct_offspring += 1
        COUNTS.note_new_genes(self, start[1], start[0])


# ── Cài / gỡ ───────────────────────────────────────────────────────────────
MODES = ("nd", "count", "h8")
_ORIGINAL: dict = {}
_STATE = {"mode": None, "flag75": False, "h8": False}


def _capture_originals() -> None:
    if _ORIGINAL:
        return
    if neat.__version__ != "2.0.0":
        raise RuntimeError(f"nd_ops chép mutate của neat-python 2.0.0, nhưng bản đang dùng là {neat.__version__}")
    g = neat.DefaultGenome
    _ORIGINAL.update(mutate=g.__dict__["mutate"], mutate_add_node=g.__dict__["mutate_add_node"],
                     mutate_add_connection=g.__dict__["mutate_add_connection"],
                     mutate_delete_connection=g.__dict__["mutate_delete_connection"],
                     crossover=DefaultConnectionGene.__dict__.get("crossover"))   # None: thừa kế BaseGene.crossover


def install(mode: str = "nd", flag75: bool = False, h8: bool = False) -> None:
    """Cài gói ND (mode="nd"; flag75=True giữ luật ép tắt 75% của crossover gốc, nhánh B2f), chỉ bộ đếm trên toán tử
    gốc (mode="count"; h8=True thêm phép lai H8), hoặc chỉ phép lai H8 (mode="h8"). Xóa bộ đếm. Cài lại khi đã cài thì
    gỡ bản cũ trước."""
    if mode not in MODES:
        raise ValueError(f"mode={mode!r}: chỉ nhận {MODES}")
    if flag75 and mode != "nd":
        raise ValueError("flag75 chỉ có nghĩa với mode='nd' (nhánh B2f)")
    if h8 and mode != "count":
        raise ValueError("h8=True chỉ dùng với mode='count' (mode='nd' đã gồm H8; mode='h8' là H8 riêng)")
    _capture_originals()
    uninstall()
    g = neat.DefaultGenome
    if mode == "nd":
        g.mutate = nd_mutate
        g.mutate_add_node = nd_add_node
        g.mutate_add_connection = nd_add_connection
        g.mutate_delete_connection = nd_delete_connection
        if not flag75:
            DefaultConnectionGene.crossover = nd_crossover
    elif mode == "count":
        g.mutate = count_mutate
        if h8:
            DefaultConnectionGene.crossover = nd_crossover
    else:                                       # "h8": chỉ phép lai gen kết nối
        DefaultConnectionGene.crossover = nd_crossover
    crossover_fitter = (mode == "nd" and not flag75) or mode == "h8" or bool(h8)
    _STATE.update(mode=mode, flag75=bool(flag75), h8=crossover_fitter)
    COUNTS.reset()


def uninstall() -> None:
    """Trả lại mọi phương thức gốc (gọi lại vô hại)."""
    if _ORIGINAL:
        g = neat.DefaultGenome
        g.mutate = _ORIGINAL["mutate"]
        g.mutate_add_node = _ORIGINAL["mutate_add_node"]
        g.mutate_add_connection = _ORIGINAL["mutate_add_connection"]
        g.mutate_delete_connection = _ORIGINAL["mutate_delete_connection"]
        if _ORIGINAL["crossover"] is None:
            if "crossover" in DefaultConnectionGene.__dict__:
                del DefaultConnectionGene.crossover
        else:
            DefaultConnectionGene.crossover = _ORIGINAL["crossover"]
    _STATE.update(mode=None, flag75=False, h8=False)


def installed() -> tuple:
    """(mode, flag75, h8) đang cài; h8 = phép lai gen kết nối lấy cờ theo cha mẹ tốt hơn (mode "nd" không flag75,
    mode "h8", hoặc mode "count" với h8=True). (None, False, False) khi chưa cài."""
    return _STATE["mode"], _STATE["flag75"], _STATE["h8"]

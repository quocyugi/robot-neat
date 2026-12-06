# Benchmark robot Waffle bản 2 trên BARN 2D (đợt 13): 5 thuật toán

## Thiết lập chung

- Robot TurtleBot3 Waffle Pi bản 2: thân chữ nhật 0,281 × 0,306 m; lệnh v = 0,13 · (1 + o1) m/s, ω = 1,82 · o2 rad/s; cảm biến
  12 quạt 30°, tầm 3,5 m; 17 đầu vào (12 quạt, 3 đầu vào hướng đích, v và ω của bước trước). Bật bằng
  `--robot waffle --v2 1 --sensor sector:12`.
- Chỉ học trên BARN: 150 bản đồ học, 50 bản đồ val. 150 thế hệ × 150 cá thể × 16 bản đồ mỗi thế hệ = 360.000 lượt học.
- Fitness B: phạt va chạm 4, phạt suýt chạm 2, phạt hết giờ 4, phạt đứng yên 2, hằng cộng 10.
- Chọn champion bằng val: mỗi 10 thế hệ chấm 5 cá thể tốt nhất trên 50 bản đồ val, giữ nhóm 10 ứng viên; cuối lượt chấm lại
  cả nhóm trên 50 bản đồ val + 150 bản đồ học, lấy SR cao nhất.
- Chấm: t100 = test_barn + test_barn2 (100 bản đồ); mê cung Lehman (2 mê cung).
- SR: tỉ lệ tới đích; CR: tỉ lệ va chạm; hết giờ = 100 − SR − CR; SPL dùng đường tối ưu của bản đồ; MTT: thời gian trung bình
  của các lượt tới đích (giây).

## Năm thuật toán

| Thuật toán | Tên trong lệnh | Mạng ban đầu | Trọng số | Cấu trúc |
|---|---|---|---|---|
| NEAT khởi đầu cỡ GA | `N5` | truyền thẳng dày 17-8-2: 152 kết nối + 10 bias = 162 tham số, bằng GA B1 | kiểu GA: khởi tạo σ 0,2; mọi trọng số đột biến nhỏ (độ lớn 0,02), không gán lại | tiến hóa từ thế hệ 1 bằng toán tử không phá: thêm kết nối 0,15, thêm nút 0,03, xóa kết nối 0,01; gen khớp lấy cờ bật / tắt của cha mẹ tốt hơn |
| NEAT khởi đầu cỡ GA + xen kẽ pha | `N6` | như trên | như trên | như trên, nhưng xen kẽ pha: 4 lần sinh sản chỉ đột biến trọng số, 1 lần có đột biến cấu trúc |
| NEAT + trọng số kiểu GA | `N1` | hồi quy tối giản: 17 đầu vào nối thẳng 2 đầu ra + 2 vòng tự nối (36 kết nối) | kiểu GA (như trên) | toán tử cấu trúc gốc của NEAT |
| NEAT + trọng số kiểu GA + xen kẽ pha | `N3` | như trên | kiểu GA | như trên, xen kẽ pha |
| GA B1 σ 0,01 | `ga_b1 --ga-sigma 0.01` | MLP 17-8-2 cố định (162 tham số) | đột biến Gauss độ lớn 0,01 | không đổi |

Cấu hình: `configs/neat_dense_ff_v2.ini` (hai thuật toán khởi đầu cỡ GA), `configs/neat_recurrent_gaw_v2.ini` (hai thuật toán
trọng số kiểu GA); bảng thuật toán ở `src/neat_engine/dot13_branches.py`.

## Kết quả trên cùng seed 0–2 (3 seed mỗi thuật toán, chỉ mô tả)

SR val là số dùng để chọn cấu hình; số t100 được chấm một lần cuối mỗi lượt. A val: SR val của champion trừ SR val khi cắt bỏ
mọi nút và kết nối mọc thêm so với mạng ban đầu (đo phần đóng góp của cấu trúc NEAT mọc thêm).

| Thuật toán | SR val | SR t100 | min–max | test_barn | test_barn2 | CR | Hết giờ | SPL | MTT (s) | Lehman | A val |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NEAT khởi đầu cỡ GA | 80,7 | **76,0** | 72–83 | 80,7 | 71,3 | 24,0 | 0,0 | 70,5 | 42,67 | 0/6 | 11,3 |
| NEAT khởi đầu cỡ GA + xen kẽ pha | 78,7 | **76,0** | 75–77 | 76,0 | 76,0 | 24,0 | 0,0 | 71,6 | 40,72 | 0/6 | 2,0 |
| NEAT + trọng số kiểu GA | 71,3 | **63,3** | 57–75 | 62,7 | 64,0 | 35,3 | 1,3 | 57,5 | 51,87 | 0/6 | 49,3 |
| NEAT + trọng số kiểu GA + xen kẽ pha | 82,0 | **72,7** | 71–75 | 78,7 | 66,7 | 27,3 | 0,0 | 62,3 | 46,56 | 0/6 | 82,0 |
| GA B1 σ 0,01 | 84,0 | **76,7** | 68–82 | 78,7 | 74,7 | 23,0 | 0,3 | 68,8 | 45,98 | 0/6 | – |

Theo seed:

| Thuật toán | Seed | SR val | SR t100 | test_barn | test_barn2 | CR | Hết giờ | SPL | MTT (s) |
|---|---|---|---|---|---|---|---|---|---|
| NEAT khởi đầu cỡ GA | 0 | 88 | 83 | 92 | 74 | 17 | 0 | 74,5 | 43,97 |
| NEAT khởi đầu cỡ GA | 1 | 78 | 73 | 74 | 72 | 27 | 0 | 69,8 | 40,75 |
| NEAT khởi đầu cỡ GA | 2 | 76 | 72 | 76 | 68 | 28 | 0 | 67,3 | 43,10 |
| NEAT khởi đầu cỡ GA + xen kẽ pha | 0 | 82 | 76 | 80 | 72 | 24 | 0 | 70,3 | 44,11 |
| NEAT khởi đầu cỡ GA + xen kẽ pha | 1 | 78 | 77 | 74 | 80 | 23 | 0 | 72,4 | 39,19 |
| NEAT khởi đầu cỡ GA + xen kẽ pha | 2 | 76 | 75 | 74 | 76 | 25 | 0 | 72,1 | 38,86 |
| NEAT + trọng số kiểu GA | 0 | 66 | 58 | 58 | 58 | 40 | 2 | 56,9 | 36,23 |
| NEAT + trọng số kiểu GA | 1 | 68 | 57 | 52 | 62 | 41 | 2 | 55,3 | 39,59 |
| NEAT + trọng số kiểu GA | 2 | 80 | 75 | 78 | 72 | 25 | 0 | 60,2 | 73,29 |
| NEAT + trọng số kiểu GA + xen kẽ pha | 0 | 80 | 72 | 74 | 70 | 28 | 0 | 61,4 | 45,02 |
| NEAT + trọng số kiểu GA + xen kẽ pha | 1 | 86 | 71 | 84 | 58 | 29 | 0 | 65,5 | 41,46 |
| NEAT + trọng số kiểu GA + xen kẽ pha | 2 | 80 | 75 | 78 | 72 | 25 | 0 | 60,0 | 52,86 |
| GA B1 σ 0,01 | 0 | 74 | 68 | 74 | 62 | 32 | 0 | 65,6 | 38,83 |
| GA B1 σ 0,01 | 1 | 90 | 80 | 80 | 80 | 20 | 0 | 75,2 | 41,42 |
| GA B1 σ 0,01 | 2 | 88 | 82 | 82 | 82 | 17 | 1 | 65,5 | 56,36 |

## Kết quả trên 10 seed mới (seed 10–19)

Theo luật chọn đặt trước (SR val cao nhất, ưu tiên cấu hình ít thay đổi hơn khi chênh không quá 3 điểm), chỉ
"NEAT + trọng số kiểu GA + xen kẽ pha" được chạy thêm 10 seed mới; bốn thuật toán còn lại chỉ có số của seed 0–2.

| Thuật toán | Số seed | SR t100 | Độ lệch chuẩn | min–max | test_barn | test_barn2 | CR | Hết giờ | SPL | MTT (s) | Lehman |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NEAT + trọng số kiểu GA + xen kẽ pha | 10 | **70,7** | 6,3 | 59–81 | 74,8 | 66,6 | 28,3 | 1,0 | 60,6 | 46,16 | 0/20 |

- So với GA B1 σ 0,02 chạy trên cùng seed 10–19 (SR t100 78,3): thấp hơn 7,6 điểm, kiểm định hoán vị
  chính xác theo seed, p = 0,0034, sau hiệu chỉnh Holm p = 0,0068. GA B1 σ 0,01 không chạy trên
  seed 10–19.
- Cấu trúc: 9/10 champion có nút hoặc kết nối mọc thêm; cắt phần đó đi thì SR t100 giảm trung bình 51,8 điểm.

## Lưu ý khi dùng số

- t100 đã được chấm nhiều lần ở các đợt trước, nên là tập phát triển, không phải tập test sạch.
- Số seed 0–2 chỉ để mô tả: 3 so với 3 seed thì kiểm định hoán vị không bao giờ cho p < 0,05. Không so số của seed 0–2 với số
  của seed 10–19 (khác bộ seed).
- Hai thuật toán "khởi đầu cỡ GA" bắt đầu từ chính mạng và cách đột biến trọng số của GA; A val của chúng nhỏ, nên phần lớn
  kết quả đến từ mạng ban đầu, phần cấu trúc NEAT mọc thêm góp ít. Hai thuật toán "trọng số kiểu GA" mượn cách đột biến trọng
  số của GA.
- Sáu cấu hình NEAT được thử trên val; GA được quét 3 mức σ (0,01, 0,02, 0,04) trên cùng val, σ 0,01 có SR val cao nhất.
- Hằng số của fitness B được đặt sau khi xem kết quả của một bản fitness khác.
- Số của Waffle bản 2 không so được với robot cũ hay Waffle bản 1.
- Số đầy đủ: `docs/benchmark/benchmark_waffle_v2_dot13.json`.

## Cách chạy

```
python scripts/bench_job_r10_dot13.py . data/maps_barn output/dot13/N5 N5 0 1 150 --robot waffle --sensor sector:12 --backend gpu --protocol P1 --levels 1 --maps-per-eval 16 --sets test_barn,test_barn2,test_lehman --v2 1 --env NEAT_V2_COLL=4 --env NEAT_V2_NEAR=2 --env NEAT_V2_OFFSET=10 --env NEAT_V2_TIMEOUT=4 --env NEAT_V2_IDLE=2
```

- Đổi `N5` (cả tên thư mục ra) thành `N6`, `N1`, `N3`; GA: thay `N5` bằng `ga_b1` và thêm `--ga-sigma 0.01`.
- `0 1 150`: seed, số tiến trình, số thế hệ. Kết quả ở `output/dot13/<tên>/seed_<seed>`: `summary.json`, `test_results.json`,
  `test_episodes.json`, champion (`champion_genome.pkl` với NEAT, `champion_params.npz` với GA).
- `--backend gpu` cần CuPy; `--backend batch` chạy trên CPU, cho cùng kết quả từng bit nhưng chậm hơn. Trên Windows, chạy GPU
  từ đường dẫn không có dấu tiếng Việt (trình biên dịch NVRTC lỗi với đường có dấu).
- Mỗi lượt khoảng 30–40 phút trên RTX 3060 khi chạy 4 lượt cùng lúc.
- Kiểm thử: `python tests/test_waffle_v2.py`.

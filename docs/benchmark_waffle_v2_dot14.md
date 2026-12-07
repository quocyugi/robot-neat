# Benchmark robot Waffle bản 2 trên bản đồ cấp 1–4 (đợt 14): 6 thuật toán

## Thiết lập chung

- **Robot:** Waffle bản 2, mô phỏng 2D rút gọn của TurtleBot3 Waffle Pi (thân chữ nhật 0,281 × 0,306 m; bật bằng `--robot waffle --v2 1 --sensor sector:12`).
- **Mạng điều khiển:**
  - 17 đầu vào: 12 cung cảm biến khoảng cách; khoảng cách, sin và cos của góc tới đích; vận tốc tiến và vận tốc quay của bước trước;
  - 2 đầu ra: vận tốc tiến và vận tốc quay.
- **Bản đồ cấp 1–4 (sinh tự động):**
  - cấp 1 chỉ có tường biên;
  - cấp 2 có 5–8 vật cản rải rác;
  - cấp 3 có tường zig-zag với khe hẹp;
  - cấp 4 có 1–2 bẫy chữ U chắn đường tới đích.
- **Học:** chỉ học trên cấp 1–4 (giao thức P2).
  - Có 1.000 bản đồ học và 100 bản đồ val (25 mỗi cấp).
  - Quần thể 150, 150 thế hệ. Mỗi thế hệ, cả quần thể dùng chung 16 bản đồ (4 mỗi cấp), tức 360.000 lượt thử tính fitness mỗi lượt chạy.
- **Tập test mới test_v14** (`data/maps/test_v14`): 300 bản đồ chưa từng dùng trước đợt này (50 / 50 / 100 / 100 ở cấp 1 / 2 / 3 / 4), chấm một lần.
- **Fitness B** (mỗi lượt thử): cộng 10 (hằng số để fitness luôn dương), rồi cộng thưởng và trừ phạt như sau.
  - Thưởng tiến độ: 10 × tiến độ tới đích, đo theo đường đi ngắn nhất vòng qua vật cản (0–1).
  - Thưởng tới đích: 10, cộng thêm tối đa 5 nếu tới sớm.
  - Phạt cố định: trừ 4 nếu va chạm, trừ 4 nếu hết giờ.
  - Phạt theo tỉ lệ số bước: tối đa 2 cho suýt chạm, 2 cho đứng yên, 1 cho quay tại chỗ.

  Fitness của cá thể là trung bình trên 16 bản đồ. Hằng số đặt bằng `NEAT_V2_COLL=4`, `NEAT_V2_NEAR=2`, `NEAT_V2_OFFSET=10`, `NEAT_V2_TIMEOUT=4`, `NEAT_V2_IDLE=2`.
- **Thước đo:**
  - SR: tỉ lệ lượt thử tới đích, tức tới vùng cách đích không quá 0,30 m trong 1.000 bước (100 giây). Lượt thử dừng ngay khi va chạm.
  - TB 4 cấp: trung bình SR của 4 cấp, mỗi cấp có trọng số như nhau.
- **Số lượt chạy:** mỗi thuật toán 10 lượt chạy độc lập (seed 0–9). Số báo cáo là trung bình 10 lượt.

## Sáu thuật toán

| Thuật toán | Tên trong lệnh | Mạng ban đầu | Điểm riêng |
|---|---|---|---|
| NEAT + trọng số kiểu GA + cờ lai theo cha mẹ tốt hơn | `N2` | tối giản: 36 kết nối, có 2 vòng tự nối ở nút ra (mạng hồi quy) | thêm, xóa nút và kết nối bằng toán tử cấu trúc có sẵn của neat-python |
| NEAT khởi đầu cỡ GA | `N5` | 17-8-2 truyền thẳng, cùng kiến trúc với GA B1 (152 kết nối + 10 bias = 162 tham số); trọng số đầu ngẫu nhiên σ 0,2 như GA | mọc thêm nút và kết nối mà gần như không đổi đầu ra lúc thêm |
| NEAT khởi đầu cỡ GA + xen kẽ pha | `N6` | như trên | cứ 5 thế hệ thì 4 thế hệ chỉ đột biến trọng số, 1 thế hệ có thêm đột biến cấu trúc |
| NEAT + novelty + khởi đầu cỡ GA | `NS5` | như trên | chọn lọc theo điểm trộn giữa fitness và độ mới của hành vi (vị trí cuối trên 4 bản đồ cố định, chỉ dùng để đo hành vi); novelty lai, không phải novelty search thuần; archive dùng bộ sinh số riêng (`novelty_rng="own"`) |
| NEAT + novelty + khởi đầu cỡ GA + xen kẽ pha | `NS6` | như trên | kết hợp hai dòng trên |
| GA B1 σ 0,01 | `ga_b1 --ga-sigma 0.01` | MLP 17-8-2 cố định (162 tham số) | chỉ tiến hóa trọng số: cha mẹ lấy trong 20 % cá thể tốt nhất, lai đều, đột biến Gauss σ 0,01, giữ 1 cá thể tốt nhất |

Cả năm thuật toán NEAT dùng chung ba điểm:
- trọng số kiểu GA: con được cộng nhiễu Gauss σ 0,02 vào mọi trọng số và bias, không gán lại ngẫu nhiên;
- cờ lai theo cha mẹ tốt hơn;
- giữ 2 cá thể tốt nhất mỗi thế hệ.

Bảng nhánh ở `src/neat_engine/dot14_branches.py`. Ba nhánh không có novelty lấy nguyên từ `dot13_branches.py`. Config: `configs/neat_dense_ff_v2.ini` (bốn thuật toán khởi đầu cỡ GA), `configs/neat_recurrent_gaw_v2.ini` (thuật toán đầu).

**Champion** (giống nhau cho cả 6 thuật toán, không dùng tập test):
1. Cứ 10 thế hệ, 5 cá thể có fitness cao nhất được chấm trên 100 bản đồ val.
2. Nhóm ứng viên giữ 10 cá thể tốt nhất theo SR val (hòa thì xét fitness val).
3. Học xong, 10 ứng viên được chấm lại trên 1.100 bản đồ (val + học). Ứng viên có SR cao nhất là champion.

## Kết quả trên test_v14 (10 seed mỗi thuật toán)

So sánh theo luật ghi trước khi chạy:
- kiểm định hoán vị chính xác, hai phía, trên TB 4 cấp của 10 + 10 lượt chạy;
- hiệu chỉnh Holm cho 5 phép so với GA; kết luận "hơn" hay "kém" khi p Holm dưới 0,05.

| Thuật toán | TB 4 cấp (%) | Cấp 1 | Cấp 2 | Cấp 3 | Cấp 4 | Va chạm cấp 4 | So với GA B1 σ 0,01 |
|---|---|---|---|---|---|---|---|
| NEAT + trọng số kiểu GA + cờ lai theo cha mẹ tốt hơn | 58,8 | 97,4 | 82,6 | 29,3 | 25,8 | 72,3 | kém (−9,4 điểm, p Holm 0,011) |
| NEAT khởi đầu cỡ GA | 75,6 | 99,8 | 89,2 | 45,9 | 67,3 | 19,3 | hơn (+7,4 điểm, p Holm 0,031) |
| NEAT khởi đầu cỡ GA + xen kẽ pha | 75,4 | 97,4 | 90,0 | 46,8 | 67,2 | 18,5 | hơn (+7,2 điểm, p Holm 0,031) |
| NEAT + novelty + khởi đầu cỡ GA | 76,0 | 99,4 | 89,0 | 48,1 | 67,3 | 20,7 | hơn (+7,8 điểm, p Holm 0,019) |
| NEAT + novelty + khởi đầu cỡ GA + xen kẽ pha | 75,7 | 99,2 | 90,0 | 45,1 | 68,4 | 20,8 | hơn (+7,5 điểm, p Holm 0,030) |
| GA B1 σ 0,01 | 68,2 | 99,2 | 83,6 | 41,3 | 48,5 | 37,7 | – |

Ghi chú bảng: cột cấp 1–4 là SR (%); "va chạm cấp 4" là tỉ lệ (%) lượt thử va chạm ở cấp 4. Số làm tròn 1 chữ số thập phân, từ 5 trở lên thì làm tròn lên, tính từ giá trị đúng.

- **"Ngang":** cả bốn thuật toán khởi đầu cỡ GA cũng được kết luận không kém GA quá 3 điểm.
- **Thứ hạng:** bốn thuật toán này chỉ cách nhau 0,6 điểm, nên không xếp hạng được giữa chúng.
- **Cấp 4:** phần hơn nằm chủ yếu ở cấp 4, nhờ va chạm ít hơn hẳn GA (số mô tả). Tỉ lệ hết giờ ở cấp 4 gần bằng nhau (10,8–14,3 % so với 13,8 %).
- **Novelty:** chưa phát hiện novelty làm SR cấp 4 khác đi. So với cùng thuật toán không có novelty, SR cấp 4 chênh 0,0 và +1,2 điểm; p Holm 1,0 (kiểm định đổi dấu, ghép cặp theo seed). Với 10 cặp lượt chạy, kiểm định chỉ đủ nhạy với chênh lệch từ khoảng 17 và 23 điểm trở lên, nên đây không phải bằng chứng là novelty không giúp.
- **Cấu trúc mọc thêm** (luật chốt trước):
  - Luật đòi ít nhất 80 % champion có ít nhất 1 nút ẩn mới hoặc 3 kết nối mới đang bật, và bỏ phần mọc thêm thì TB 4 cấp giảm trung bình ít nhất 2 điểm.
  - Đạt ở NEAT + trọng số kiểu GA + cờ lai theo cha mẹ tốt hơn, NEAT khởi đầu cỡ GA và NEAT + novelty + khởi đầu cỡ GA: mức giảm trung bình 8,1–14,4 điểm.
  - Không đạt ở hai thuật toán xen kẽ pha: chỉ 6/10 và 7/10 champion có phần mọc thêm như trên. Theo luật, ở hai thuật toán này "phần mọc cấu trúc chưa góp phần".
- **Thời gian thực:** NEAT chậm gấp 2,1–6,1 lần GA (15,2–43,4 phút so với 7,1 phút mỗi lượt chạy, tối đa 4 lượt chạy cùng lúc trên RTX 3060; bỏ 4 lượt bị kéo dài vì một lần tạm dừng có chủ ý, kết quả của chúng vẫn được tính). Trong file JSON, khóa `phut_moi_luot_bo_4_luot_tam_dung` là số này, còn `phut_moi_luot_ke_ca_lan_tam_dung` gồm cả lần tạm dừng.

## Lưu ý khi dùng số

- **Khác biệt cấu hình chưa kiểm soát.** Đây là lời giải thích thay thế lớn nhất cho phần hơn.
  - Bốn thuật toán khởi đầu cỡ GA dùng cùng kiến trúc và cách đột biến trọng số kiểu GA, nhưng với σ 0,02 và giữ 2 cá thể tốt nhất. GA B1 ở đợt này dùng σ 0,01 và giữ 1.
  - σ 0,02 là mặc định của GA B1. σ 0,01 được chọn trước khi chạy, theo sàng lọc GA trên BARN ở đợt 13.
  - Chưa thử GA với σ 0,02, nên chưa tách được phần hơn đến từ NEAT hay từ khác biệt này.
- **Chưa quy được phần hơn cho cơ chế riêng của NEAT.**
  - Ở cả 50 lượt NEAT, quần thể chỉ có 1 loài, tức phân loài không hoạt động.
  - 4 champion của hai thuật toán xen kẽ pha không mọc thêm nút hay kết nối nào, mà vẫn đạt TB 4 cấp trung bình 76,3 %.
  - Thuật toán NEAT duy nhất bắt đầu từ mạng tối giản thì kém GA.
- **Ba trong bốn kết luận "hơn GA" sát ngưỡng.** Bỏ một lượt chạy có thể đẩy p Holm lên 0,050–0,060. Riêng NEAT + novelty + khởi đầu cỡ GA giữ kết luận ở mọi lần bỏ.
- **Novelty tốn thêm lượt thử và chưa thử với GA.** Hai thuật toán novelty chạy thêm 90.000 lượt thử để đo hành vi (450.000 so với 360.000). GA chưa được thử với novelty.
- **Cấu hình chọn từ các đợt trước.**
  - Cấu hình NEAT và σ của GA lấy từ sàng lọc BARN ở đợt 13, không chỉnh riêng cho cấp 1–4.
  - Fitness B được chọn ở đợt 12 sau khi xem kết quả trên BARN.
- **Phạm vi.**
  - Kết quả chỉ cho bản đồ cấp 1–4 với Waffle bản 2, không suy ra cho BARN. Trên BARN (đợt 13, `docs/benchmark_waffle_v2_dot13.md`), cấu hình NEAT được chọn khi đó kém GA B1 σ 0,02.
  - Tới thế hệ 150, NEAT khởi đầu cỡ GA và GA vẫn còn tăng SR val.
- **Số đầy đủ:**
  - `docs/benchmark/benchmark_waffle_v2_dot14.json`: TB, từng cấp, kiểm định, cấu trúc, từng seed;
  - biểu đồ: `docs/benchmark/benchmark_waffle_v2_dot14_SR.png`.

## Cách chạy

```
python scripts/bench_job_r10_dot14.py . data/maps output/dot14/N5 N5 0 1 150 --robot waffle --sensor sector:12 --backend gpu --protocol P2 --maps-per-eval 16 --sets test/level_1,test/level_2,test/level_3,test/level_4,test_lehman,test_v14/level_1,test_v14/level_2,test_v14/level_3,test_v14/level_4 --v2 1 --env NEAT_V2_COLL=4 --env NEAT_V2_NEAR=2 --env NEAT_V2_OFFSET=10 --env NEAT_V2_TIMEOUT=4 --env NEAT_V2_IDLE=2
```

- **Đổi thuật toán:** đổi `N5` (cả tên thư mục ra) thành `N2`, `N6`, `NS5`, `NS6`. Với GA, thay `N5` bằng `ga_b1` và thêm `--ga-sigma 0.01`.
- **`0 1 150`:** seed, số tiến trình, số thế hệ.
- **Kết quả:** ở `output/dot14/<tên>/seed_<seed>`, gồm `summary.json`, `test_results.json`, `test_episodes.json`, `gen_stats.json` (chỉ NEAT), và champion (`champion_genome.pkl` với NEAT, `champion_params.npz` với GA).
- **Backend:** `--backend gpu` cần CuPy. `--backend batch` chạy trên CPU, cho cùng kết quả từng bit nhưng chậm hơn. Trên Windows, chạy GPU từ đường dẫn không có dấu tiếng Việt.

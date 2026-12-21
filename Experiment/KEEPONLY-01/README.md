# KEEPONLY-01: chỉ giữ riêng một tổ hợp nhóm luồng của H7s (ablation dạng "dùng riêng")

Ghi 02/12/2026, **trước khi chấm**. Người dùng 02/12: thầy hướng dẫn đề nghị bổ sung ablation không theo kiểu bỏ nhóm mà theo kiểu "nếu dùng riêng tổ hợp đó thì sao"; ablation study là trọng tâm của bài P2. Phân tích cho bài P2, không phải cổng chọn hệ.

## 1. Câu hỏi

Nếu hệ chỉ giữ một tổ hợp nhóm luồng S (bộ trộn học lại trên đúng các luồng của S, công thức như `system()`), nó cách H7s bao xa?

- Bảng bỏ nhóm (leave-one-out) của bài đo phần một nhóm thêm vào **khi mọi nhóm khác đã có mặt**.
- Ablation "dùng riêng" đo phần một tổ hợp **tự mang được**.
- Shapley lấy trung bình trên mọi tổ hợp.
- Ba cách nhìn này trả lời ba câu khác nhau. Bài đang có cách thứ nhất và thứ ba; thí nghiệm này bổ sung cách thứ hai và đặt cả ba cạnh nhau.

Đại lượng: Δ_keep(S) = M(s_S) − M(s), đơn vị điểm EER, dương nghĩa là tệ hơn H7s.

## 2. Đầu vào (không học lại gì)

- Điểm của cả 128 tập con lấy từ [SUBSET-01](../SUBSET-01/README.md): `out/subsets_{oof,dev}.parquet` (dựng 01/12; tập đủ và bảy phép bỏ một nhóm trùng `system()` tới 0.0). Bảy nhóm theo thứ tự bit của SUBSET-01: LPCA (`lpca`), ISPA (`ca`), độ dài LPCA (`rfx_nf`, `rfx_nv`), XALL (`xall_deep`), T3 (`t3_deep`), CCA (`xall_cca`, `t3_cca`), tuổi (`xall_age`, `rfx_age`).
- Hai logit: ℓ_P nhận `lpca`, `rfx_nf`, `rfx_nv`, `rfx_age`; ℓ_I nhận `xall_deep`, `xall_cca`, `xall_age`, `t3_deep`, `t3_cca`, `ca`. Nhóm tuổi nằm ở cả hai logit.
- **Khai báo những gì đã thấy trước khi ghi luật này:**
  - `report.json` của SUBSET-01 có EER của mọi tập con. Bài và README SUBSET-01 chỉ đọc J1, J2, bộ nhỏ nhất tương đương và Shapley. Từ kết quả bộ nhỏ nhất ta đã biết không tập con nào có 3 nhóm trở xuống tương đương H7s trên OOF4.
  - 02/12, khi xem định dạng file, đã thấy một hàng: chỉ giữ nhóm tuổi, OOF4 31.52 (Δ +10.37). Không hàng nào khác của phép "dùng riêng" được đọc trước khi ghi luật này.

## 3. Các tổ hợp ghi trước (khẳng định)

Mỗi tổ hợp so với H7s trên **M_OOF4** và **M_MAV**; VAL4 báo kèm, không vào luật.

| Mã | Tổ hợp giữ lại | Câu hỏi |
|---|---|---|
| K1 | từng nhóm một mình (7 tổ hợp) | có nhóm nào một mình đủ thay hệ không |
| K2-P | họ LPCA: {LPCA, độ dài LPCA} (chỉ ℓ_P, không tuổi) | một họ có đủ thay hệ không |
| K2-I | họ định danh: {ISPA, XALL, T3, CCA} (chỉ ℓ_I, không tuổi) | như trên |
| K3 | cặp cosine chính của hai họ: {LPCA, ISPA} | hai cosine chính có mang hết hệ không |
| K4 | {LPCA, ISPA} so với {LPCA} và so với {ISPA} | thêm cosine của họ kia vào một họ có lợi phát hiện được không |

Nhóm tuổi bị loại khỏi K2 vì nó nằm ở cả hai logit; bản "họ + tuổi" chỉ báo mô tả.

## 4. Luật đọc

Nhãn của bài (δ = 0.3): "tổn thất" khi Δ ≥ +0.3 và CI95 không chứa 0; "lợi" khi Δ ≤ −0.3 và CI95 không chứa 0; "tương đương" khi CI90 nằm trong ±0.3; còn lại "chưa kết luận".

- **K1:** nhóm g "đủ một mình" nếu tương đương H7s ở cả hai thước đo. Bài viết "no single group can replace the system" nếu cả bảy nhóm là tổn thất ở cả hai thước đo; nếu có nhóm chưa kết luận thì bài nêu đúng nhóm đó.
- **K2:** cả hai họ một mình đều tổn thất ở cả hai thước đo → "the two families are complementary". Một họ tương đương ở cả hai thước đo → "the other family is not needed given this one". Còn lại → chưa kết luận, nêu thước đo nào.
- **K3:** tương đương ở cả hai thước đo → "the two main cosines carry the system"; tổn thất ở ít nhất một thước đo → "the auxiliary groups are jointly needed"; còn lại → chưa kết luận.
- **K4:** {LPCA, ISPA} − {LPCA} và {LPCA, ISPA} − {ISPA}; "lợi" ở cả hai thước đo, cả hai chiều → "each family's cosine adds to the other's".

## 5. Dự đoán (ghi trước)

- K1: cả bảy nhóm tổn thất ở cả hai thước đo; nhóm một mình tốt nhất (LPCA hoặc ISPA) vẫn tệ hơn H7s ít nhất 1.5 điểm trên OOF4.
- K2: cả hai họ tổn thất ở cả hai thước đo; họ định danh một mình tệ hơn họ LPCA một mình trên OOF4.
- K3: chưa kết luận trên OOF4 (Δ khoảng +0.3 … +0.6), chưa kết luận trên M_MAV.
- K4: lợi ở cả hai chiều, cả hai thước đo.

## 6. Mô tả (không khẳng định; thiên lệch chọn)

- **Biên tốt nhất theo cỡ:** với mỗi k = 1…6, tập con có OOF4 thấp nhất trong C(7, k) tập; báo kèm Δ M_MAV và Δ VAL4 so với H7s (VAL4 không dùng để chọn).
- **Đường thêm dần tham lam:** bắt đầu từ nhóm một mình tốt nhất trên OOF4, mỗi bước thêm nhóm làm OOF4 giảm nhiều nhất; báo M_MAV và VAL4 dọc đường.
- **Ba cách nhìn mỗi nhóm trên OOF4:** giá trị một mình v({g}) = 50 − M(s_{g}), Shapley φ_g (SUBSET-01), giá trị bỏ nhóm M(s_{−g}) − M(s) (SUBSET-01). Hình cho bài.
- Lưới đủ 127 tập con không rỗng: OOF4 theo số nhóm giữ lại. Hình cho bài.

## 7. Thống kê

- Ước lượng EER chính thức (`estim.boot_eers`, `official`, như EERPIN-01 / SUBSET-01).
- 1 000 lần rút theo người mặt, bộ rút `boot_oof` / `boot_dev` của notebook 32 (seed 0), dùng chung cho mọi tổ hợp.
- Kiểm nối dây: Δ của K1 phải trùng hàng tương ứng trong `report.json` của SUBSET-01 (cùng bộ rút).
- Chạy ở máy, dự kiến dưới 10 phút: `python Experiment/KEEPONLY-01/run.py` → `out/report.json`.

## 8. Kết quả (02/12; 110 s ở máy; `out/report.json`, `report.txt`; kiểm với SUBSET-01: sai khác 0.0)

Ghi chú code: lần chạy đầu, phép đọc K4 so nhãn với chuỗi `gain` trong khi `estim` gọi nhãn lợi là `help`; đã sửa tên nhãn, luật không đổi, số không đổi.

| Tổ hợp giữ lại | Δ OOF4 [CI95] | Δ M_MAV [CI95] | Δ VAL4 [CI95] |
|---|---|---|---|
| LPCA | +1.20 [+0.56, +1.87] tổn thất | +1.85 [+1.05, +2.61] tổn thất | +2.00 [+0.24, +3.34] |
| ISPA | +2.05 [+0.98, +3.10] tổn thất | +0.99 [+0.11, +1.88] tổn thất | +2.81 [+0.38, +5.01] |
| T3 | +3.41 tổn thất | +2.69 tổn thất | +3.00 |
| CCA | +8.34 tổn thất | +7.64 tổn thất | +7.70 |
| XALL | +9.02 tổn thất | +8.19 tổn thất | +8.69 |
| tuổi | +10.37 tổn thất | +10.06 tổn thất | +8.69 |
| độ dài LPCA | +21.95 tổn thất | +19.19 tổn thất | +21.71 |
| K2-P {LPCA, độ dài} | +1.21 [+0.60, +1.83] tổn thất | +1.81 [+1.00, +2.57] tổn thất | +1.51 [−0.06, +2.59] |
| K2-I {ISPA, XALL, T3, CCA} | +0.95 [+0.41, +1.39] tổn thất | +0.31 [−0.39, +0.99] chưa kết luận | +2.14 [+0.17, +3.78] |
| K3 {LPCA, ISPA} | +0.12 [−0.27, +0.73] chưa kết luận | −0.10 [−0.49, +0.34] chưa kết luận | +0.60 [−0.51, +1.55] |

- K4: thêm ISPA vào LPCA −1.08 [−1.73, −0.36] (OOF4), −1.95 [−2.73, −1.13] (M_MAV); thêm LPCA vào ISPA −1.92 [−2.57, −1.04], −1.09 [−1.88, −0.36]: lợi ở cả bốn.
- **Đọc theo luật §4:** K1 "no single group can replace the system" (cả bảy tổn thất ở cả hai thước đo). K2 **chưa kết luận** (họ định danh một mình chưa kết luận trên M_MAV). K3 **chưa kết luận** ở cả hai. K4 "each family's cosine adds to the other's".
- **Dự đoán:** K1 đúng về nhãn, sai về cỡ (nhóm tốt nhất +1.20 < 1.5). K2 sai (I chưa kết luận trên M_MAV; I một mình tốt hơn P một mình trên OOF4: +0.95 so với +1.21). K3 đúng nhãn, sai cỡ (+0.12, không phải +0.3 … +0.6). K4 đúng.
- **Mô tả:** 31/32 tập con giữ cả hai cosine nằm trong 0.3 điểm của H7s (ước lượng điểm, OOF4); không tập con nào thiếu một trong hai cosine làm được vậy (tốt nhất thiếu LPCA +0.84, thiếu ISPA +0.60). Đường tham lam: LPCA 22.35 → +ISPA 21.28 → mọi bước sau đổi ≤ 0.13. Biên k = 4: {LPCA, ISPA, T3, CCA} +0.04 (VAL4 +0.02).
- **Ba cách nhìn (OOF4):** tổng giá trị một mình 145.60, tổng Shapley = giá trị hệ 28.85, tổng hiệu bỏ nhóm 2.17 → thông tin chồng lấn mạnh. Ví dụ XALL: một mình 19.82, Shapley 3.26, bỏ +0.01.
- Bài P2: mục "Keeping only a combination" + Bảng keep + Hình `fig_keep.pdf` (macro `kp*`, `kv*`, `kfr*` từ `compute.py`).

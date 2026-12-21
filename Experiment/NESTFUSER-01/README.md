# NESTFUSER-01: ablation bộ trộn F1–F7 dưới thủ tục lồng

Ghi trước khi chạy, 12/12/2026. Nguồn: `plan_for paper.md` (gốc repo) T07. Phân tích **sau phản biện, khám phá / độ
nhạy**; luật đọc dưới đây viết trước khi tính, không phải ghi trước thí nghiệm gốc.

## 1. Câu hỏi

Bài báo chấm ablation bộ trộn (FUSERABL-01, Bảng fuser) bằng thủ tục học chéo: bộ trộn của fold k học trên điểm OOF mà
mô hình nền đã học trên người fold k. Ablation thành phần đã lồng (NESTSTACK-01, NESTSUB-01). Câu hỏi: dưới thủ tục lồng
(bộ trộn của fold k học trên bảng OOF trong của NESTSTACK-01, mô hình nền không thấy fold k), nhãn của F1–F7 và các hàng
độ nhạy (w, C, giới thật) có đổi không?

## 2. Cách làm

- Bảng trong của fold k: `merged()` của notebook 32 trên ba lượt NL{k} / NI{k} / NX{k} (như NESTSUB-01), chỉ ô tiếng Anh.
- Mỗi biến thể: `f1_fit` và `rfx_fit` của notebook 32 với đúng tham số của FUSERABL-01 (`f1_mode`, `C`, `drop`,
  `products`, `pooled`, `oracle`), học trên bảng trong của fold k, chấm hàng fold k của bảng OOF gốc; ghép hai logit như
  `system()` (H7 = 2 (w_f ℓ_I + w_r ℓ_P)).
- Đối chứng: H7s lồng (biến thể không đổi gì). Kiểm nối dây: trùng cột `S1111111` của `NESTSTACK-01/out/nested_oof.parquet`
  tới 1e-9; dừng nếu trượt.
- Thống kê: ước lượng EER chính thức (`estim.py`), 1 000 lần rút theo người mặt (`boot_oof` của notebook 32, seed 0), như
  các kết quả lồng khác của bài; M_OOF4, M_MAV và hai nửa ng / g của M_OOF4. VAL4 không áp dụng (bộ trộn VAL4 học trên toàn
  bộ OOF, không có lồng).
- So với học chéo: Δ_lồng − Δ_học chéo (ghép cặp trên cùng lần rút) dùng điểm `FUSERABL-01/out/fuser_scores_oof.parquet`.

## 3. Luật đọc (viết trước khi tính)

- Nhãn như bài: tổn thất / lợi phát hiện được khi |Δ| ≥ 0.3 và CI95 không chứa 0 đúng chiều; tương đương khi CI90 ⊂ (−0.3,
  0.3); còn lại chưa kết luận.
- **L1.** Không nhãn F1–F7 nào đổi trên M_OOF4, M_MAV → bài (mục độ bền, thủ tục chấm) thêm: "nested fuser ablations change
  no label"; câu hạn chế "full nesting ... not the fuser ablations" thu hẹp.
- **L2.** Có nhãn đổi → bài nêu từng nhãn đổi với hai giá trị; câu ở mục fuser, thảo luận (3), kết luận dựa trên nhãn đó
  được viết lại để đúng dưới cả hai thủ tục (dùng nhãn yếu hơn).
- **L3.** Nếu F4 thành tổn thất phát hiện được dưới lồng → câu "condition-aware fusion is needed ... not established" đổi
  thành "established under the nested procedure only".
- Hàng độ nhạy (w, C, giới thật) báo kèm, không vào luật.

## 4. Dự đoán

NESTSUB-01: lồng đổi hệ −0.11 (M_OOF4), không đổi nhãn giữ riêng nào. Dự đoán: không nhãn F1–F7 nào đổi; |Δ_lồng −
Δ_học chéo| ≤ 0.2 cho mọi biến thể.

## 5. Chạy

`python Experiment/NESTFUSER-01/run.py` (máy, dự kiến dưới 10 phút; cần output NL/NI/NX 1–5 của NESTSTACK-01 như
NESTSUB-01) → `out/report.json`, `report.txt`.

## 6. Kết quả (12/12, `report.txt`, 322 s)

- Kiểm nối dây với `S1111111` của NESTSTACK-01: 0.0. Hệ lồng M_OOF4 21.04, M_MAV 24.72 (học chéo 21.15 / 24.79).
- Δ lồng (CI95; 1 000 lần rút, seed 0), M_OOF4 | M_MAV:

| Biến thể | M_OOF4 lồng | nhãn | M_MAV lồng | nhãn | học chéo M_OOF4 / M_MAV |
|---|---|---|---|---|---|
| F1 | +0.17 [−0.11, +0.47] | chưa kết luận | +0.06 | tương đương | +0.12 / +0.05 |
| F2 | +0.35 [−0.09, +0.85] | chưa kết luận | +0.13 | chưa kết luận | +0.36 / +0.00 |
| F3 | +0.17 [−0.08, +0.35] | **chưa kết luận** | +0.19 | chưa kết luận | +0.09 (**tương đương**) / +0.16 |
| F4 | +0.52 [−0.00, +1.08] | chưa kết luận | +0.29 | chưa kết luận | +0.38 / +0.21 |
| F5 | +0.15 | chưa kết luận | +0.26 | chưa kết luận | +0.06 / +0.21 |
| F6 | +0.09 | chưa kết luận | +0.05 | tương đương | +0.19 / +0.04 |
| F7 | +0.29 | chưa kết luận | −0.07 | chưa kết luận | +0.27 / −0.17 |

- Hàng độ nhạy (ngoài luật): w 0.7 trên M_MAV vẫn là tổn thất (+0.37, học chéo +0.46); C 0.1 / 10 tương đương; giới thật
  (oracle) từ lợi phát hiện được (học chéo −0.30 / −0.39) thành chưa kết luận (lồng −0.24 / −0.30, |Δ| < 0.3).
- |Δ lồng − Δ học chéo| lớn nhất 0.14 (F4, M_OOF4); dự đoán ≤ 0.2 đúng.
- **Đọc theo luật: L2**, đúng một nhãn F1–F7 đổi: F3 trên M_OOF4, tương đương (học chéo) → chưa kết luận (lồng). L3 không xảy
  ra (F4 không thành tổn thất). Bài: câu "F3 equivalent on M_OOF4" thêm "not with the nested procedure"; mục độ bền thêm
  một câu nêu nhãn đổi với hai giá trị; hạn chế thu hẹp ("full nesting covers ... the fuser ablations (as a sensitivity
  check)"). Ghi `paper/p2_analysis/revision/decision_log.md` D2.

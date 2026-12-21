# MULTI-01: đa so sánh và cận dưới cho 48 nhánh của bài P2

Ghi 01/12/2026, **trước khi chạy**. Nguồn: docs/PLAN_PHANBIEN_P2_2026-12-01.md §3 A3 (chép nguyên ở §1–§4). Phân tích độ nhạy (ý #5 và #8 của bản phản biện), không phải cổng chọn hệ.

## 1. Câu hỏi

Câu đếm "bao nhiêu nhánh mỗi nhóm làm hệ tệ hơn" còn đứng sau hiệu chỉnh đa so sánh không? Nhánh nào có hiệu chắc chắn lớn hơn biên 0.3?

## 2. Cách làm

- Với 48 nhánh: p hai phía từ bootstrap theo người mặt; BH-FDR ở q = 0.05; thêm max-|T| (thống kê chuẩn hoá bằng bootstrap) cho sai số toàn họ.
- Đếm theo nhóm (dữ liệu / mục tiêu / encoder / lô) theo ba cách: thô, BH, max-T.
- Đếm nhánh có cận dưới CI95 > 0.3.

## 3. Luật đọc

- Câu đếm trong bài giữ số thô, ghi "exploratory", và kèm số sau BH.
- Câu "dữ liệu có hiệu lớn nhất" chỉ giữ nếu sau BH nhóm dữ liệu vẫn có số nhánh tệ hơn nhiều nhất. Nếu không, hạ thành "largest point estimates".

## 4. Dự đoán

Sau BH, nhóm dữ liệu giữ ít nhất 3 nhánh tệ hơn; các nhóm khác không quá 1.

## 5. Ghi thêm, trước khi có kết quả

- 48 nhánh = danh sách `CATEGORY` của `paper/p2_analysis/compute.py` (dữ liệu 12, mục tiêu 13, encoder 19, lô 4). Thước đo chính OOF4 (thước đo của các câu đếm trong bài); M_MAV báo kèm.
- p hai phía: `p = min(1, 2·min((#{Δ*_b ≤ 0} + 1), (#{Δ*_b ≥ 0} + 1)) / (B + 1))` trên 1 000 lần rút theo người mặt (lớp `Boot`, seed 0), ước lượng EER chính do EERPIN-01 quyết định.
- max-|T|: `T_a = Δ_a / SD_b(Δ*_a)`; phân phối max lấy từ bootstrap đã định tâm `max_a |Δ*_{b,a} − Δ_a| / SD(Δ*_a)` trên cùng các lần rút; p hiệu chỉnh `(#{M_b ≥ |T_a|} + 1)/(B + 1)`.
- "Tệ hơn" theo ba cách, đều giữ điều kiện cỡ của bài: thô = nhãn hiện hành (Δ ≥ +0.3 và CI95 không chứa 0); BH = Δ ≥ +0.3 và p BH ≤ 0.05; max-T = Δ ≥ +0.3 và p max-T ≤ 0.05. "Tốt hơn" tính đối xứng (Δ ≤ −0.3).
- Cận dưới: nhánh tệ hơn có cận dưới CI95 > +0.3 (hoặc nhánh tốt hơn có cận trên < −0.3) được đánh dấu trong Hình 1 / Bảng 2.

## 6. Kết quả (01/12, `run.py` vài giây; `out/multi.json`)

| Nhóm (n) | OOF4 tệ hơn: thô / BH / max-T | M_MAV tệ hơn: thô / BH / max-T |
|---|---|---|
| dữ liệu (12) | 5 / 2 / 1 | 2 / 2 / 1 |
| mục tiêu (13) | 2 / 0 / 0 | 3 / 0 / 0 |
| encoder (19) | 1 / 0 / 0 | 2 / 1 / 1 |
| lô (4) | 0 / 0 / 0 | 0 / 0 / 0 |

- Không nhánh nào tốt hơn theo cả ba cách đếm.
- Cận dưới CI95 > 0.3: **L30** trên OOF4 (đánh dấu * trong Hình 1), **IF2** trên M_MAV.
- **Luật §3:** câu đếm trong bài giữ số thô, ghi "exploratory", kèm số sau BH (đã sửa §4.3 của bài). Sau BH nhóm dữ liệu vẫn nhiều nhánh tệ hơn nhất (2 so với 0) → **giữ** câu "dữ liệu có hiệu lớn nhất", viết dạng "among the tested changes".
- **Dự đoán:** "nhóm dữ liệu giữ ≥ 3 nhánh sau BH" **sai** (2); "các nhóm khác ≤ 1" đúng (0 trên OOF4; encoder 1 trên M_MAV).

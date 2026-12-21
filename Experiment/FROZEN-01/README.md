# FROZEN-01: bỏ nhóm giữ nguyên bộ trộn so với học lại bộ trộn

Ghi 01/12/2026, **trước khi chạy**. Nguồn: docs/PLAN_PHANBIEN_P2_2026-12-01.md §3 A5 (chép nguyên ở §1–§4). Phân tích cơ chế cho bài P2 (ý #10 của bản phản biện), không phải cổng chọn hệ.

## 1. Câu hỏi

Hiệu nhỏ ở mức hệ là do bộ trộn chuyển trọng số sang luồng khác, hay do nhóm đó vốn ít được dùng?

## 2. Cách làm

1. Với 7 phép bỏ nhóm, học bộ trộn trên đủ luồng ở mỗi fold như cũ.
2. Lúc chấm, đặt đầu vào đã chuẩn hoá của nhóm bị bỏ về 0 (bằng trung bình lúc học), kể cả các cột tích luồng × điều kiện.
3. Tính "khả năng bù" = Δ_giữ − Δ_học lại, kèm CI.

## 3. Luật đọc

- Khả năng bù ≥ 0.3 và CI95 không chứa 0 → bài viết "the refitted fuser recovers the group's information from other streams" cho nhóm đó.
- Δ_giữ cũng nhỏ (CI90 trong ±0.3) → "the system makes little use of the group".
- Còn lại → chưa kết luận.
- Đặt về trung bình chỉ là một cách che; bài ghi rõ giả định này.

## 4. Dự đoán

Khả năng bù lớn ở T3, XALL, CCA (Shapley của chúng lớn mà bỏ riêng gần 0); nhỏ ở LPCA.

## 5. Ghi thêm, trước khi có kết quả

- Bộ trộn học lại theo đúng công thức của `rfx_fit` / `f1_fit` (StandardScaler + LogisticRegression, C = 1, `max_iter` 5000; RFX tách theo protocol, phần g không có tích; F1 dạng `caif`). Kiểm: không che thì điểm OOF và dev trùng `system(oof, dev, H7s)` (sai khác ≤ 1e-9).
- Che: cột chuẩn hoá của luồng thuộc nhóm và mọi cột tích của luồng đó với điều kiện đặt về 0; cột điều kiện giữ nguyên. Nhóm tuổi che cả `xall_age` (phía ISPA) lẫn `rfx_age` (phía LPCA).
- Δ_học lại là phép bỏ nhóm hiện hành của bài (H7s bỏ nhóm, học lại bộ trộn). Khả năng bù và CI lấy từ cùng các lần rút theo người mặt (lớp `Boot`, 1 000 lần, seed 0), ước lượng EER chính do EERPIN-01 quyết định.
- Thước đo đọc luật: OOF4 và M_MAV, mỗi nhóm đọc trên cả hai; nhãn của nhóm là nhãn theo luật ở từng thước đo. VAL4 báo kèm.

## 6. Kết quả (01/12, `run.py` 89 s ở máy; `out/frozen.json`, `out/report.txt`)

Kiểm không che so với cột H7s của SUBSET-01 (= `system()`): sai khác 0.0. Bù = Δ_giữ − Δ_học lại.

| Nhóm | OOF4: giữ / học lại / bù [CI95] → đọc | M_MAV: giữ / học lại / bù [CI95] → đọc |
|---|---|---|
| LPCA | +1.23 / +1.15 / +0.08 [−0.33, +0.41] → chưa kết luận | +0.37 / +0.79 / −0.42 [−0.76, −0.11] → chưa kết luận |
| ISPA | +0.59 / +0.60 / −0.01 [−0.35, +0.41] → chưa kết luận | +1.41 / +0.97 / +0.43 [+0.003, +0.88] → **bộ trộn bù** |
| độ dài LPCA | +0.46 / +0.02 / +0.44 [+0.05, +0.89] → **bộ trộn bù** | +0.46 / +0.01 / +0.45 [+0.02, +0.88] → **bộ trộn bù** |
| XALL | −0.08 / +0.01 / −0.08 [−0.41, +0.17] → **ít được dùng** | +0.10 / −0.06 / +0.15 [−0.14, +0.34] → chưa kết luận |
| T3 | +0.52 / +0.21 / +0.32 [−0.05, +1.13] → chưa kết luận | +0.96 / +0.07 / +0.89 [+0.41, +1.26] → **bộ trộn bù** |
| CCA | +0.03 / +0.06 / −0.03 [−0.32, +0.29] → chưa kết luận | −0.17 / −0.04 / −0.13 [−0.39, +0.13] → chưa kết luận |
| tuổi | +0.57 / +0.13 / +0.44 [+0.12, +0.92] → **bộ trộn bù** | +0.27 / −0.04 / +0.31 [−0.06, +0.67] → chưa kết luận |

- **Bài viết** (§4.5): bộ trộn học lại lấy lại một phần thông tin của T3 và ISPA (M_MAV), độ dài LPCA và tuổi (OOF4) từ luồng khác; XALL ít được dùng; còn lại chưa kết luận. Ghi rõ che bằng trung bình lúc học chỉ là một cách che.
- **Dự đoán:** "bù lớn ở T3" đúng (M_MAV); "bù lớn ở XALL, CCA" **sai** (XALL ít được dùng, CCA chưa kết luận); "bù nhỏ ở LPCA" đúng (OOF4 +0.08). Không dự đoán: độ dài LPCA và tuổi có bù.
- **Lạ, ghi lại:** LPCA trên M_MAV có bù âm (−0.42, CI không chứa 0): học lại bộ trộn không có LPCA tệ hơn giữ nguyên bộ trộn và che LPCA. Bộ trộn LPCA chỉ học trên ô English, nên khi học lại không LPCA nó có thể chọn trọng số kém hơn cho ô Hindi; chưa kiểm.

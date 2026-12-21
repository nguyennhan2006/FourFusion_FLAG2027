# FUSERABL-01: ablation thiết kế bộ trộn của H7s

Ghi 02/12/2026, **trước khi chạy**. Người dùng 02/12: ablation study là trọng tâm bài P2, "bổ sung đầy đủ thí nghiệm". Bài đã có ablation thành phần (bỏ nhóm, chỉ giữ một tổ hợp: [KEEPONLY-01](../KEEPONLY-01/README.md), Shapley) và ablation công thức huấn luyện (48 nhánh). Còn thiếu ablation **bộ trộn**: các lựa chọn thiết kế của Eq. (2) trong bài. Phân tích cho bài, không phải cổng chọn hệ.

## 1. Câu hỏi

Mỗi lựa chọn thiết kế của bộ trộn hai logit có cần không: các biến điều kiện giới / tuổi, tích luồng × điều kiện, logit LPCA tách theo protocol, và tỉ trọng cố định 1 : 1 giữa hai logit?

## 2. Cách làm

- Mười luồng của H7s giữ nguyên (bảng đối chứng ABL-01, như SUBSET-01). Chỉ đổi bộ trộn, qua các tham số sẵn có của `system()` trong notebook 32 (`kaggle/clean_nb/src/32_aninfo.py`). Mỗi nhánh học lại cả hai logit theo đúng quy trình học chéo của H7s (fold k học trên ô tiếng Anh của bốn fold kia).
- Kiểm nối dây: nhánh gốc phải trùng cột `S1111111` của SUBSET-01 (sai khác ≤ 1e-9).

| Mã | Đổi gì | Tham số `system()` |
|---|---|---|
| F1 | ℓ_I bỏ tích luồng × điều kiện (giữ điều kiện làm cột riêng) | `f1_mode="main"` |
| F2 | ℓ_I bỏ mọi điều kiện | `f1_mode="none"` |
| F3 | ℓ_P (protocol NG) bỏ điều kiện giới và tích | `products=False` |
| F4 | cả hai logit không điều kiện | `f1_mode="none", products=False` |
| F5 | một logit LPCA chung cho hai protocol (thay vì tách NG / G) | `pooled=True` |
| F6 | ℓ_I bỏ ba điều kiện giới (pf, pv, \|pf − pv\|) | `drop=("pf","pv","\|pf-pv\|")` |
| F7 | ℓ_I bỏ ba điều kiện tuổi (agef, agev, \|agef − agev\|) | `drop=("agef","agev","\|agef-agev\|")` |

**Mô tả (độ nhạy, không vào luật):** tỉ trọng w của logit LPCA ∈ {0.3, 0.4, 0.6, 0.7} (gốc 0.5, tức tổng 1 : 1); hệ số điều chuẩn C ∈ {0.1, 10} (gốc 1); giới thật thay giới ước lượng (`oracle=True`), là trần chẩn đoán, không phải hệ dùng được.

## 3. Luật đọc

Mỗi nhánh so với H7s trên **M_OOF4** và **M_MAV**, nhãn của bài (δ = 0.3; tổn thất / lợi khi |Δ| ≥ 0.3 và CI95 không chứa 0; tương đương khi CI90 ⊂ ±0.3; còn lại chưa kết luận). VAL4 và hai nửa NG / G của OOF4 báo kèm, không vào luật.

- **Điều kiện cần:** F4 tổn thất ở ít nhất một thước đo, không lợi ở thước đo nào → bài viết "condition-aware fusion is needed".
- **Tích cần thêm ngoài điều kiện:** F1 tổn thất ở ít nhất một thước đo → "stream × condition products are needed"; F1 tương đương ở cả hai → "products are not needed given the conditions"; còn lại chưa kết luận.
- **Logit LPCA tách protocol:** F5 tổn thất ở ít nhất một thước đo → "the protocol-specific LPCA logit is needed"; tương đương ở cả hai → "not needed"; còn lại chưa kết luận.
- F2, F3, F6, F7: báo nhãn từng thước đo, không có câu tổng.

## 4. Dự đoán (ghi trước)

- F4 tổn thất ở cả hai thước đo, lớn hơn 1 điểm (điều kiện giới loại được cặp sai khác giới ở protocol NG).
- F3 tổn thất trên OOF4; F2 chưa kết luận (ℓ_P vẫn giữ điều kiện giới).
- F1 tương đương hoặc chưa kết luận.
- F5 chưa kết luận.
- F6 chưa kết luận; F7 tương đương hoặc chưa kết luận.
- Tỉ trọng w trong 0.4 … 0.6 đổi OOF4 dưới 0.3 điểm.

## 5. Thống kê

- Ước lượng EER chính thức (`estim.boot_eers`, `official`); 1 000 lần rút theo người mặt (`boot_oof` / `boot_dev` của notebook 32, seed 0), chung cho mọi nhánh.
- Chạy ở máy (khoảng 15 lần học bộ trộn × 6 lần mỗi lần; dự kiến dưới 10 phút): `python Experiment/FUSERABL-01/run.py` → `out/report.json`, `report.txt`.

## 6. Kết quả (02/12; 174 s ở máy; `out/report.json`, `report.txt`; gốc trùng SUBSET-01 tới 0.0)

| Mã | Đổi gì | Δ OOF4 [CI95] | Δ M_MAV [CI95] | Δ VAL4 | NG / G (OOF4) |
|---|---|---|---|---|---|
| F1 | ℓ_I không tích | +0.12 [−0.15, +0.49] chưa kết luận | +0.05 [−0.25, +0.32] tương đương | −0.03 | −0.05 / +0.29 |
| F2 | ℓ_I không điều kiện | +0.36 [−0.14, +0.84] chưa kết luận | +0.00 [−0.35, +0.39] chưa kết luận | +0.04 | +0.27 / +0.45 |
| F3 | ℓ_P (NG) không điều kiện / tích | +0.09 [−0.10, +0.35] tương đương | +0.16 [−0.02, +0.33] chưa kết luận | +0.18 | +0.18 / +0.00 |
| F4 | cả hai không điều kiện | +0.38 [−0.11, +1.02] chưa kết luận | +0.21 [−0.21, +0.63] chưa kết luận | +0.23 | +0.31 / +0.45 |
| F5 | một logit LPCA cho hai protocol | +0.06 [−0.16, +0.35] chưa kết luận | +0.21 [−0.01, +0.38] chưa kết luận | −0.26 | +0.13 / −0.01 |
| F6 | ℓ_I không điều kiện giới | +0.19 [−0.11, +0.47] chưa kết luận | +0.04 [−0.15, +0.27] tương đương | +0.01 | +0.17 / +0.21 |
| F7 | ℓ_I không điều kiện tuổi | +0.27 [−0.14, +0.53] chưa kết luận | −0.17 [−0.44, +0.11] chưa kết luận | −0.01 | +0.15 / +0.39 |

Mô tả: w = 0.3 / 0.4 / 0.6 / 0.7 → OOF4 +0.10 / +0.03 / +0.04 / +0.10, M_MAV −0.19 / −0.13 / +0.22 / **+0.46 (tổn thất)**; w = 0.4 tương đương ở cả hai. C = 0.1 và C = 10 tương đương ở cả ba thước đo (|Δ| ≤ 0.04). Giới thật thay giới ước lượng: OOF4 −0.30 [−0.50, −0.10], M_MAV −0.39 [−0.59, −0.19] (lợi; trần chẩn đoán), VAL4 +0.99 chưa kết luận.

- **Đọc theo luật §3:** "condition-aware fusion is needed" **không** xác lập (F4 chưa kết luận ở cả hai); tích: chưa kết luận (F1 chưa kết luận trên OOF4, tương đương trên M_MAV); logit LPCA tách protocol: chưa kết luận. Không lựa chọn thiết kế bộ trộn nào là tổn thất phát hiện được.
- **Dự đoán:** F4 tổn thất > 1 điểm **sai** (+0.38, chưa kết luận); F3 tổn thất trên OOF4 **sai** (tương đương); F2, F1, F5, F6, F7 và tỉ trọng 0.4 … 0.6 đúng.
- Cách hiểu (không kiểm): các đầu học đã mang thông tin giới (số hạng cùng giới của LPCA, số hạng tương phản trong giới và lô cân bằng giới của ISPA), nên điều kiện ở bộ trộn thêm ít; sai số ước lượng giới vẫn tốn khoảng 0.3–0.4 điểm (nhánh giới thật).
- Bài P2: mục "Fuser ablation", Bảng fuser (macro `fa*` từ `compute.py`).

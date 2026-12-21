# SUBSET-01: bỏ nhóm luồng đồng thời và bộ nhóm tối thiểu của H7s

Ghi 01/12/2026, **trước khi chạy**. Nguồn: docs/PLAN_PHANBIEN_P2_2026-12-01.md §3 A4 (chép nguyên ở §1–§5). Phân tích cho bài P2 (ý #9 của bản phản biện) và bài Q1 (Shapley trên H7s), không phải cổng chọn hệ.

## 1. Câu hỏi

Bốn nhóm "bỏ riêng được" có bỏ cùng lúc được không? Bộ nhóm nhỏ nhất nào tương đương hệ đầy đủ?

## 2. Cách làm

Dựng lại H7s cho cả 2⁷ = 128 tập con của bảy nhóm (LPCA, ISPA, độ dài LPCA, XALL, T3, CCA, tuổi), mỗi tập con học lại bộ trộn đúng như `system()`.

**Hai phép so sánh chính, ghi trước, mỗi phép đọc một lần:**
- **J1:** H7s bỏ cùng lúc {XALL, CCA, tuổi, độ dài LPCA} so với H7s, trên OOF4 và M_MAV.
- **J2:** bộ lõi {LPCA, ISPA, độ dài LPCA} so với H7s.

## 3. Luật đọc

- J1 tương đương (CI90 trong ±0.3) ở cả hai thước đo → bài viết "jointly removable".
- J1 tệ hơn ở một thước đo → "individually but not jointly removable", tức các nhóm phụ bổ trợ nhau khi đi cùng.
- Còn lại → chưa kết luận.
- J2 đọc theo cùng luật.
- Phép tìm trên 128 tập con chỉ là **mô tả**: báo bộ nhỏ nhất tương đương trên OOF4, rồi xem lại trên VAL4. Không dùng làm khẳng định, vì chọn trong 128 tập con gây thiên lệch chọn.

## 4. Dự đoán

- J1 tệ hơn trên M_MAV: các luồng độ dài mang phần lợi ở Hindi / Urdu (CAIFABL-01, CONDGATE-01: +1.10).
- J2 tương đương trên OOF4, chưa kết luận trên M_MAV.

## 5. Sản phẩm phụ

Giá trị Shapley của bảy nhóm trên H7s (đóng việc còn mở của bài Q1).

## 6. Ghi thêm, trước khi có kết quả

- **Chạy ở máy, không cần Kaggle** (kế hoạch ghi 128 tập con trên Kaggle CPU vì ước lượng 17 phút). Bộ trộn ISPA chỉ phụ thuộc các luồng F1 có mặt (xall_deep, xall_cca, xall_age, t3_deep, t3_cca, ca: 2⁵ = 32 tập), bộ trộn LPCA chỉ phụ thuộc các luồng RFX có mặt (lpca, rfx_nf, rfx_nv, rfx_age: 2³ = 8 tập). Học mỗi bộ trộn một lần rồi ghép đúng công thức trọng số của `system()` cho từng tập con: 40 lần học thay 256. Kiểm: tập đủ bảy nhóm và bảy phép bỏ một nhóm phải trùng từng số với `system()` (sai khác ≤ 1e-9).
- Tập rỗng cho điểm hằng, EER 50.
- "Tệ hơn" = nhãn "detectable loss" của bài (Δ ≥ +0.3 và CI95 không chứa 0); "tương đương" = CI90 trong ±0.3. Bootstrap theo người mặt (lớp `Boot`, 1 000 lần, seed 0); ước lượng EER chính do EERPIN-01 quyết định. VAL4 của J1 / J2 báo kèm, không vào luật.
- Shapley: giá trị một tập = 50 − EER (tập rỗng 0), tính trên OOF4 và M_MAV, CI95 từ 200 lần rút đầu của cùng bộ rút (như `N_BOOT_SHAPLEY` của notebook 32).
- Bộ nhỏ nhất tương đương: mọi tập con có số nhóm nhỏ nhất mà hiệu OOF4 so với H7s có CI90 trong ±0.3; báo kèm hiệu VAL4 và CI90 của chúng.

## 7. Kết quả (01/12; `build` khoảng 7 phút, kiểm trùng `system()` 0.0; `report` 822 s; `out/report.json`)

| Phép so | OOF4 Δ [CI95] (CI90) | M_MAV Δ [CI95] (CI90) | VAL4 Δ [CI95] | Đọc |
|---|---|---|---|---|
| J1: bỏ {XALL, CCA, tuổi, độ dài LPCA} | +0.21 [−0.14, +0.59] (−0.08, +0.54) | −0.08 [−0.38, +0.27] (−0.32, +0.22) | +0.40 [−0.61, +0.87] | **chưa kết luận** |
| J2: chỉ giữ {LPCA, ISPA, độ dài LPCA} | +0.22 [−0.26, +0.69] (−0.16, +0.63) | −0.10 [−0.48, +0.29] (−0.41, +0.23) | +0.44 [−0.76, +1.24] | **chưa kết luận** |

- **Luật §3:** cả J1 và J2 chưa kết luận → bài **không** viết "jointly removable" cũng không viết "not jointly removable"; viết "individually removable groups are not shown to be jointly removable". Câu cũ "could lose four of its five auxiliary groups without a measurable change" đã bỏ.
- **Dự đoán:** "J1 tệ hơn trên M_MAV" **sai** (−0.08, chưa kết luận; CI90 chạm −0.32); "J2 tương đương trên OOF4" **sai** (chưa kết luận); "J2 chưa kết luận trên M_MAV" đúng.
- **Bộ nhỏ nhất tương đương trên OOF4 (mô tả, thiên lệch chọn):** k = 4, hai bộ: {LPCA, ISPA, T3, tuổi} (VAL4 +0.65 [−0.43, +0.90]) và {LPCA, ISPA, T3, CCA} (VAL4 +0.02 [−0.65, +0.68]). Không vào khẳng định của bài.
- **Shapley (v = 50 − EER; CI95 từ 200 lần rút):**

| Nhóm | OOF4 | M_MAV |
|---|---|---|
| LPCA | 6.85 [6.30, 7.48] | 5.62 [4.83, 6.44] |
| ISPA | 6.26 [5.16, 7.07] | 6.18 [5.47, 6.97] |
| T3 | 5.21 [4.30, 5.85] | 4.68 [4.16, 5.17] |
| CCA | 3.49 [3.18, 3.85] | 2.91 [2.52, 3.32] |
| XALL | 3.26 [2.95, 3.56] | 2.86 [2.50, 3.19] |
| tuổi | 2.91 [2.51, 3.27] | 2.17 [1.78, 2.62] |
| độ dài LPCA | 0.88 [0.70, 1.08] | 0.79 [0.52, 1.01] |

  Tổng = giá trị hệ đầy đủ (OOF4 28.85, M_MAV 25.21). Nhóm phụ có Shapley 0.9–5.2 dù bỏ riêng gần 0: chúng mang thông tin nhưng thay thế nhau. Đóng việc "Shapley trên H7s" còn mở của bài Q1.

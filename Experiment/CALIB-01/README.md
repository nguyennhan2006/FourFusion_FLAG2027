# CALIB-01: calibration của H7s và các biến thể (Cllr)

Ghi trước khi tính, 12/12/2026 tối. Người dùng: "làm hết những gì có thể giúp bài paper có uy tín tốt hơn". Nhận xét
Nhận xét phản biện: chưa có thước đo calibration. Bài P2 đo mọi hiệu ứng bằng EER, nên không
thấy calibration (Limitations "Validity"). Không học lại gì: chỉ tính trên các cột điểm đã lưu.

## 1. Câu hỏi

- **Q1.** Điểm H7s (tổng hai logit học riêng) có calibration tốt không?
- **Q2.** Các thay đổi bộ trộn F1–F7, vốn không làm EER đổi phát hiện được, có làm đổi calibration không? Đây là chỗ các
  điều kiện giới / tuổi dễ có tác dụng nhất mà EER không thấy.
- **Q3.** Các biến thể thành phần (bỏ từng nhóm, chỉ giữ cặp cosine, chỉ điều kiện) có thứ tự theo Cllr giống theo EER
  không?

## 2. Dữ liệu

- Gói `D:/FLAG2027_p2review_pack` (BOOT10K-01) và `D:/FLAG2027_revstat_pack` (REVSTAT-01).
- Cột ngoài fold:
  - học chéo: `base`, `fuser:F1`…`F7`, `fuser:w*`, `fuser:C*`, `fuser:oracle`;
  - lồng: `nest:1111111` (H7s), bảy cột `nest:*` bỏ một nhóm, `S1100000` (chỉ hai cosine), `S0000000` (chỉ điều kiện).
- Cột held-out (`scores_dev`, `fuser_scores_dev`): cùng các biến thể, chấm bằng mô hình học trên mọi fold.
- Điểm là log-odds tự nhiên (tổng hai `decision_function` logistic), cao = cùng người.

## 3. Thước đo

Theo từng ô, rồi lấy trung bình theo ô như M_OOF4, M_MAV, VAL4 (cùng ô của bài):
- **Cllr** (bit) của điểm thô, coi điểm là LLR tự nhiên: Cllr = ½ [mean_tar log₂(1 + e^{−s}) + mean_non log₂(1 + e^{s})].
  Mỗi ô có một nửa cặp dương nên không cần đổi prior.
- **Cllr_cal**: Cllr sau một phép calibration affine a·s + b (hồi quy logistic một biến, không phạt).
  - Ngoài fold: học chéo, hệ số của fold k học trên ô tiếng Anh của bốn fold kia, như bộ trộn.
  - Held-out: học trên mọi ô tiếng Anh ngoài fold.
- **minCllr**: Cllr sau calibration đơn điệu tối ưu (PAV) trong từng ô, tức phần phân biệt. Chỉ ước lượng điểm.
- **Mất do calibration** = Cllr − minCllr.

Khoảng: Cllr và Cllr_cal cộng được theo cặp, nên mỗi lần rút tính bằng tổng theo người mặt. Dùng đúng bộ rút chính của bài:
10 000 lần rút người mặt, seed 1 (`FC.Boot`), dùng chung cho mọi cột; hiệu so với H7s cùng thủ tục và cùng lần rút.

## 4. Biên và luật đọc (ghi trước)

- **Biên δ_C = 0.01 bit.** Lý do: với LLR Gauss cân bằng ở EER 20 %, 0.3 điểm EER ứng với khoảng 0.007 bit minCllr
  (0.0082 ở EER 15 %, 0.0062 ở EER 25 %); làm tròn lên 0.01 để biên Cllr ngang biên EER của bài. Độ nhạy: 0.02 bit.
- Nhãn như bài: tổn thất phát hiện được nếu Δ ≥ δ_C và CI95 không chứa 0; lợi nếu Δ ≤ −δ_C và CI95 không chứa 0; tương
  đương nếu CI90 ⊂ (−δ_C, δ_C); còn lại chưa kết luận.
- **R1 (Q1).** Nếu Cllr − Cllr_cal của H7s ≥ 0.05 bit trên M_OOF4 → bài nêu điểm H7s chưa calibration (tổng hai logit
  học riêng) và cần một tầng calibration khi dùng thật.
- **R2 (Q2).** Nếu một trong F1–F7 có nhãn tổn thất hoặc lợi theo Cllr thô trên M_OOF4 hoặc M_MAV → §6.4 và thảo luận
  (3) nói thiết kế bộ trộn có ảnh hưởng tới calibration dù EER không thấy, nêu biến thể nào. Nếu mọi F1–F7 tương đương
  hoặc chưa kết luận theo Cllr_cal → câu "within the seven changes tested, no fuser design choice is shown to matter"
  được nêu cả cho calibration sau affine.
- **R3 (Q3).** Báo Spearman giữa thứ tự biến thể thành phần theo ΔEER và theo ΔminCllr; chỉ mô tả.
- Kết quả là phân tích thêm sau phản biện, luật viết trước khi tính: lớp "specified later, before computation" (§4.7).

## 5. Kiểm trước khi đọc

- K1: EER tính lại của `base`, `nest:1111111` và F1–F7 trùng macro của bài (sai ≤ 0.005 điểm).
- K2: Cllr của mọi cột hữu hạn; minCllr ≤ Cllr_cal + 1e-6 và minCllr ≤ Cllr trong từng ô (PAV là cận dưới).

## 6. Dự đoán

- H7s thô quá tự tin, vì mỗi logit học như một bộ phân loại đầy đủ rồi cộng lại: Cllr − Cllr_cal khoảng 0.05–0.2 bit.
- F4 (bỏ mọi điều kiện) làm Cllr thô tệ hơn rõ hơn EER; sau affine, phần lớn F1–F7 tương đương.
- Thứ tự biến thể thành phần theo minCllr gần như theo EER (Spearman ≥ 0.9).

## 7. Kết quả (12/12 tối; 10 000 lần rút, seed 1; `out/report.txt`, `out/calib.csv`)

K1 đạt (EER tính lại trùng macro: H7s 21.15 / 24.79 / 20.08; lồng 21.04 / 24.72; bỏ LPCA +1.20; F1 +0.12; F4 +0.38).
K2 đạt.

**Q1 / R1: R1 kích hoạt.** H7s (học chéo), bit:

| Thước đo | Cllr | Cllr_cal | minCllr | Cllr − Cllr_cal | Cllr − minCllr |
|---|---|---|---|---|---|
| M_OOF4 | 0.709 | 0.626 | 0.608 | +0.083 | 0.102 |
| M_MAV | 0.854 | 0.713 | 0.695 | +0.141 | 0.159 |
| VAL4 | 0.721 | 0.623 | 0.582 | +0.098 | 0.140 |

H7s lồng gần như trùng (0.705 / 0.624 / 0.607 trên M_OOF4). Điểm H7s quá tự tin; một phép affine học trên ô tiếng
Anh ngoài fold lấy lại 0.08–0.14 bit, phần còn lại tới minCllr là 0.02–0.04 bit.

**Q2 / R2: R2 kích hoạt (cả hai vế).**
- Cllr thô: F1 tổn thất trên M_OOF4 (+0.0118 [+0.0008, +0.0240]); F5 tổn thất trên M_MAV (+0.0118 [+0.0045,
  +0.0189]). Các nhánh còn lại chưa kết luận hoặc tương đương.
- Cllr_cal (sau affine), biên 0.01: F1 (+0.0106 [+0.0046, +0.0171]), F2 (+0.0111 [+0.0024, +0.0207]) và F4 (+0.0155
  [+0.0054, +0.0261]) tổn thất trên M_OOF4; không nhánh nào tổn thất trên M_MAV hay VAL4 (F1 M_MAV +0.0063 chưa kết
  luận). F3, F5, F6 tương đương trên M_OOF4; F7 chưa kết luận (+0.0084).
- Độ nhạy biên 0.02: mọi F1–F7 tương đương theo Cllr_cal trừ F4 trên M_OOF4 (chưa kết luận).
- Δ minCllr gần bằng Δ Cllr_cal (F1 0.0097, F2 0.0118, F4 0.0155) → phần tổn thất nằm ở khả năng phân biệt trên cả
  đường DET, không ở lệch affine. EER (một điểm trên đường) không thấy: Δ EER F1 +0.12, F2 +0.36, F4 +0.38 đều chưa kết
  luận.
- Hệ quả cho bài: không được mở rộng câu "no fuser design choice is shown to matter" sang Cllr. Ba biến thể bỏ điều kiện
  hoặc tích ở ℓ_I (F1, F2, F4) có tổn thất phát hiện được nhưng nhỏ (≈ 0.01–0.016 bit, sát biên) trên M_OOF4 sau
  calibration, không lặp lại trên M_MAV và VAL4.
- Kiểm độ nhạy (không vào luật): w 0.7 tổn thất Cllr_cal trên M_MAV (+0.0158), w 0.3 trên VAL4 (+0.0131); C 0.1 / 10
  tương đương mọi nơi; giới thật lợi trên M_OOF4 / M_MAV (−0.020 / −0.026) nhưng tổn thất trên VAL4 (+0.046).

**Q3 / R3:** Spearman(Δ EER, Δ minCllr) giữa 9 biến thể thành phần trên M_OOF4 = 0.883 (dự đoán ≥ 0.9, trượt nhẹ).
Ghi nhận thêm:
- Bỏ LPCA làm Cllr **thô** tốt hơn (−0.036 OOF4, −0.086 MAV; nhãn lợi) nhưng Cllr_cal tệ hơn (+0.027, +0.014; tổn thất)
  và minCllr tệ hơn (+0.029). Mất do calibration của H7s là 0.102 bit, không LPCA còn 0.034: logit LPCA gây phần lớn
  sự quá tự tin. So Cllr thô giữa các biến thể vì vậy gây hiểu sai; chỉ Cllr_cal / minCllr so được.
- Bỏ ISPA: Cllr_cal tổn thất trên M_OOF4 và M_MAV (+0.019, +0.024), cùng chiều EER.
- Chỉ giữ hai cosine: Cllr_cal tổn thất trên M_OOF4 (+0.0103, sát biên), tương đương trên M_MAV.
- Bỏ LPCA norms / XALL / T3 / CCA / tuổi: tương đương hoặc chưa kết luận, như EER.

**So với dự đoán:** quá tự tin đúng (0.08–0.14 bit trong khoảng dự đoán 0.05–0.2). F4 không làm Cllr thô tệ rõ hơn EER
(chưa kết luận); sau affine F4 lại tổn thất. "Phần lớn F1–F7 tương đương sau affine": 3 / 7 trên M_OOF4, 6–7 / 7 trên
M_MAV / VAL4. Spearman 0.883 < 0.9.

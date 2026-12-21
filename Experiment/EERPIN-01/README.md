# EERPIN-01: một ước lượng EER duy nhất cho bài P2

Ghi 01/12/2026, **trước khi chạy**. Nguồn: docs/PLAN_PHANBIEN_P2_2026-12-01.md §3 A1 (chép nguyên ở §1–§4). Phân tích mô tả cho bài, không phải cổng chọn hệ. Không dùng điểm Evaluation hay leaderboard.

## 1. Câu hỏi

Đổi giữa ước lượng bước và ước lượng nội suy có làm đổi nhãn kết luận của nhánh nào không?

## 2. Cách làm

1. Tải `computeScore.py` từ repo công khai của Ban tổ chức, ghi commit, đọc hàm EER.
2. Viết bản có trọng số của ước lượng đó cho bootstrap.
3. Tính lại 59 nhánh và 7 phép bỏ nhóm bằng cả hai ước lượng.

## 3. Luật đọc

- Ước lượng chính của bài là ước lượng của script chính thức, dùng cho **mọi** bảng.
- Nếu không viết được bản có trọng số thì ước lượng bước là chính cho mọi bảng, kể cả Bảng 1; ước lượng chính thức chỉ ghi ở chú thích cho H7s.
- Báo số nhánh đổi nhãn giữa hai ước lượng. Nhánh nào đổi nhãn thì đánh dấu trong Hình 1.

## 4. Dự đoán

Không quá 2 trên 66 phép so sánh đổi nhãn.

## 5. Ghi thêm, trước khi có kết quả

- **Script chính thức tìm được:** không có file tên `computeScore.py`; script chấm của kit là `challenge/eval_submission.py` trong repo công khai `SwapnilKhandoker101/FLAG_2027`, commit `4871141c383ad8d3709493c1df134cb4793fa584` (18/09/2026, HEAD lúc tải 01/12). Hàm EER: `fpr, tpr, _ = metrics.roc_curve(gt, -score)` rồi `brentq(lambda x: 1 - x - interp1d(fpr, tpr)(x), 0, 1)`. Nghĩa là ROC lấy ở các ngưỡng phân biệt (điểm trùng gom một bước) và điểm FNR = FPR nội suy tuyến tính trên đường ROC. Dấu trừ chỉ vì file nộp lưu −score; điểm nội bộ của ta cao = cùng người.
- **Bản có trọng số** (`paper/p2_analysis/estim.py`, `method="official"`): tích luỹ trọng số dương / âm theo điểm giảm dần, lấy giá trị ở cuối mỗi nhóm điểm trùng, thêm điểm (0, 0), tìm đoạn đầu tiên có 1 − FPR − TPR ≤ 0 và nội suy tuyến tính trên đoạn đó. Kiểm trước khi dùng: với trọng số 1, khớp script chính thức (gọi đúng `roc_curve` + `interp1d` + `brentq`) tới 1e-6 điểm EER trên mọi cột hệ và mọi ô. Không khớp thì áp nhánh dự phòng của §3.
- **"Ước lượng bước"** là EER kiểu cumsum của lớp `Boot` trong notebook 32 (từng cặp một, `argmin |FNR − FPR|`, trung bình hai tỉ lệ), đang dùng cho mọi phép so của bài trước 01/12.
- **Đếm nhãn đổi:** 66 phép so (59 nhánh của `results.json` + 7 phép bỏ nhóm), mỗi phép ba thước đo OOF4, M_MAV, VAL4. Nhãn theo luật hiện hành của bài (hại / giúp: |Δ| ≥ 0.3 và CI95 không chứa 0; tương đương: CI90 trong ±0.3; còn lại chưa kết luận), cùng bộ rút theo người mặt (lớp `Boot`, 1 000 lần, seed 0). Dự đoán "≤ 2/66" đọc trên OOF4 (thước đo của Hình 1); M_MAV và VAL4 báo kèm.
- **Phép so ghi trước của ISPA-FACTOR-01** (Q1–Q4′ dùng trong bài): tính lại bằng ước lượng chính thức với đúng bộ rút của `Experiment/ISPA-FACTOR-01/score.py` (dựng lại chuỗi rng theo ô). Kiểm: bản bước phải tái tạo đúng `score.json` (sai khác ≤ 1e-6). Báo nhãn của luật ISPA-FACTOR-01 theo cả hai ước lượng.
- Hệ quả nếu ước lượng chính thức là chính: `compute.py` và `dyad.py` chuyển sang ước lượng này; mốc 20.08 / 20.26 của Bảng 1 thành một số.

## 6. Kết quả (01/12, `run.py` 1 547 s ở máy; `out/eerpin.json`, `out/boot_diffs_official.npz`)

- **Bản có trọng số viết được:** với trọng số 1, `estim.eer_w(method="official")` khớp `roc_curve` + `interp1d` + `brentq` tới 2e-10 điểm EER (kiểm trong `estim.py`; trên H7s dev: 13.129 / 25.403 / 15.714 / 26.071 cả hai cách). → **Ước lượng chính thức là ước lượng của mọi bảng** (luật §3, nhánh chính).
- **Điểm mốc H7s:** OOF4 21.153 (bước 21.153), M_MAV 24.790 (24.790), VAL4 20.079 (bước 20.085). Trên OOF (15 000 cặp mỗi ô) hai ước lượng trùng tới 1e-15 ở ước lượng điểm; chỉ khác dưới trọng số bootstrap (điểm trùng do đếm lặp). Trung bình |Δ_chính thức − Δ_bước| trên VAL4: 0.013.
- **Đổi nhãn (66 phép so):** OOF4 **1/66** (bỏ ISPA: chưa kết luận → tệ hơn, Δ +0.60, CI95 [+0.001, +1.202]); M_MAV 0/66; VAL4 1/66 (I40: chưa kết luận → tương đương, Δ −0.12). ISPA-FACTOR-01: 0/12 phép so đổi nhãn ở thước đo chính; R_M_MAV 1.21 (tử +1.39 [0.73, 1.80]), R_OOF4 0.74 (tử +0.54 [−0.06, 1.19]), như bản bước.
- **Dự đoán "≤ 2/66 trên OOF4": đúng** (1/66).
- **Đánh dấu:** phép so đổi nhãn (bỏ ISPA) không nằm trong Hình 1 (Hình 1 chỉ có 48 nhánh) nên đánh dấu ‡ ở Bảng 2 kèm cận dưới ba chữ số (`\dropISPAOOFlo`); I40 chỉ đổi trên VAL4, không vẽ trong Hình 1.
- **Kiểm phụ:** bản bước tái tạo `results.json` cũ với Δ trùng hết (0/198 khác); CI95 OOF trùng; CI95 VAL4 lệch tới 0.053 vì bộ rút dev của `results.json` cũ khác (sai khác do lần rút, không do ước lượng). Bản bước tái tạo đúng `ISPA-FACTOR-01/out/score.json` (0.0).
- **Phát hiện phụ (sửa Bảng 1):** mốc cũ `dev_all.json["anchor_I00_H7s_roc"]` (VAL4 20.26) **không** phải H7s chấm bằng ước lượng nội suy: hai cột English của nó trùng ước lượng bước (13.172 / 25.381), hai cột Urdu lệch một bậc 1/560 (15.893 / 26.607 so với 15.714 / 26.071 của vectơ điểm dùng cho mọi phép so). Chú thích cũ của Bảng 1 ("ROC-interpolated … step estimate … 20.08") vì vậy giải thích sai nguyên nhân. Từ 01/12 dòng H7s của Bảng 1 lấy từ chính vectơ điểm của mọi phép so (`compute.py`, `base_cells`).
- **EXTSF-01 chấm lại** (`extsf_official.py`, 505 s): mọi số của đoạn SpeakingFaces giữ nguyên tới hai chữ số (M_SF 28.46; E1a +2.81, E2 +3.88, E3 +1.37, E7 +0.87 tái lập; E1b −0.51, E4 +0.70 chưa kết luận; H_src +2.17 [1.25, 3.26]); K1–K3 đạt.

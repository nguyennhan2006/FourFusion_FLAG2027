# SFSUB-01: trò chơi 128 tập con trên SpeakingFaces

Ghi trước khi tính, 12/12/2026. Nguồn: `plan_for paper.md` (gốc repo) T06. Phân tích **khám phá sau phản biện**; luật đọc
dưới đây viết trước khi tính.

## 1. Câu hỏi

Trên kho ngoài SpeakingFaces (140 người, tiếng Anh, không đầu học / adapter / bộ trộn nào học trên nó), ba cách nhìn thành
phần (giữ riêng, Shapley, bỏ một nhóm), tương tác LPCA–ISPA và các phép giữ riêng K1–K4 có cùng mẫu như trên ô OOF không?

## 2. Cách làm

- Bảng: như EXTSF-01 (`Experiment/EXTSF-01/score.py`): cặp SF (`E:/FLAG2027_r01_sf/oof_trials_sf.csv`) nhập vào bảng OOF,
  luồng SF từ output `*-r01-sf-l00 / i00 / x00`. Cặp SF đã được chia fold; bộ trộn của fold k học trên **ô tiếng Anh OOF**
  của bốn fold kia (thủ tục học chéo, như `system()`), rồi chấm cặp SF của fold k. Không học, chọn hay chỉnh gì trên SF.
- 128 tập con như SUBSET-01 (40 bộ trộn khác nhau mỗi fold), trò chơi C như CONDBASE-01: logit không còn luồng giữ biến
  điều kiện (ℓ_I → hồi quy trên c_I; ℓ_P → hồi quy trên c_P ở ng, 0 ở g).
- Kiểm nối dây: hệ đủ trên SF trùng cột `base|H7s` của `EXTSF-01/out/score_systems.parquet` tới 1e-9.
- M_SF = trung bình EER của hai ô sf/ng, sf/g; ước lượng chính thức (`estim.py`). 1 000 lần rút theo người mặt (seed 0) cho
  mọi tập con; dyadic (mặt × giọng độc lập, 1 000 lần) cho các phép so chính (bỏ một nhóm, giữ riêng K1–K4, hai cosine).
- Đại lượng: v(S) = M(s_∅) − M(s_S); giữ riêng v({g}), Shapley φ_g, bỏ một nhóm Δ_LOO; tổng ba cách nhìn và hai tỉ số; 21
  tương tác Shapley; nhãn như bài (δ = 0.3; tổn thất / lợi, tương đương CI90, chưa kết luận).
- So miền: mỗi đại lượng trên SF đặt cạnh giá trị M_OOF4 (lồng, đã in trong bài) — chỉ mô tả, không kiểm định khác biệt
  miền (người khác nhau, không có bộ rút chung).

## 3. Luật đọc (viết trước khi tính)

- **S1.** Tỉ số tổng giữ riêng / Shapley > 1 và tổng bỏ một nhóm / Shapley < 1 trên SF → bài viết "the disagreement between
  the three views recurs on SpeakingFaces" kèm hai tỉ số; nếu không → bài nêu rõ mẫu không lặp lại.
- **S2.** Tương tác LPCA–ISPA trên SF: nhãn theo luật (redundant / equivalent / inconclusive / complementary) báo nguyên.
- **S3.** K4 (hai cosine) trên SF: báo nhãn; nếu là tổn thất thì câu "the pair comes close to the system" phải nói nó không
  lặp lại trên SF.
- **S4.** Không câu nào nói khác biệt giữa hai miền là "established"; chỉ đặt cạnh nhau.
- Mọi kết quả (cả trái chiều) vào bài, mục external corpus, và vào phụ lục nếu dài.

## 4. Dự đoán

EXTSF-01: trên SF, ℓ_P đứng riêng tốt hơn H7s (−0.51, chưa kết luận), bỏ LPCA cosine và bỏ ISPA cosine là tổn thất. Dự
đoán: S1 đúng (giữ riêng / Shapley > 1, bỏ / Shapley < 1); tương tác LPCA–ISPA âm; K4 chưa kết luận hoặc tốt hơn hệ.

## 5. Chạy

`python Experiment/SFSUB-01/run.py` (máy, dự kiến 10–15 phút; cần ổ E:) → `out/report.json`, `report.txt`.

## 6. Kết quả (12/12, `report.txt`, `out/report.json`)

Chạy lại 12/12 tối (271 s) với **đúng bộ rút của EXTSF-01** (`NL.boot_table` trên `score_systems.parquet`, xếp theo
khoá) thay bộ rút riêng seed 0: một lượt đọc phản biện thấy bỏ cosine LPCA / ISPA có hai khoảng khác nhau giữa §6.9 và Bảng 9
(`paper/p2_analysis/revision/LOI_CAN_TRANH.md` L2). Ước lượng điểm và mọi nhãn không đổi; số dưới là của lần chạy lại.

- Kiểm nối dây: hệ đủ trùng `base|H7s` của EXTSF-01 (sai khác 0.0); hiệu quả Shapley 1.8e-15. M_SF: H7s 28.46, chỉ điều
  kiện 38.37. 31 bộ ℓ_I, 7 bộ ℓ_P khác nhau mỗi fold.
- Ba cách nhìn (giá trị so với chỉ điều kiện; bỏ / giữ riêng so với H7s, CI95 theo người mặt, [dyadic]):

| Nhóm | riêng | Shapley | bỏ nhóm | giữ riêng nhóm |
|---|---|---|---|---|
| LPCA | +9.77 | +5.59 | +3.88 [3.10, 4.66] tổn thất [2.41, 5.13] | +0.14 chưa kết luận |
| ISPA | +6.97 | +2.99 | +1.37 [0.76, 1.96] tổn thất [0.34, 2.38] | +2.94 tổn thất |
| LPCA norms | +0.21 | +0.11 | +0.11 tương đương | +9.69 tổn thất |
| XALL | −0.01 | −0.02 | −0.04 tương đương | +9.92 tổn thất |
| T3 | +5.85 | +1.21 | −0.60 [−1.11, −0.11] **lợi** [−1.37, +0.25] | +4.05 tổn thất |
| CCA | +2.53 | −0.32 | −0.90 [−1.34, −0.46] **lợi** [−1.61, −0.16] | +7.37 tổn thất |
| tuổi | +1.00 | +0.34 | +0.26 chưa kết luận | +8.91 tổn thất |

- Tổng: riêng 26.32, Shapley 9.91 (= lợi của hệ), bỏ 4.07; tỉ số riêng / Shapley **2.66 [2.39, 2.91]** (M_OOF4 2.84), bỏ /
  Shapley **0.41 [0.27, 0.56]** (M_OOF4 0.18).
- Giữ riêng: họ LPCA +0.13 chưa kết luận; họ danh tính +4.23 tổn thất; **hai cosine −0.69 [−1.31, −0.18] lợi** (dyadic
  [−1.74, +0.30] chứa 0); J2 −0.87 lợi (dyadic chứa 0); J1 (bỏ XALL, CCA, tuổi, norms) −0.81 lợi (dyadic [−1.61, +0.01]).
  Thêm ISPA vào LPCA −0.83 lợi; thêm LPCA vào ISPA −3.63 lợi.
- Tương tác: 5 cặp dư thừa, 0 bổ sung; LPCA × ISPA −3.39 [−4.04, −2.78] dư thừa. Kendall τ Shapley SF so với M_OOF4 lồng
  0.52.
- **Đọc theo luật:** S1 đúng (2.66 > 1 > 0.41) → bài viết "the disagreement between the three views recurs on
  SpeakingFaces". S2: LPCA × ISPA dư thừa. S3: K4 là **lợi** phát hiện được (không phải tổn thất) → bài nêu kèm khoảng
  dyadic chứa 0; Discussion (4) thêm vế này. S4: bài chỉ đặt hai miền cạnh nhau, không nói khác biệt miền "established".
- Dự đoán: S1 đúng, tương tác âm đúng; K4 "chưa kết luận hoặc tốt hơn hệ" đúng (tốt hơn theo người mặt). Ngoài dự đoán:
  bỏ CCA là lợi theo cả hai cách rút; bỏ T3 là lợi chỉ theo người mặt.
- Vào bài: §6.9 đoạn "Component game on SpeakingFaces", Phụ lục C (Bảng 9), Discussion (4), Abstract (một câu),
  Limitations (1 000 lần rút, không có khoảng cho khác biệt miền).

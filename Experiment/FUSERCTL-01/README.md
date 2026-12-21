# FUSERCTL-01: các phát hiện của P2 có còn đúng với bộ trộn khác không

Ghi trước khi tính, 12/12/2026 tối. Kế hoạch chung: docs/PLAN_P2_STRENGTHEN_2026-12-12.md
mục B. Nhận xét phản biện: "chưa có thêm thí nghiệm fuser đối chứng". Limitations của bài:
"Whether the attenuation and redundancy we measure hold for other fusers … is not tested."

## 1. Câu hỏi

Ba phát hiện mức hệ của bài được đo với một bộ trộn: H7s = ℓ_I + ℓ_P, hai hồi quy logistic học riêng có điều kiện giới /
tuổi. Với bộ trộn khác họ, trên **cùng luồng, cùng điều kiện, cùng thủ tục học chéo**:
- **Q1 (ba cách nhìn):** giữ riêng cộng lại vẫn lớn hơn lợi của hệ, bỏ một cộng lại vẫn nhỏ hơn?
- **Q2 (cặp cosine):** chỉ giữ cosine LPCA + ISPA có còn không phân biệt được với hệ đủ?
- **Q3 (thứ hạng nhóm):** thứ hạng Shapley của bảy nhóm có giữ?
- **Q4 (suy giảm):** hiệu ứng mức luồng của các nhánh công thức có còn suy giảm mạnh ở mức hệ?

## 2. Ba họ bộ trộn đối chứng (cố định trước, không chỉnh)

Luồng: mười luồng của H7s (`xall_deep, xall_cca, xall_age, t3_deep, t3_cca, ca, lpca, rfx_nf, rfx_nv, rfx_age`); protocol
g không có `rfx_age` (như ℓ_P). Một tập con S của bảy nhóm G1–G7 giữ các luồng của nhóm trong S. Điều kiện c = sáu điều kiện
của ℓ_I (`pf, pv, |pf−pv|, agef, agev, |agef−agev|`).

| Họ | Bộ trộn của tập S, học riêng từng protocol (ng, g) | Tập rỗng |
|---|---|---|
| **J** (logistic chung) | một hồi quy logistic trên [z_S; c; z_S ⊗ c], chuẩn hoá z-score, C = 1, như `logistic()` của `fuser_core` | logistic trên c |
| **G** (gradient boosting) | `HistGradientBoostingClassifier` trên [z_S; c]: max_iter 300, learning_rate 0.05, max_leaf_nodes 15, min_samples_leaf 200, l2_regularization 1.0, early_stopping False, random_state 0; điểm = `decision_function` | cùng mô hình trên c |
| **A** (trung bình không học trọng số) | trung bình của sign_k (z_k − μ_k) / σ_k trên các luồng của S; μ, σ, dấu (tương quan với nhãn) tính trên hàng học; không dùng điều kiện | điểm hằng (EER 50) |

- Thủ tục: học chéo như bộ trộn của bài (`cross_fit`: bộ trộn của fold k học trên ô tiếng Anh ngoài fold k; held-out học
  trên mọi ô tiếng Anh ngoài fold).
- J và G giữ điều kiện trong mọi tập con, như trò chơi chính của bài (tập rỗng = bộ trộn chỉ điều kiện của chính họ đó).
  A không có điều kiện, nên trò chơi của A là trò chơi không giữ điều kiện (v(∅) = 0, M(∅) = 50).
- Đối chiếu: H7s **học chéo** (cột SUBSET-01 / CONDBASE-01), vì bộ trộn đối chứng dùng thủ tục học chéo. Bài đã báo các tỉ
  số của H7s dưới thủ tục học chéo (`kvRatioCross`): giữ riêng / v(N) 2.85 (M_OOF4), 3.01 (M_MAV); bỏ một / v(N) 0.185, 0.153.

## 3. Đại lượng

Thước đo M_OOF4, M_MAV (ngoài fold), VAL4 (held-out); EER ước lượng chính thức (`estim.py`). Với mỗi họ F:
- **Mức hệ:** M(F đủ) − M(H7s), M_OOF4 / M_MAV / VAL4, khoảng 10 000 lần rút, nhãn như bài. Chỉ mô tả.
- **Ba cách nhìn** (M_OOF4, M_MAV): giữ riêng v({g}) = M(∅) − M({g}); bỏ một M(N∖g) − M(N); Shapley (128 tập con, ước lượng
  điểm); v(N) = M(∅) − M(N). Hai tỉ số ρ_alone = Σ giữ riêng / v(N), ρ_loo = Σ bỏ một / v(N), khoảng 10 000 lần rút (16 cột).
- **Cặp cosine:** M({LPCA, ISPA}) − M(N), khoảng 10 000 lần rút, nhãn.
- **J1 / J2** của bài (bỏ cùng lúc XALL, CCA, tuổi, LPCA norms; chỉ giữ LPCA, ISPA, LPCA norms): Δ so với F đủ, nhãn.
- **Thứ hạng:** Kendall τ giữa Shapley M_OOF4 của F và của H7s học chéo; hai nhóm đầu.
- **Suy giảm:** với 59 lượt (48 nhánh quét + 11 lượt ngoài quét), Δ_sys^F(a) = M_OOF4(F trên luồng của a) − M_OOF4(F trên
  luồng của lượt tham chiếu của a); Δ_str(a) lấy nguyên từ `ATTENFIX-01/out/stream_level.csv` (không phụ thuộc bộ trộn).
  ρ Spearman trên 48 nhánh quét; trung vị tỉ số có dấu Δ_sys / Δ_str trên các nhánh quét có |Δ_str| ≥ 0.3 (33 nhánh, như
  bài: 0.131, ρ 0.613). Ước lượng điểm, như bài.
- Bootstrap: 10 000 lần rút người mặt, seed 1, dùng chung mọi cột (`FC.Boot`), như bài.

## 4. Luật đọc (ghi trước)

- **R1 (Q1).** Với họ F và thước đo m ∈ {M_OOF4, M_MAV}: "ba cách nhìn bất đồng như H7s" nếu cận dưới CI95 của ρ_alone > 1
  **và** cận trên CI95 của ρ_loo < 1. Đúng ở cả hai thước đo → bài viết "the disagreement between the three views recurs
  under fuser F"; đúng ở một → nêu thước đo; không đúng ở thước đo nào → "does not recur under fuser F", kèm số.
- **R2 (Q2).** Nhãn của cặp cosine so với F đủ trên M_OOF4 và M_MAV: tương đương ở cả hai → "the two cosines carry the
  system under F"; tổn thất ở một → "the remaining groups are jointly needed under F"; còn lại chưa kết luận. So với đọc
  của H7s trong bài.
- **R3 (Q3).** τ ≥ 0.6 và cùng hai nhóm đầu → "the ranking holds under F"; τ < 0.3 → "the ranking depends on the fuser";
  còn lại "partly holds".
- **R4 (Q4).** Trung vị tỉ số ≤ 0.3 → "strong attenuation recurs under F"; 0.3 < trung vị ≤ 0.5 → "attenuation recurs,
  weaker"; > 0.5 → "the attenuation is specific to the H7s fuser". Báo kèm ρ.
- Mức hệ chỉ mô tả; không đổi hệ được phân tích, không chọn họ nào.
- Lớp phân tích trong bài: "specified later, before computation" (§4.7). Kết quả viết vào bài theo
  PLAN_P2_STRENGTHEN §3 B, không theo hướng của kết quả.

## 5. Kiểm trước khi đọc

- **K1 (máy tính):** cùng mã, với bộ trộn H7s (`FC.system`) thay họ đối chứng, cột tập đủ và bảy phép bỏ một trùng
  `scores_oof` của gói p2review (`C:<bits>`, tức CONDBASE-01) tới 1e-9; tỉ số ρ_alone, ρ_loo điểm trùng 2.849 / 0.185.
- **K2 (họ G):** chạy hai lần cùng một tập con cho cùng điểm (tất định).
- **K3 (gói nhánh):** H7s dựng lại từ bảng gốc + cột đổi của mỗi lượt trùng `docs/he_thong/r01_dev` `<tag>|H7s` tới 1e-9
  (`pack_arms.py`, kiểm cả bảng tạm và bảng dựng lại).
- **K4:** mọi điểm hữu hạn; Δ_sys^H7s dựng lại từ gói trùng `results.json` (cột `system` của `stream_level.csv`) tới 1e-6.

**Ghi thêm 13/12 00:55, trước khi có kết quả nào của lượt thật (chỉ đổi kiểm và đường chạy, không đổi họ, đại lượng hay
luật R1–R4):**
- **Lý do.** Smoke máy họ J: K1 = 0 và K4 = 5.6e-17. Smoke Kaggle cùng mã và cùng phiên bản (sklearn 1.7.2, scipy 1.16.3,
  numpy 2.3.5) cho K1 = 0.020 logit. Ở máy, chỉ đổi `OMP_NUM_THREADS` đã làm K1 lệch 1.4e-3. Vậy độ lệch là sai khác số
  học của LBFGS giữa hai máy (BLAS, tập lệnh CPU), không phải lỗi mã. Ngưỡng 1e-9 chỉ đạt được trên cùng máy.
- **K1 mới.** Báo độ lệch logit lớn nhất (K1_score) và độ lệch lớn nhất của ba thước đo EER giữa bộ trộn H7s dựng lại trên
  Kaggle và cột `C:<bits>` (K1_eer). Đạt khi K1_score ≤ 0.1 và K1_eer ≤ 0.02 điểm, tức nhỏ hơn biên δ = 0.3 khoảng 15 lần.
- **Gốc so sánh.** Mọi phép so "họ F so với H7s" dùng H7s **dựng lại trên cùng máy** (tập đủ của K1), thay cột `base` đã
  lưu. Nhờ vậy sai khác giữa hai máy không lọt vào hiệu cần đo.
- **K4 mới.** Δ_sys^H7s dựng lại trên Kaggle khớp `stream_level.csv` tới 0.02 điểm.
- **Đường chạy.** Mỗi họ chạy hai notebook song song: `PART=core` (K1, 128 tập con, lần rút, ba cách nhìn) và `PART=arms`
  (62 lượt, K4). Notebook bật `--internet` để ghim phiên bản và assert phiên bản sau `pip`. Smoke G / A chạy trên Kaggle, không
  chạy ở máy (CPU máy bận; chạy trên Kaggle.

## 6. Dự đoán

- J: mức hệ gần H7s (|Δ| < 0.3 trên M_OOF4); R1 đúng ở cả hai thước đo; cặp cosine chưa kết luận; τ ≥ 0.6; trung vị suy
  giảm 0.1–0.25.
- G: mức hệ tệ hơn H7s 0–0.5; R1 đúng; τ ≥ 0.6; trung vị suy giảm ≤ 0.3.
- A: mức hệ tệ hơn H7s 2–5 điểm (log-norm và tuổi vào trung bình không trọng số); R1 có thể trượt vì bỏ một nhóm yếu có thể
  làm hệ tốt hơn (ρ_loo âm); trung vị suy giảm 0.1–0.3 (mỗi luồng chỉ góp 1/10 điểm).

## 7. Đường chạy

1. `pack_arms.py` (máy, đọc E:): luồng của 62 lượt → `D:/FLAG2027_p2fuserctl_pack/arms_{oof,dev}.parquet`, `arms_meta.json`.
2. Dataset riêng tư `flag2027-p2fuserctl-p`: gói nhánh + `fuserctl_run.py`; notebook đọc thêm
   `flag2027-p2review-p`. Ba notebook Kaggle CPU, mỗi họ một notebook (`FAMILY=J|G|A`), smoke trước.
3. `run.py report` ở máy gom ba output, áp luật, ghi §8.

## 8. Kết quả

13/12 02:10. Sáu notebook Kaggle CPU: `flag-2027-p2r-fuserctl-{j,g}-{core,arms}`,
`flag-2027-p2r-fuserctl-a-{core,arms}`. Output: `out/fuserctl_{J,G,A}_{core,arms}.json`. Report: `report.txt`,
`out/summary.json`. Mọi khoảng dùng 10 000 lần rút theo danh tính mặt, seed 1.

**Kiểm.**
- K1: logit lệch 0.020, EER lệch 0.0033 điểm (ngưỡng ghi thêm 0.1 / 0.02) → đạt.
- K2 (G) = 0.
- K3 = 0 ở cả 62 lượt.
- K4 (J) = 0.0067 điểm (ngưỡng 0.02) → đạt.

**Mức hệ, so với H7s dựng lại trên cùng máy (chỉ mô tả).**

| Họ | M_OOF4 | M_MAV | VAL4 |
|---|---|---|---|
| J (logistic chung) | +0.03 [−0.41, 0.42] chưa kết luận | −0.25 [−0.71, 0.24] chưa kết luận | +0.73 [−0.58, 1.43] chưa kết luận |
| G (gradient boosting) | +0.20 [−0.39, 0.75] chưa kết luận | +0.33 [−0.30, 0.83] chưa kết luận | +1.18 [−0.16, 2.62] chưa kết luận |
| A (trung bình không học) | +3.54 [2.13, 4.96] tệ hơn | +3.06 [2.04, 4.10] tệ hơn | +2.19 [0.10, 3.77] tệ hơn |

Không họ đối chứng nào tốt hơn H7s một cách phát hiện được.

**Ba cách nhìn (R1).** Ước lượng điểm, kèm CI95 của tỉ số.

| Họ | Thước đo | v(N) | Σalone / v(N) | ΣLOO / v(N) | R1 |
|---|---|---|---|---|---|
| J | M_OOF4 | 11.00 | 2.99 [2.60, 3.29] | 0.113 [0.024, 0.241] | đúng |
| J | M_MAV | 10.52 | 3.02 [2.72, 3.31] | 0.125 [0.027, 0.207] | đúng |
| G | M_OOF4 | 9.44 | 2.87 [2.58, 3.17] | 0.101 [−0.008, 0.267] | đúng |
| G | M_MAV | 9.31 | 2.99 [2.73, 3.22] | −0.003 [−0.074, 0.173] | đúng |
| A | M_OOF4 | 25.31 | 4.89 [4.71, 5.08] | 0.132 [0.069, 0.218] | đúng |
| A | M_MAV | 22.15 | 4.91 [4.76, 5.08] | 0.114 [0.063, 0.156] | đúng |

H7s học chéo: 2.849 / 0.185 (M_OOF4), 3.007 / 0.153 (M_MAV). **R1: bất đồng giữa ba cách nhìn tái lập ở cả hai thước đo,
với cả ba họ.**

**Cặp cosine so với F đủ (R2).**
- J: +0.16 / −0.06 (M_OOF4 / M_MAV), đều chưa kết luận.
- G: +0.44 / +0.16, đều chưa kết luận.
- A: −2.86 [−4.28, −1.59] / −2.85 [−4.00, −1.78]. Cặp cosine **tốt hơn** trung bình đủ một cách phát hiện được, vì trung
  bình không trọng số cho luồng yếu cùng sức nặng.

Luật R2 chỉ có nhánh "tương đương" / "tổn thất", nên cả ba họ đọc là **chưa kết luận**, như H7s trong bài. Nhãn "tốt hơn"
của A ghi như mô tả.

**Thứ hạng Shapley (R3).**
- J: τ 1.00, hai nhóm đầu trùng H7s (M_OOF4: LPCA, ISPA; M_MAV: ISPA, LPCA).
- G: τ 0.90, hai nhóm đầu trùng.
- A: τ 1.00, hai nhóm đầu trùng. Shapley của LPCA norms âm (−2.78 / −2.63): thêm hai log-norm vào trung bình không trọng
  số làm hệ tệ hơn.

**R3: thứ hạng giữ với cả ba họ.**

**Suy giảm (R4).** 33 nhánh quét có |Δ_str| ≥ 0.3; H7s: trung vị 0.131, ρ 0.613 trên 48 nhánh.

| Họ | Trung vị Δ_sys / Δ_str | ρ | Đổi dấu |
|---|---|---|---|
| J | 0.130 | 0.678 | 4 |
| G | 0.116 | 0.680 | 4 |
| A | 0.066 | 0.466 | 11 |

**R4: suy giảm mạnh tái lập với cả ba họ.**

**J1 / J2.**
- J, G: mọi nhãn chưa kết luận.
- A: J1 tốt hơn (M_OOF4 −3.06, M_MAV −3.14). J2 tệ hơn (+3.22 / +2.99, VAL4 +4.21).

**Đối chiếu dự đoán §6.**
- J: đúng hết (mức hệ +0.03; R1; cặp chưa kết luận; τ 1.00; trung vị 0.130).
- G: đúng hết (+0.20; R1; τ 0.90; trung vị 0.116).
- A: mức hệ tệ hơn 3.54 trong khoảng dự đoán 2–5. Dự đoán "R1 có thể trượt vì ρ_loo âm" sai: ρ_loo của A dương và R1
  đúng. Trung vị suy giảm 0.066 thấp hơn khoảng dự đoán 0.1–0.3, tức suy giảm còn mạnh hơn dự đoán.

**Cho bài (mục H, PLAN §3 B).**
- Một bảng phụ lục "control fusers".
- Hai đến ba câu ở §6.3 và §6.5.
- Câu Limitations "not tested for other fusers" thay bằng: ba hiện tượng (bất đồng ba cách nhìn, thứ hạng, suy giảm) tái
  lập với hai bộ trộn học được khác dạng và một trung bình không học.

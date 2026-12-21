# SENS10K-01: đưa sáu phân tích độ nhạy của P2 lên 10 000 lần rút

Ghi trước khi tính, 12/12/2026 tối. Kế hoạch chung: docs/PLAN_P2_STRENGTHEN_2026-12-12.md
mục C. Nhận xét phản biện: "6 kiểm tra nhạy cảm vẫn dừng ở 1.000 resamples". Bài (§4.6): "Six sensitivity
analyses were not repeated with 10,000 draws; they keep 1,000 resamples and say so where they appear."

## 1. Sáu phân tích (nguồn hiện tại, 1 000 lần rút, seed 0)

| # | Phân tích | Chỗ trong bài | Thí nghiệm nguồn |
|---|---|---|---|
| S1 | Bỏ khỏi đánh giá cặp của 50 người có nhãn bị cờ (OOF-clean) và người giữ ra bị cờ (VAL4-dup), bộ trộn học chéo | §6.7 "flagged identities" | [VALDUP-01](../VALDUP-01/README.md) |
| S2 | Học lại lồng Q1–Q4′ của ISPA và bốn nhánh quét (55 lượt) | §6.7 "Scoring procedure" | [NESTARM-01](../NESTARM-01/README.md) |
| S3 | Bảy phép bỏ / đổi bộ trộn F1–F7 dưới thủ tục lồng | §6.7 "Scoring procedure" | [NESTFUSER-01](../NESTFUSER-01/README.md) |
| S4 | Trò chơi tập con không giữ điều kiện (cột "cũ") | §6.3 | [CONDBASE-01](../CONDBASE-01/README.md) / [SUBSET-01](../SUBSET-01/README.md) |
| S5 | Bộ trộn đông cứng dưới thủ tục lồng | §6.3 | [NESTSTACK-01](../NESTSTACK-01/README.md) / [FROZEN-01](../FROZEN-01/README.md) |
| S6 | SpeakingFaces: các phép so E1–E7, H_src và trò chơi 128 tập con | §6.9, Phụ lục C | [EXTSF-01](../EXTSF-01/README.md), [SFSUB-01](../SFSUB-01/README.md) |

## 2. Cách làm

- Mỗi phân tích tính lại **đúng các đại lượng bài đang báo**, với bộ rút chính của bài: 10 000 lần rút người mặt, seed 1
  (`FC.Boot` / `estim`), percentile; chỗ nào bài dùng thêm dyadic thì dyadic cũng 10 000 lần (`estim.TableDraws`, seed 1).
  Bộ rút dựng trên đúng bảng mà phân tích dùng (S1: bảng đã thu hẹp; S6: bảng SpeakingFaces).
- Điểm (ước lượng điểm, cột điểm) không đổi; chỉ khoảng và nhãn đổi. Kiểm nối dây: chạy lại với 1 000 lần rút, seed 0 phải
  cho đúng khoảng và nhãn đang có trong bài / README nguồn (sai khác 0 ở nhãn, ≤ 1e-6 ở đầu mút).
- **Thêm cho S6 (khoảng còn thiếu):** hiệu giữa SpeakingFaces và OOF của hai tỉ số ba cách nhìn
  (ρ_alone, ρ_loo trên M_SF so với M_OOF4, trò chơi giữ điều kiện). Hai tập người rời nhau, nên lấy lần rút b của SF và lần
  rút b của OOF độc lập (10 000 lần mỗi bên, seed 1 cho OOF như bài, seed 2 cho SF), CI95 percentile của hiệu. Phía OOF
  dùng cùng thủ tục với trò chơi SF (bộ trộn học chéo trên ô tiếng Anh ngoài fold, tức cột `C:<bits>` của gói p2review);
  hiệu so với giá trị lồng chính của bài chỉ báo điểm.
- Nơi chạy: máy nếu dưới 15 phút, không thì Kaggle CPU theo khuôn BOOT10K-01 (gói `flag2027-p2review-p` /
  `flag2027-p2revstat-p` hoặc gói mới riêng tư; smoke trước; `[boot]` / `[cell]`; mốc vào `docs/RUNS.md`).

## 3. Luật đọc (ghi trước)

- 10 000 lần rút thay 1 000 lần ở mọi chỗ của sáu phân tích, bất kể kết quả. Câu "Six sensitivity analyses were not repeated
  with 10,000 draws…" bị bỏ khỏi bài.
- Luật đọc gốc của từng thí nghiệm nguồn được áp lại nguyên văn với khoảng mới. Nhãn nào đổi thì câu tương ứng của bài viết
  theo nhãn mới, và đoạn "Resampling" của §6.7 kê: số nhãn đổi trong sáu phân tích, mỗi nhãn đổi cách ngưỡng bao nhiêu ở
  1 000 lần.
- Đọc gốc nào đổi (ví dụ S1 "every held-out label unchanged", S2 "change no label", S3 "changes one of 14 labels") thì bài
  nêu đọc mới.
- Hiệu SF − OOF của tỉ số: CI95 không chứa 0 → bài nêu bất đồng ba cách nhìn mạnh / yếu hơn trên SF; chứa 0 → "not
  detectably different between the corpora". Bỏ câu "has no interval for the difference between the corpora".
- Lớp phân tích: sensitivity (§4.7).

## 4. Dự đoán

BOOT10K-01 đổi 5 nhãn trên khoảng 200 phép so chính, mỗi nhãn có cận cách ngưỡng ≤ 0.01. Dự đoán: 0–4 nhãn đổi trong sáu
phân tích, đều là nhãn sát ngưỡng ở 1 000 lần (F7 trên M_MAV ở S1 −0.31 là ứng viên; Q4′ ở S2 là ứng viên). Hiệu SF − OOF của
ρ_alone chứa 0.

### Ghi thêm, trước khi có kết quả (12/12 tối, khi viết mã; chưa thấy số nào ở 10 000 lần)

Chi tiết thực thi, không đổi luật §2–§4:

- **Mỗi phân tích giữ đúng cách rút của nguồn, chỉ đổi số lần rút và seed.** Bộ rút theo người mặt của notebook 32
  (`FC.Boot`): S1 (dựng lại trên bảng đã thu hẹp), S3, S4, S5, bốn nhánh quét của S2, phía OOF của hiệu D. Bộ rút theo ô
  kiểu ISPA-FACTOR-01 / NLREG-01 (người mặt + dyadic, rng đi lần lượt qua các ô đã sắp): bảng Q của S2 (6 ô), E1–E7 và
  SFSUB của S6 (8 ô của bảng EXTSF, như nguồn), phía MAV của H_src (4 ô của SOLO-01). Ở 10 000 lần mọi bộ dùng seed 1 thay
  seed 0. S6 chấm bằng ước lượng chính thức như bài (EERPIN-01 `extsf_official`), không phải bản gốc của EXTSF-01.
- **S5:** phép tính lồng thật nằm ở phần "che đông cứng lồng" của NESTSUB-01 (bộ trộn fold k học trên bảng trong
  NL/NI/NX của NESTSTACK-01). NESTSUB không lưu cột điểm che, nên `make_frozen.py` chép nguyên đoạn mã đó và dựng lại
  (kiểm che rỗng = hệ lồng đủ: 0.0).
- **S3:** 14 nhãn của bài = F1–F7 × {M_OOF4, M_MAV}; OOF4_ng / OOF4_g báo kèm; các biến thể mô tả (w, C, giới thật) không
  tính lại vì câu S3 của bài chỉ nói về F1–F7.
- **S4:** "các phép so định trước" = K1–K4 (CONDBASE-01 B2), nên tính cả K4 của trò chơi cũ (số nguồn: KEEPONLY-01).
  VAL4 của trò chơi cũ không tính lại (câu của bài chỉ nói M_OOF4, M_MAV). Hiệu Shapley φ^C − φ^cũ tính qua 19 tập con
  đổi (bằng nhau về đại số với phép tính đủ 128 tập con, các tập con còn lại triệt tiêu); nguồn dùng 200 lần rút đầu của
  bộ 1 000, nên kiểm nối dây dùng 200 lần đầu, còn bản 10 000 dùng đủ 10 000 lần.
- **S1:** phía bảng đủ ở 10 000 lần trùng bộ rút của bài (BOOT10K-01), dùng để kiểm chéo đường 10 000 lần; nhãn đổi của S1
  so trên bảng thu hẹp.
- **D (hiệu SF − OOF):** tổng Shapley bằng v(đủ) (tính hiệu quả), nên mỗi tỉ số chỉ cần 16 tập con (rỗng, đủ, 7 giữ riêng,
  7 bỏ một). Phía SF: bộ rút theo ô của EXTSF, seed 2; phía OOF: `FC.Boot(oof, 10 000, seed 1)` trên cột `C:<bits>`, M_OOF4.
  Hai tỉ số nằm hai phía của 1 (giữ riêng > 1 > LOO), nên "bất đồng mạnh hơn trên SF" nghĩa là tỉ số của SF xa 1 hơn
  (ρ_alone lớn hơn, ρ_loo nhỏ hơn).
- **Đếm nhãn đổi:** chỉ các đại lượng độ nhạy (bảng thu hẹp, lồng, trò chơi cũ, che lồng, SF); các đại lượng chính tính
  kèm (bảng đủ, học chéo) đã ở 10 000 lần trong bài nên chỉ để đối chiếu. Khoảng cách tới ngưỡng của một nhãn đổi = giá
  trị ở 1 000 lần của tiêu chí đã đổi phía: CI95 loại 0 (max(lo, −hi)), CI90 nằm trong ±0.3 (min(0.3 − hi, lo + 0.3)),
  CI95 dyadic loại 0, cận dưới CI95 của phần bù (S5).
- **Nơi chạy:** máy đang hết bộ nhớ ảo (các phiên khác chiếm), lượt thử 20 lần rút ở máy chết vì không cấp được 2 MB, nên
  mọi phép tính chạy trên Kaggle CPU: smoke 20 lần rút → lượt kiểm nối dây (1 000 lần, seed 0) → lượt thật (10 000, seed 1;
  tính lại cả 1 000 / seed 0 để đặt cạnh).
- **Sửa cách chạy (13/12 00:13, sau kiểm nối dây, trước khi thấy số nào ở 10 000 lần):** chạy trên Kaggle, mỗi phân tích S1–S6, D là một notebook Kaggle CPU riêng chạy song song (`push.sh`), gộp ở máy
  bằng `merge.py`; smoke chính là lượt kiểm nối dây (1 000 / seed 0; D 200 lần). `wire()` đếm số khoá đã so và coi một nhóm
  không so khoá nào là lệch, để kiểm nối dây không đạt "suông". Luật đọc §2–§4 không đổi.

## 5. Kết quả

13/12 00:13–00:41, bảy lượt Kaggle CPU song song (gói `flag2027-sens10k-p`; scikit-learn 1.7.2, scipy 1.16.3,
numpy 2.3.5 trong mọi log): `flag-2027-p2r-sens10k-s1`, `…-s2`, `…-s3`,
`…-s4`, `…-s5`, `…-s6`, `…-d` (322–1 464 s mỗi lượt). Gộp:
`out/sens10k.json`, `report.txt`; output từng phần ở `out/parts/<s1…d>/`.

- **Kiểm nối dây đạt:** 623 nhóm / 2 493 khoá so (1 000 lần, seed 0 so với số của nguồn; bảng đủ của S1 và học chéo của
  S2 ở 10 000 lần so với BOOT10K-01), lệch 0. Ước lượng điểm không đổi.
- **Số nhãn đổi khi lên 10 000 lần, seed 1:** 10 trên 333 đại lượng độ nhạy (8 nhãn / cờ gốc + 2 nhãn đọc của S5 suy từ
  chúng). Mọi nhãn đổi đều sát ngưỡng ở 1 000 lần (|khoảng cách| ≤ 0.026):

| # | Đại lượng | 1 000 / seed 0 | 10 000 / seed 1 | Cách ngưỡng ở 1 000 |
|---|---|---|---|---|
| S1 | OOF-clean, bỏ ISPA, M_OOF4 (+0.72) | tệ hơn, CI95 [+0.015, +1.313] | chưa kết luận, [−0.012, +1.348] | CI95 loại 0: 0.015 |
| S2 | Q4′ lồng, M_MAV (thước đo phụ) | chưa kết luận, CI90 [−0.302, −0.079] | tương đương, [−0.299, −0.074] | CI90 trong ±0.3: −0.002 |
| S2 | Tử số R của Q3 lồng, M_OOF4 (thước đo phụ) | CI95 [−0.026, +1.174] chứa 0 | [+0.024, +1.199] loại 0 | −0.026 |
| S3 | F3 lồng, M_MAV | chưa kết luận, CI90 [0.036, 0.302] | tương đương, [0.032, 0.300] (cận trên làm tròn đúng bằng 0.3) | −0.002 |
| S5 | Che đông cứng XALL, M_OOF4 | tương đương, CI90 [−0.152, +0.295] | chưa kết luận, [−0.155, +0.311] | 0.005 |
| S5 | → đọc XALL, M_OOF4 | little use | inconclusive | 0.005 |
| S5 | Phần bù XALL, M_MAV | tương đương, CI90 [−0.115, +0.282] | chưa kết luận, [−0.103, +0.302] | 0.018 |
| S5 | Phần bù tuổi, M_MAV | tệ hơn, CI95 [+0.019, +0.817] | chưa kết luận, [−0.008, +0.810] | 0.019 |
| S5 | → đọc tuổi, M_MAV | fuser recovers | inconclusive | 0.019 |
| S6 | Shapley tuổi trên SF (SFSUB) | tệ hơn, CI95 [+0.005, +0.672] | chưa kết luận, [−0.001, +0.669] | 0.005 |

- **Đọc gốc từng phân tích (luật gốc áp lại nguyên văn):**
  - **S1 (VALDUP-01):** VAL4-dup không nhãn nào đổi ở cả hai cài đặt → "every held-out label unchanged" giữ. OOF-clean: ở
    10 000 lần (cả hai bảng cùng 10 000) còn **4** nhãn khác bảng đủ (bỏ tuổi M_MAV, F1 M_MAV, F3 M_OOF4, F7 M_MAV), không
    còn F3 M_MAV vì nhãn bảng đủ của nó ở 10 000 lần đã là tương đương như bảng sạch. Nhãn bỏ ISPA của bảng sạch đổi cùng
    chiều với bảng đủ (cả hai chưa kết luận ở 10 000), nên không tạo khác biệt. Luật vẫn V2; câu "năm nhãn đổi" của bài thành
    bốn.
  - **S2 (NESTARM-01):** nhãn E / I của Q1–Q4′ và bốn nhánh quét không đổi (A1 vẫn "False" vì cùng lý do phụ của Q4′; A3
    giữ). Thay đổi chỉ ở thước đo phụ: Q4′ lồng trên M_MAV thành tương đương; tử số R trên M_OOF4 nay loại 0 (R 0.73).
  - **S3 (NESTFUSER-01):** vẫn "changes one of 14 labels" (F3 M_OOF4 tương đương → chưa kết luận khi lồng), luật L2. F3
    M_MAV đổi sang tương đương ở cả học chéo lẫn lồng, nên không thành khác biệt lồng / chéo.
  - **S4 (CONDBASE-01):** không nhãn nào đổi; nhãn trò chơi cũ = nhãn trò chơi C; mọi CI95 của φ^C − φ^cũ loại 0 trên
    M_OOF4, M_MAV, NG2 (không trên G2) như nguồn, nay bằng 10 000 lần thay 200.
  - **S5 (FROZEN / NESTSUB):** đọc đổi ở hai ô: XALL M_OOF4 "little use" → "inconclusive"; tuổi M_MAV "fuser recovers" →
    "inconclusive". Còn lại giữ: T3 (hai thước đo) và tuổi M_OOF4 vẫn "fuser recovers", LPCA norms M_MAV vẫn "little use".
  - **S6 (EXTSF / SFSUB):** E1a, E2, E3, E7 vẫn tái lập; E1b, E4, E5, E6 vẫn chưa kết luận; H_src vẫn được ủng hộ (+2.17
    [1.25, 3.25]); đọc SFSUB giữ (mẫu lặp lại, LPCA / ISPA thừa, hai cosine giúp, 5 thừa / 0 bù). Chỉ nhãn Shapley của tuổi
    đổi (bảng phụ lục).
- **Hiệu SF − OOF của tỉ số ba cách nhìn (SF seed 2, OOF seed 1, 10 000 lần mỗi bên):**
  - ρ_alone: SF 2.657 [2.398, 2.902] − OOF 2.849 [2.560, 3.124] = **−0.192 [−0.575, +0.175]**, chứa 0 → "not detectably
    different between the corpora" (so lồng chính 2.841: −0.184, chỉ điểm).
  - ρ_loo: SF 0.411 [0.271, 0.557] − OOF 0.185 [0.096, 0.256] = **+0.226 [+0.073, +0.400]**, loại 0 → bất đồng ở cách nhìn
    bỏ một **yếu hơn trên SF** (tỉ số SF gần 1 hơn); so lồng chính 0.182: +0.229, chỉ điểm.
- **Dự đoán §4:** "0–4 nhãn đổi" sai (10, hay 8 nếu không đếm nhãn đọc suy ra); "đều sát ngưỡng ở 1 000 lần" đúng (≤ 0.026).
  F7 M_MAV ở S1 không đổi; Q4′ ở S2 có đổi (trên M_MAV). Hiệu SF − OOF của ρ_alone chứa 0: đúng.
- **Áp vào bài (§3):** bỏ câu "Six sensitivity analyses were not repeated with 10,000 draws…" và câu "has no interval for the
  difference between the corpora"; đoạn "Resampling" của §6.7 kê 10 đại lượng đổi (bảng trên, khoảng cách ở 1 000 lần); câu
  của S1 (năm → bốn nhãn OOF-clean), S5 (đọc XALL M_OOF4, tuổi M_MAV), S6 (Shapley tuổi) viết theo nhãn mới; S2 thêm hai
  thay đổi thước đo phụ nếu bài có nêu; S3, S4 giữ câu. Việc sửa bài là của phiên chính (mục H).

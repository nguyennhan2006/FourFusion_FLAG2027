# REVSTAT-01: thống kê bổ sung cho bài P2 theo lượt đọc phản biện 11/12

Ghi trước khi chạy, 11/12/2026. Người dùng: "fix hết" các việc trong `paper/p2_analysis/REVIEW_2026-12-09.md` và
`REVIEW_2026-12-11.md`. Thí nghiệm này gộp các việc tính lại #5, #6, #7, #8, #26, #28 vào một lượt Kaggle CPU. Không
học lại mô hình nào: mọi cột điểm đã có, chỉ rút bootstrap và tính lại.

## 1. Câu hỏi

- **Q-A (#5, #28):** mọi khoảng của bài báo bằng 10 000 lần rút theo người mặt (seed 1), thay cho 1 000 lần (seed 0).
  BOOT10K-01 đã có 10 000 lần cho các phép so có nhãn. Lượt này tính nốt phần còn thiếu: giá trị giữ riêng, Shapley, tổng và
  tỉ số, bốn hàng độ nhạy của Bảng 4 (w, C, giới thật).
- **Q-B (#26):** độ lệch của phân phối bootstrap so với ước lượng (trung vị lần rút − ước lượng), và khoảng BCa (z₀ từ tỉ lệ
  lần rút dưới ước lượng, hệ số gia tốc từ jackknife bỏ từng người mặt), cho mọi phép so có nhãn trên M_OOF4, M_MAV, VAL4.
  Lý do: ở cột VAL4, 20 trên 21 ước lượng của Bảng 2 và Bảng 4 nằm ở nửa trên khoảng phân vị của chính nó.
- **Q-C (#7):** chỉ số tương tác Shapley cho 21 cặp nhóm luồng:
  I(i, j) = Σ_{S ⊆ N∖{i,j}} |S|! (n − |S| − 2)! / (n − 1)! · [v(S∪{i,j}) − v(S∪{i}) − v(S∪{j}) + v(S)],
  với v(S) = M(s_∅) − M(s_S) (trò chơi giữ biến điều kiện, như bài). I > 0 là bổ trợ, I < 0 là trùng thông tin.
- **Q-D (#6):** mọi đại lượng mức thành phần tính trên bộ trộn lồng hoàn toàn (128 tập con của NESTSUB-01):
  - Δ_LOO của bảy nhóm (Bảng 2, cột ngoài fold);
  - các hàng giữ riêng của Bảng 3;
  - v({g}), φ_g, ba tổng và hai tỉ số;
  - tập tốt nhất mỗi cỡ;
  - chỉ số tương tác.
  Tất cả có khoảng 10 000 lần rút.
- **Q-E (#8):** thước đo ở điểm vận hành cho H7s và năm biến thể (bỏ cosine LPCA, bỏ cosine ISPA, chỉ giữ cặp cosine, chỉ
  giữ họ LPCA, bộ trộn chỉ điều kiện):
  - FNMR tại FMR = 1 % và 5 %;
  - minDCF chuẩn hoá với P_target = 0.05, C_miss = C_fa = 1.
  Tách NG / G, trên M_OOF4 và VAL4; khoảng 10 000 lần rút cho hiệu so với H7s.

## 2. Cách làm

- Gói: `D:/FLAG2027_p2review_pack` (BOOT10K-01), cộng ba file mới:
  - `nested_subsets_oof.parquet`: 128 cột lồng, NESTSUB-01 ghi thêm ngày 11/12, phép tính không đổi;
  - `fuser_scores_{oof,dev}.parquet`: F1–F7 và bảy hàng độ nhạy, FUSERABL-01 ghi thêm, phép tính không đổi.
- Lượt rút dùng đúng bộ rút "big" của BOOT10K-01: `FC.Boot(·, 10000, seed 1)`.
- Kiểm nối dây trước khi đọc:
  1. Khoảng phân vị 10 000 lần của mọi phép so trong `spec["face"]` trùng `boot10k.json` (sai ≤ 1e-6).
  2. Cột lồng đủ và bảy phép bỏ lồng trùng cột `nest:*` của gói (sai ≤ 1e-9).
  3. Cột F1–F7 trùng `fuser:F*` của gói (sai ≤ 1e-9).
- BCa: z₀ = Φ⁻¹(#{θ* < θ̂} / B); a = Σ(θ̄ − θ₋ᵢ)³ / (6 [Σ(θ̄ − θ₋ᵢ)²]^{3/2}) từ jackknife bỏ từng người mặt của bảng (196 người
  OOF, 28 người dev); phân vị α′ = Φ(z₀ + (z₀ + z_α) / (1 − a (z₀ + z_α))). Nhãn BCa theo cùng luật δ = 0.3.
- Ước lượng EER chính thức (`estim.py`, `official`).

## 3. Luật đọc (ghi trước, không đổi sau khi thấy kết quả)

- **R1 (Q-A).** Bài báo báo mọi khoảng và nhãn từ 10 000 lần rút seed 1. Bỏ các dấu ‡ / §. Câu ở §4.5 viết lại thành:
  khoảng 10 000 lần; 1 000 lần (seed 0) chỉ còn là một câu độ nhạy, nêu số nhãn đổi.
  - Đây là đổi cách báo so với luật T3 của BOOT10K-01 ("chỉ các nhãn đổi dùng 10 000 lần"). Lý do: lượt đọc phản biện yêu cầu, báo
    đồng nhất thì chính xác hơn và tránh trông như chọn lọc.
  - Ghi thêm vào README của BOOT10K-01.
- **R2 (Q-B).** Khoảng phân vị vẫn là khoảng chính (đã ghi trước từ đầu); BCa là độ nhạy.
  - Báo số nhãn đổi theo thước đo.
  - Nhãn của một câu ở tóm tắt hay kết luận đổi dưới BCa → câu đó nêu điều này.
  - Ở VAL4, nếu trung vị độ lệch âm ở ≥ 2/3 phép so và trung vị |độ lệch| ≥ 0.1 điểm → §4.5 nêu độ lệch và số nhãn VAL4 đổi
    dưới BCa.
- **R3 (Q-C).** Nhãn của I(i, j) theo cùng luật δ = 0.3:
  - "trùng thông tin phát hiện được" nếu I ≤ −0.3 và CI95 không chứa 0;
  - "bổ trợ phát hiện được" nếu I ≥ +0.3 và CI95 không chứa 0;
  - "tương đương 0" nếu CI90 ⊂ (−0.3, 0.3);
  - còn lại "chưa kết luận".
  BH trên 21 cặp mỗi thước đo (p hai phía từ bootstrap). Bài thêm một ma trận 7 × 7 (hình hoặc bảng phụ lục) và một câu ở §5.4.
- **R4 (Q-D).** Quyết trước khi có khoảng lồng 10 000 lần: phần mức thành phần của bài (Bảng 2 và Bảng 3 cột ngoài fold,
  Shapley, Hình 2–4, ba tổng, hai tỉ số ở tóm tắt, cặp cosine, tập tốt nhất mỗi cỡ) báo bằng bộ trộn lồng hoàn toàn. Số học
  chéo thành một câu độ nhạy.
  - Câu nào ở tóm tắt hay kết luận đổi nhãn trên bản lồng thì viết theo bản lồng.
  - Phần bộ trộn (Bảng 4) và phần công thức (48 nhánh, Q1–Q4′) giữ bộ trộn học chéo, mốc là H7s học chéo. §4.3 nêu rõ vì sao:
    lồng mọi biến thể cần học lại 15 mô hình mỗi biến thể; bản lồng của Q1–Q4′ và bốn nhánh đã có, không nhãn nào đổi.
  - Cột VAL4 không đổi, vì tập giữ ra được chấm bằng mô hình học trên mọi fold.
- **R5 (Q-E).** Bảng phụ lục, chỉ mô tả.
  - Câu ở §5.1: thứ tự các biến thể theo FNMR @ FMR 1 % có giống thứ tự theo EER không.
  - Không đổi nhãn nào của bài theo thước đo này.

## 4. Dự đoán

- Q-A: như BOOT10K-01, chỉ vài nhãn sát biên đổi; giá trị giữ riêng và Shapley mọi khoảng lệch ≤ 0.1.
- Q-B: VAL4 lệch âm có hệ thống (độ lệch trung vị cỡ −0.2 đến −0.5). Vài nhãn VAL4 đổi từ "chưa kết luận" sang "tổn thất"
  dưới BCa (ứng viên: bỏ cosine T3, VAL4). M_OOF4 / M_MAV: độ lệch nhỏ (|trung vị| < 0.1), ≤ 2 nhãn đổi.
- Q-C: I(cosine LPCA, cosine ISPA) âm mạnh nhất (trùng thông tin, cỡ −3 đến −6). Phần lớn cặp còn lại âm nhỏ. Không cặp nào
  bổ trợ phát hiện được.
- Q-D: như NESTSUB-01: không nhãn giữ riêng nào đổi; tỉ số 2.84 và 0.18; nhãn bỏ tuổi trên M_OOF4 thành chưa kết luận; cặp
  cosine chưa kết luận.
- Q-E: thứ tự theo FNMR @ 1 % giống thứ tự EER ở NG; ở G có thể đảo giữa bỏ ISPA và bỏ LPCA.

## 5. Chạy

Gói Kaggle riêng tư (chỉ bảng điểm, không ảnh / giọng). Notebook Kaggle CPU dựng bằng `Experiment/REVSTAT-01/build_nb.py`,
mã `Experiment/REVSTAT-01/run.py`. Lượt ghi ở docs/RUNS.md.

11/12 (trước khi có kết quả thật): gói `flag2027-p2revstat-p` (dump của NESTSUB-01 và FUSERABL-01, cả hai chạy lại ở máy, `report.json` không đổi ngoài thời gian chạy). Thử ở máy `SMOKE=1` (300 lần rút, một tiến trình): 823 s, kiểm cột 0 lệch, lệch so với BOOT10K-01 0, tổng giữ riêng / Shapley / LOO trên M_OOF4 lồng 33.51 / 11.79 / 2.15 trùng NESTSUB-01. Số của lượt thử không dùng để đọc luật (300 lần rút).

Bảng 2 của bài (so với baseline / SOTA) không chờ lượt này: `table1.py` chấm lại mọi dòng bằng ước lượng chính thức và 10 000 lần rút seed 1 ở máy (khoảng 2 phút), ra `out/table1.json`.

## 6. Kết quả

Lượt `flag-2027-p2r-revstat` (10 000 lần rút seed 1, 10 028 s). Output: `out/revstat.json`, `out/report.txt`, log. Kiểm nối dây: cả bốn kiểm cột lệch 0; khoảng phân vị so với `boot10k.json` lệch 0.

- **R1 (Q-A): áp dụng.** Bài báo dùng 10 000 lần rút seed 1 cho mọi khoảng và nhãn, bỏ ‡ / §. Câu độ nhạy 1 000 lần (seed 0): 5 nhãn đổi (đếm của BOOT10K-01, cả năm sát biên).
- **R2 (Q-B): luật VAL4 kích hoạt.** VAL4: độ lệch trung vị −0.145, 80 % phép so lệch âm (81 / 101), trung vị |độ lệch| 0.158 → §4.5 nêu độ lệch và số nhãn VAL4 đổi dưới BCa: **23 / 101**. M_OOF4: độ lệch ≈ 0 (trung vị 0.0001, 48 % âm), 20 / 109 nhãn đổi; M_MAV: 6 / 109. Gần như mọi nhãn đổi là chuyển giữa "tương đương" / "chưa kết luận" / "tổn thất" của phép so sát biên.
  - Nhãn câu chính đổi dưới BCa: **bỏ T3 trên VAL4** (chưa kết luận → tổn thất, BCa [0.336, 1.726]); **che đông cứng T3 trên VAL4** (chưa kết luận → tổn thất) và trên M_OOF4 (tổn thất → chưa kết luận); bỏ LPCA norms trên VAL4 (chưa kết luận → tổn thất); bỏ tuổi trên M_OOF4 học chéo (tương đương → chưa kết luận). Câu nào ở tóm tắt / kết luận dựa trên các nhãn này phải nêu điều đó.
  - Nhãn mức thành phần của bản lồng không đổi dưới BCa (0 nhãn).
- **R3 (Q-C): áp dụng.** Không cặp nào bổ trợ phát hiện được; trùng thông tin mạnh nhất là LPCA | ISPA (M_OOF4 lồng −4.28 [−5.05, −3.58]), rồi LPCA | T3 (−3.18) và ISPA | T3 (−3.04). Trên M_OOF4 lồng: 10 cặp trùng thông tin theo δ = 0.3 + CI95 (9 cặp còn qua BH 5 %; LPCA | age p_BH 0.063), 4 chưa kết luận, 7 tương đương (mọi cặp có LPCA norms tương đương 0). M_MAV tương tự (11 cặp trùng thông tin). Khớp dự đoán.
- **R4 (Q-D): áp dụng.** Bản lồng M_OOF4: M đủ 21.04, chỉ điều kiện 32.83, v(N) 11.79 [10.16, 13.48], tổng giữ riêng 33.51, LOO 2.15, tỉ số 2.84 [2.56, 3.11] và 0.18 [0.10, 0.26] (học chéo 2.85 / 0.185). Nhãn đổi so với học chéo:
  - Δ_LOO ISPA M_OOF4: chưa kết luận (+0.60 [−0.01, 1.22]) → **tổn thất** (+0.73 [0.10, 1.36]);
  - Δ_LOO tuổi M_OOF4: tương đương → chưa kết luận (+0.04 [−0.13, 0.37]), như dự đoán;
  - Δ_LOO T3 M_MAV: chưa kết luận → tương đương (+0.03 [−0.30, 0.31]);
  - tập tốt nhất cỡ 3 M_OOF4: LPCA + ISPA + age → LPCA + ISPA + XALL (cả hai sát 0).
  - Cặp cosine (K3) vẫn chưa kết luận ở cả hai thước đo. Giữ riêng và Shapley mọi nhóm: thứ tự không đổi.
- **R5 (Q-E): bảng phụ lục.** Trên M_OOF4 thứ tự theo FNMR @ FMR 1 % (H7s 81.1 < chỉ cặp 82.7 < bỏ LPCA 83.3 < bỏ ISPA 84.2 < chỉ họ LPCA 85.8 < chỉ điều kiện 97.6) khác thứ tự EER ở một chỗ: bỏ ISPA tệ hơn bỏ LPCA theo FNMR @ 1 %, ngược lại theo FNMR @ 5 %. Ở G, bỏ ISPA tệ hơn bỏ LPCA (như dự đoán có thể đảo). VAL4: khoảng rất rộng (28 người), chỉ "chỉ điều kiện" tách khỏi H7s. minDCF (P_target 0.05) gần 1 với mọi hệ, ít phân biệt.

## 7. Đánh giá độ phù hợp trước khi đưa vào bài (11/12, người dùng: "đánh giá độ phù hợp rồi mới đưa vào bài")

Đối chiếu từng mục với bản thảo (bảng, hình, câu tóm tắt / kết luận) trước khi sửa. Cả năm mục hợp với bài và
được áp dụng; luật R1–R5 ghi trước khi có kết quả, nên bỏ mục nào sau khi thấy số sẽ trái §4.1 của nhóm. Phần đánh giá chỉ
quyết *đưa vào đâu* và *phải xử lí gì*.

| Mục | Hợp? | Lý do | Đưa vào | Phải xử lí |
|---|---|---|---|---|
| R1 | có | lượt đọc phản biện trừ điểm vì trộn 1 000 / 10 000 lần rút (#5, #28); không câu chính nào đổi nhãn (5 nhãn đổi đã báo theo 10 000 lần) | mọi khoảng và nhãn; bỏ ‡ / §; §4.5 viết lại | **lỗ:** SpeakingFaces (§5.8, 22 số) chưa có bản 10 000 lần (cần ổ E: và vài giờ) → giữ 1 000 lần, ghi rõ ở §4.5. J1 / J2 trên VAL4 và phần bù của bộ trộn đông cứng tính thêm ở máy (`cross_extra.py`) |
| R2 | có | trả lời #26; nhãn đổi gần hết ở VAL4, vốn chỉ để mô tả | một đoạn §4.5 + nhắc tại các câu có nhãn đổi (bỏ T3, che đông cứng T3) | không thêm cột BCa (bảng đã chật); tóm tắt / kết luận nói về ngoài fold, không nhãn nào đổi trên M_OOF4 lồng |
| R3 | có, ích nhất cho lập luận | biến "consistent with heavily overlapping streams" thành phép đo trực tiếp | hình ma trận 7 × 7 (phụ lục, hai thước đo) + một câu §5.4 | mục Limitations đang nói tương tác chỉ kiểm qua Q3 / J1 / J2 → sửa; tóm tắt giữ nguyên (luật chỉ ghi một câu §5.4) |
| R4 | có, kèm cái giá | sạch hơn về thiết kế (#6); ISPA ngoài fold thành tổn thất → câu tóm tắt "chỉ bỏ cosine của một trong hai họ" đúng trên cả hai thước đo, bỏ được câu "nằm ở biên" ở §5.2; tỉ số 2.84 / 0.18 ≈ cũ | Bảng 2–3 (cột ngoài fold), Hình 2–4, Shapley, tổng, tỉ số, tập tốt nhất, lưới 128 tập con | bài có hai mốc H7s (lồng 21.04 cho mức thành phần, học chéo 21.15 cho bộ trộn / công thức) → §4.3 nói rõ. Phần đông cứng và đoạn độ nhạy "trò chơi cũ" chỉ có bản học chéo → ghi rõ là học chéo. Mức tuyệt đối (Hình 3), tách khác / cùng giới, khoảng dyadic / theo người và lưới tính thêm ở máy (`nested_extra.py`, nối dây với `revstat.json`) |
| R5 | có, ở phụ lục | trả lời #8 | bảng phụ lục + một câu §5.1 | minDCF (P_target 0.05) ≈ 1 với mọi hệ ở mức EER 20 % → ghi là ít phân biệt; FNMR @ FMR 1 % ≈ 81 % là số thật, báo nguyên |

Không làm: không đổi nhãn nào theo BCa; không thêm câu mới vào tóm tắt.

Việc còn lại sau bước này: SpeakingFaces 10 000 lần (nếu muốn đóng hẳn #5).

### 7b. Đã đưa vào bài (11/12 tối)

- Chạy thêm ở máy, 10 000 lần rút, seed 1: `nested_extra.py` (1 345 s; nối dây với `revstat.json` lệch 0.0) và
  `cross_extra.py` (844 s). Kết quả: `out/nested_extra.json`, `out/cross_extra.json`.
- Có số 10 000 lần rồi mới sửa thêm ba chỗ so với bản nháp ở §7:
  - Bỏ ISPA trên M_OOF4 (bộ trộn lồng) là tổn thất theo bootstrap theo mặt [+0.10, +1.36]. Nhưng khoảng dyadic
    [−0.30, +1.72] và khoảng theo người [−0.25, +1.65] đều chứa 0, nên §5.2 ghi rõ điều này. Hai tổn thất LPCA / M_OOF4
    và ISPA / M_MAV vẫn loại trừ 0 dưới cả hai cách rút.
  - Đoạn bộ trộn đông cứng (học chéo, 10 000 lần): che một nhóm làm EER tăng nhiều hơn học lại ở T3 và ISPA (M_MAV),
    log-norm LPCA (cả hai thước đo) và tuổi (M_OOF4). Ở cosine LPCA trên M_MAV thì ngược lại: −0.42 [−0.75, −0.11].
    XALL / M_MAV và CCA / M_OOF4 tương đương 0; các ô khác không kết luận được.
  - Câu về bản học chéo khi bỏ ISPA: với 10 000 lần đã không kết luận được (+0.60 [−0.01, +1.22]). Việc EER bậc thang
    đổi nhãn chỉ xảy ra ở bản 1 000 lần.
- Định dạng: số điểm làm tròn về 0 in là +0.00; cận CI giữ dấu.
- PDF 19 trang (thêm phụ lục A.1–A.2); không thiếu macro hay tham chiếu, không hộp tràn.

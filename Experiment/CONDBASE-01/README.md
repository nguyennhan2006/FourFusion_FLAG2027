# CONDBASE-01: trò chơi giữ riêng / Shapley với liên minh gốc là bộ trộn chỉ có biến điều kiện

Ghi 07/12/2026, **trước khi chấm**. Người dùng 07/12: "chạy thí nghiệm liên minh gốc chỉ có biến điều kiện". Sửa điểm yếu 1 của REVIEW_2026-12-07.md cho bài P2. Phân tích cho bài, không phải cổng chọn hệ.

## 1. Vấn đề cần sửa

Trong [SUBSET-01](../SUBSET-01/README.md) / [KEEPONLY-01](../KEEPONLY-01/README.md), khi một tập con S làm một logit mất hết luồng thì cả logit đó bị bỏ, **kể cả các biến điều kiện của nó**, và v(∅) = 0 (EER 50). Hệ quả:

- Giá trị giữ riêng v({g}) và Shapley φ_g tính luôn phần thông tin của biến điều kiện (giới, tuổi) cho nhóm nào bật logit đó lên.
- Hai họ không cân: ℓ_I có 6 biến điều kiện ở cả hai protocol; ℓ_P chỉ có 4 biến ở NG (G không có).

## 2. Thiết kế (trò chơi C)

Kiến trúc bộ trộn cố định: s = ℓ_I + ℓ_P luôn có cả hai logit. Bỏ một nhóm chỉ bỏ **luồng** của nhóm (và tích luồng × điều kiện của luồng đó); biến điều kiện luôn ở lại.

- ℓ_I mất hết luồng → ℓ_I^∅: hồi quy logistic chỉ trên 6 biến điều kiện c_I (`condition_matrix`, chung hai protocol), học như `f1_fit` (C = 1, chuẩn hoá).
- ℓ_P mất hết luồng → ℓ_P^∅: ở NG, hồi quy logistic chỉ trên 4 biến `RFX_CONDITIONS` (không tích); ở G không có biến nào nên ℓ_P^∅ = 0 (hằng số trong một ô không đổi EER của ô).
- s_S^C = ℓ_I^S + ℓ_P^S, với logit rỗng thay bằng bản chỉ điều kiện. Học chéo như `system()`: trên OOF bộ trộn fold k học trên ô tiếng Anh của bốn fold còn lại; dev học trên toàn OOF tiếng Anh.
- Tập con có cả hai logit còn luồng: s_S^C trùng s_S của SUBSET-01 (theo cấu tạo). Chỉ 19 / 128 tập con đổi: 16 tập không có nhóm nào của ℓ_P (LPCA, độ dài LPCA, tuổi), 4 tập không có nhóm nào của ℓ_I (ISPA, XALL, T3, CCA, tuổi), chung tập rỗng.
- Liên minh gốc: s_∅^C = ℓ_I^∅ + ℓ_P^∅ (bộ trộn chỉ điều kiện). v_C(S) = M(s_∅^C) − M(s_S^C); Shapley φ^C cộng lại bằng M(s_∅^C) − M(s).
- Δ_keep^C(S) = M(s_S^C) − M(s), s = H7s (không đổi).
- Bỏ một nhóm (LOO) không đổi: bỏ một nhóm không bao giờ làm rỗng một logit (ℓ_P có 3 nhóm, ℓ_I có 5).

Đầu vào: điểm 128 tập con của SUBSET-01 (`out/subsets_{oof,dev}.parquet`); tập con một logit rỗng có cột = 2 · logit còn lại, nên logit còn lại = cột / 2. Chỉ học thêm hai bộ trộn (ℓ_I^∅, ℓ_P^∅).

**Khai báo đã thấy trước khi ghi luật:** mọi số của SUBSET-01 / KEEPONLY-01 (trò chơi cũ). Chưa thấy EER nào của bộ trộn chỉ điều kiện hay của trò chơi C.

## 3. Đại lượng và thống kê

- Thước đo: M_OOF4, M_MAV (khẳng định); VAL4 báo kèm, không vào luật.
- Ước lượng `official`; 1 000 lần rút theo người mặt (`boot_oof` / `boot_dev` của notebook 32, seed 0), chung mọi tổ hợp; Shapley dùng 200 lần rút đầu như SUBSET-01.
- Nhãn (δ = 0.3) như bài: tổn thất / lợi / tương đương / chưa kết luận.
- Kiểm nối dây: (a) 109 cột không đổi trùng SUBSET-01 tới 0.0; (b) cột {ISPA} / 2 trùng `cross_fit(f1_fit(·, luồng ISPA))` học lại tới 1e-9; (c) tổng φ^C = M(s_∅^C) − M(s) tới 1e-9.

## 4. Báo cáo (ghi trước)

- B1: M(s_∅^C) với CI95, tách ô g / ng (mô tả).
- B2: K1–K4 của KEEPONLY-01 đọc lại trong trò chơi C, **cùng luật §4 của KEEPONLY-01**.
- B3: ba cách nhìn mỗi nhóm trên OOF4 và M_MAV: v_C({g}), φ^C_g (CI95), LOO; tổng mỗi cột; tỉ số tổng giữ riêng / tổng Shapley và tổng LOO / tổng Shapley.
- B4: φ^C_g − φ_g (ghép cặp, CI95 200 lần rút): phần công Shapley của mỗi nhóm đến từ biến điều kiện.
- B5: thứ hạng nhóm theo φ^C so với φ (hai nhóm đầu; τ Kendall).
- B6 (mô tả): tổng φ^C riêng hai ô g và riêng hai ô ng của OOF4.

## 5. Luật đưa vào bài (ghi trước)

- R1: trò chơi C thành **trò chơi chính** của bài cho giá trị giữ riêng, Shapley và phép so ba cách nhìn (Bảng 3 dòng K1 / K2, Hình 2, cột Shapley, câu tiêu đề ở tóm tắt / đóng góp / §5.4 / kết luận). Trò chơi cũ (biến điều kiện đi theo logit) chỉ còn là một câu độ nhạy.
- R2: câu "gấp khoảng năm lần / chưa tới một phần mười" thay bằng hai tỉ số của trò chơi C, dù giá trị là bao nhiêu. Câu thứ tự "tổng giữ riêng > tổng Shapley > tổng LOO" chỉ giữ nếu đúng ở cả OOF4 và M_MAV.
- R3: nếu hai nhóm đầu theo φ^C (OOF4) khác {LPCA, ISPA}, bài nói thẳng nhóm nào.
- R4: các câu K1–K4 của bài theo nhãn của trò chơi C. K3 không đổi theo cấu tạo (cả hai logit còn luồng).
- R5: nhóm nào có φ^C_g − φ_g ≤ −0.3 với CI95 không chứa 0 thì bài nói phần công Shapley cũ của nhóm đó một phần là của biến điều kiện.

## 6. Dự đoán (ghi trước)

- M(s_∅^C) OOF4 khoảng 36 (ô g khoảng 46, ô ng khoảng 27: giới loại được khoảng nửa cặp sai ở NG); M_MAV gần như vậy.
- Tổng φ^C OOF4 khoảng 15 (cũ 28.85). Tỉ số giữ riêng / Shapley khoảng 3–4 (cũ 5.05); LOO / Shapley khoảng 0.14 (cũ 0.075), nên câu "chưa tới một phần mười" không còn đúng.
- φ^C − φ: nhóm tuổi giảm nhiều nhất (c_I có sẵn tuổi mặt / tuổi giọng), φ^C_tuổi < 1; LPCA và ISPA vẫn là hai nhóm đầu.
- K1: cả bảy nhóm vẫn tổn thất ở cả hai thước đo. K2: P vẫn tổn thất ở cả hai; I vẫn chưa kết luận trên M_MAV → K2 chưa kết luận. K3 không đổi. K4: vẫn lợi ở cả bốn.

## 7. Chạy

Máy, dự kiến dưới 10 phút: `python Experiment/CONDBASE-01/run.py` → `out/report.json`, `report.txt`.

## 8. Kết quả (07/12; 396 s ở máy; `out/report.json`, `report.txt`, `run.log`)

Ghi chú code: lượt chạy đầu bị `timeout 900` cắt sau hai phép kiểm (bootstrap 1 000 lần cho mọi cột quá chậm); sửa để Shapley dùng bộ rút 200 hàng đầu đúng như §3 (cùng các hàng của bộ 1 000), các cột K1–K4 vẫn 1 000 lần. Luật không đổi. Kiểm nối dây: (a) 0.0, (b) 0.0, (c) 1.8e-15.

- **B1:** bộ trộn chỉ điều kiện OOF4 **32.86** [31.26, 34.25], M_MAV 35.94 [34.26, 37.54], VAL4 31.40; ô g 39.29, ô ng 26.42 (H7s 21.15 / 24.79). Biến điều kiện mang thông tin cả ở ô g (tuổi), không chỉ ở ô ng (giới).
- **B2 (luật §4 của KEEPONLY-01, không đổi nhãn nào):** K1 cả bảy nhóm tổn thất ở cả hai thước đo (LPCA +1.37, ISPA +2.40, T3 +4.20, CCA +8.95, XALL +9.57, tuổi +10.37, độ dài LPCA +11.72 trên OOF4; cũ +1.20 / +2.05 / +3.41 / +8.34 / +9.02 / +10.37 / +21.95). K2 **chưa kết luận** (P +1.34 / +1.93 tổn thất; I +1.34 tổn thất trên OOF4, +0.47 [−0.22, +1.13] chưa kết luận trên M_MAV). K3 không đổi (+0.12 / −0.10, chưa kết luận). K4 lợi ở cả bốn (thêm ISPA vào LPCA −1.25 / −1.97; thêm LPCA vào ISPA −2.27 / −1.26).
- **B3 (OOF4; M_MAV trong ngoặc):** tổng giữ riêng 33.34 (33.52), cũ 145.60 (125.86); tổng Shapley 11.70 (11.15), cũ 28.85 (25.21); tổng LOO 2.17 (1.71). Tỉ số giữ riêng / Shapley **2.85** (3.01), cũ 5.05 (4.99); LOO / Shapley **0.185** (0.153), cũ 0.075 (0.068). Thứ tự giữ riêng > Shapley > LOO đúng ở cả hai thước đo.
- **B4:** φ^C OOF4: LPCA 4.23, ISPA 3.55, T3 2.39, CCA 0.72, XALL 0.50, tuổi 0.33 [−0.00, +0.58], độ dài LPCA −0.01 [−0.06, +0.06]. φ^C − φ: −2.58 … −2.82 cho sáu nhóm, −0.88 cho độ dài LPCA, mọi CI95 loại 0. Độ dài LPCA giữ riêng −0.02: toàn bộ giá trị một mình cũ (6.90) là của biến điều kiện.
- **B5:** hai nhóm đầu không đổi (LPCA, ISPA trên OOF4; ISPA, LPCA trên M_MAV), τ Kendall 1.00 ở cả hai.
- **B6:** tổng φ^C ô g 14.36 (rỗng 39.29), ô ng 9.05 (rỗng 26.42).

**Đọc theo luật §5:** R1 trò chơi C thành trò chơi chính của bài. R2 thay "khoảng năm lần / chưa tới một phần mười" bằng 2.85 (3.01) và 0.185 (0.153), tức "gần ba lần / khoảng một phần năm đến một phần sáu"; giữ câu thứ tự. R3 không cần câu (hai nhóm đầu không đổi). R4 nhãn K1–K4 không đổi, chỉ đổi số K1 / K2 / K4. R5 cả bảy nhóm: công Shapley cũ của mỗi nhóm một phần là của biến điều kiện (khoảng 17 trong 28.85 điểm của tổng cũ).

**Dự đoán:** M_∅ thấp hơn dự đoán (32.86 so với khoảng 36; ô g 39.29 so với 46: biến tuổi mang nhiều hơn tưởng); tổng φ^C 11.70 so với khoảng 15; tỉ số giữ riêng / Shapley 2.85, dưới khoảng 3–4 một chút; LOO / Shapley đúng chiều (0.185 so với dự đoán 0.14; câu "chưa tới một phần mười" không còn đúng). φ^C_tuổi < 1 đúng, nhưng tuổi **không** giảm nhiều nhất (T3 −2.82, CCA −2.77, XALL −2.76, tuổi −2.58). Hai nhóm đầu, K1–K4: đúng.

Bài P2: **đã sửa 08/12**: trò chơi C là chính, trò chơi cũ thành đoạn độ nhạy; nhãn VAL4 của LPCA đổi sang chưa kết luận nên câu tập giữ ra viết lại. Phạm vi đã sửa: §3.2 (định nghĩa v với liên minh gốc chỉ điều kiện), Bảng 3 dòng K1 / K2, Hình 2 (`fig_keep`), cột Shapley, macro `kp*` / `kv*` / `kfr*` trong `compute.py` đọc từ `CONDBASE-01/out/report.json`, câu tiêu đề ở tóm tắt / đóng góp / §5.4 / kết luận, bỏ lưu ý biến điều kiện ở §7.

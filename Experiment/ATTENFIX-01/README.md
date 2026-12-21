# ATTENFIX-01: tính lại hiệu ứng mức luồng Δ_str theo đúng định nghĩa của bài

Ghi trước khi tính, 12/12/2026. Nguồn: `plan_for paper.md` T04 (kiểm ước lượng) và T09 (suy giảm). Sửa lỗi phát hiện khi
kiểm, không phải thí nghiệm mới.

## 1. Lỗi phát hiện

Bài định nghĩa Δ_str(a) = M(z_k^a) − M(z_k) trên **luồng chính** của đầu k, tức cosine (Eq. effects, §3 "The main stream
z_k of a head k is its cosine"). `compute.py` (ATTENFIG-01) đọc `Experiment/ABL-01/head_level.csv` với
`main_stream = {"L": "logit", "I": "ca", "X": "t3_deep"}`:

- Nhánh LPCA dùng cột `logit` = logit đã trộn của notebook 20 (cosine + ImageBind-LoRA + log-norm + tuổi + điều kiện giới),
  không phải cosine LPCA (cột `t3`, đổi tên `lpca` trong notebook 32).
- `head_level.py` dùng EER bậc thang (argmin |FNR − FPR|), còn Δ_sys dùng ước lượng chính thức (ROC nội suy, EERPIN-01).
- Tám nhánh quét (A10, A11, C10–C12, IF1, IF2 và một nhánh khác) không có trong ABL-01 nên không có Δ_str.
- Tập tính tỉ số lấy từ mọi điểm của hình, kể cả đối chứng chỉ đổi seed; với định nghĩa cosine, đối chứng L01 có
  |Δ_str| = 0.30 nên sẽ lọt vào tập tỉ số.

## 2. Cách tính lại (viết trước khi tính)

- Luồng chính: LPCA = cột `t3` của `streams_rfx_oof.csv`; ISPA = `ca` của `streams_ca_oof.csv`; T3 = `t3_deep` của
  `streams_f1_oof.csv`. Thư mục nhánh tìm bằng `arm_folder()` của ISPA-FACTOR-01 (bỏ smoke); đối chứng L00 / I00 / X00 là
  `base_folders` của notebook 32.
- Đối chứng của mỗi nhánh = `ref` của nhánh trong `paper/p2_analysis/out/results.json` (cùng đối chứng với Δ_sys).
- M = M_OOF4, ước lượng chính thức (`estim.eer_w`, `official`), điểm (không bootstrap).
- Mọi nhánh của 48 nhánh quét có thư mục và cột luồng chính thì vào; nhánh thiếu ghi rõ lý do.
- **Tập tỉ số = chỉ 48 nhánh quét** có |Δ_str| ≥ 0.3; đối chứng chỉ đổi seed chỉ vẽ trên hình, không vào ρ hay tỉ số
  (ρ báo cả hai: chỉ nhánh và nhánh + đối chứng).
- Báo thêm ngưỡng 0.2 / 0.5 / 1.0 (thành phần tập đổi theo ngưỡng) và so với cách tính cũ (`logit`, bậc thang).

## 3. Luật đọc

- Bài dùng số mới (định nghĩa cosine, ước lượng chính thức, chỉ nhánh quét). `compute.py` đọc `out/stream_level.csv` thay
  `head_level.csv`; macro và `fig_atten` sinh lại.
- Nếu trung vị tỉ số có dấu ở ngưỡng 0.3 lệch quá 0.05 so với 0.13, hoặc ρ lệch quá 0.1 so với 0.54 → câu ở §6.5, thảo
  luận (4) và kết luận về "strongly attenuated" được đọc lại theo số mới; nếu trung vị ≥ 0.5 thì bỏ chữ "strongly".
- Ghi thay đổi vào `paper/p2_analysis/revision/decision_log.md`.

## 4. Dự đoán

Từ kiểm nhanh trên `head_level.csv` (bậc thang): trung vị chung giữ ≈ 0.13, LPCA ≈ 0.26 (cũ 0.36), ρ ≈ 0.59.

## 5. Kết quả (12/12, `report.txt`, `out/stream_level.csv`)

- Đủ Δ_str cho **48 / 48** nhánh quét (8 nhánh thiếu trước đây lấy lại từ file luồng có sẵn); 11 lượt ngoài quét (đối chứng
  seed, kiểm đường ống, Q3 / Q4 / Q4′) có Δ_str nhưng không vào ρ hay tỉ số.
- ρ (chỉ nhánh quét) **0.613** (cũ 0.543; kèm đối chứng 0.631).
- Trung vị tỉ số có dấu r_a theo ngưỡng |Δ_str|: 0.2 → 0.144 (n 40); **0.3 → 0.131 (n 33, |r_a| 0.143, đổi dấu 5)**;
  0.5 → 0.130 (n 26); 1.0 → 0.140 (n 19).
- Theo họ ở ngưỡng 0.3: LPCA 16 nhánh / 0.22 (cũ 0.36), ISPA 13 / 0.07, T3 4 / 0.00.
- L30: Δ_str 8.41 trên cosine (3.71 trên logit cũ); hình `fig_atten` nới trục tung để điểm này không bị khung chèn che.
- **Đọc theo luật:** trung vị lệch 0.001 (< 0.05), ρ lệch 0.07 (< 0.1) → không đọc lại câu "strongly attenuated"; bài dùng
  số mới, thêm câu độ nhạy theo ngưỡng và câu "các nhánh không phải mẫu ngẫu nhiên, trung vị không có khoảng". Bootstrap
  cho trung vị tỉ số chưa làm (DEFERRED). Ghi vào `paper/p2_analysis/revision/decision_log.md` D1.

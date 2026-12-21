# SEEDREP-01: lặp seed học cho bốn tương phản chính của bài P2

Ghi trước khi chạy, 01/12/2026 đêm. Mục G1 của docs/PLAN_PHANBIEN_P2_2026-12-01.md; người dùng duyệt chạy (D3 = có, §5e).

## 1. Câu hỏi

Khoảng tin cậy trong bài chỉ tính nhiễu do rút người, với các lượt học đã có. Câu hỏi ở đây: nếu học lại với seed khác, hiệu Δ của bốn tương phản chính dao động bao nhiêu, và kết luận của bài có giữ không?

## 2. Nhánh

Mỗi tương phản có seed A (lượt gốc đã có) và thêm hai seed B, C. Nhánh và tham chiếu của nó luôn dùng cùng seed; các họ khác giữ điểm tham chiếu như mọi nhánh (bộ trộn học lại).

| Tương phản | Thước đo chính | Seed A (có sẵn) | Seed B | Seed C |
|---|---|---|---|---|
| LPCA không người phụ | M_OOF | L30 − L00 | L30b − L01 | L30c − L02 |
| LPCA bỏ khối Whisper | M_OOF | L23 − L00 | L23b − L01 | L23c − L02 |
| LPCA với CLOOB | M_OOF | C11 − L00 | C11b − L01 | C11c − L02 |
| Q1: ISPA hạ tỉ trọng người có nhãn | M_MAV | IF2 − IF0 | IF2b − IF0b | IF2c − IF0c |

- Seed của LPCA là `SEEDS` (A = [1, 2, 3], B = [4, 5, 6], C = [7, 8, 9]); L01 có sẵn chính là L00 ở seed B.
- Seed của ISPA là `SEED_OFFSET` (A = 0, B = 5, C = 10).
- Bảng nhánh: `arms.tsv`, dựng bằng `make_arms.py`. Mười một lượt GPU mới, đẩy bằng `kaggle/clean_nb/push_abl.py --arms Experiment/SEEDREP-01/arms.tsv`.

## 3. Cách chấm

- H7s của mỗi nhánh dựng như mọi nhánh khác (`scripts/r01/dev_all_arms.py`, thêm 11 tag vào `ARMS`).
- Δ_s = EER(nhánh, seed s) − EER(tham chiếu, seed s) trên thước đo chính, ước lượng chính thức (`paper/p2_analysis/estim.py`, method "official"), bootstrap theo người mặt 1 000 lần (bộ rút của notebook 32), như `compute.py`.

## 4. Luật đọc (ghi trước)

- **R1.** SD giữa ba seed của Δ < 0.15 ở cả bốn tương phản → bài viết "training noise is small relative to the reported effects" kèm SD lớn nhất.
- **R2.** Ngược lại: với tương phản có SD ≥ 0.15, báo Δ̄ (trung bình ba seed) với khoảng gộp Δ̄ ± 1.96·√(SE²_boot(Δ̄) + SD²/3), trong đó SE_boot lấy từ bootstrap theo người của Δ̄. Kết luận "mất phát hiện được" của tương phản đó chỉ giữ nếu khoảng gộp không chứa 0 và |Δ̄| ≥ 0.3.
- Luôn báo nhãn (mất / tương đương / không kết luận) của từng seed.
- Không đổi luật sau khi thấy kết quả.

## 5. Dự đoán

L30 (Δ ≈ +1.8 ở seed A) giữ ở cả ba seed. Q1 giữ. C11 và L23 (Δ quanh 0.3–0.6, CI dyadic chạm 0) có thể dao động quanh ngưỡng 0.3.

## 6. Kết quả (01/12 22:04; `run.py`, `out/report.txt`, `out/score.json`, điểm H7s `out/oof_scores.parquet`)

- Mười một lượt mới (slug ở docs/RUNS.md); seed A lấy cột `{tag}|H7s` của `docs/he_thong/r01_dev/oof_scores.parquet`.
- Ước lượng chính thức, bootstrap người mặt 1 000 lần; nhãn từng seed theo luật của bài (mất: |Δ| ≥ 0.3 và CI95 không chứa 0).

| Tương phản | Thước đo | Seed A | Seed B | Seed C | SD | Δ̄ | Khoảng gộp |
|---|---|---|---|---|---|---|---|
| L30: LPCA không người phụ | M_OOF4 | +1.74 mất | +1.67 mất | +1.72 mất | 0.037 | +1.71 | [+0.97, +2.45] |
| L23: LPCA bỏ khối Whisper | M_OOF4 | +0.33 mất | +0.28 không kết luận | +0.27 không kết luận | 0.029 | +0.29 | [−0.03, +0.61] |
| C11: LPCA với CLOOB | M_OOF4 | +0.90 mất | +1.01 mất | +0.96 mất | 0.055 | +0.96 | [+0.34, +1.58] |
| Q1: ISPA hạ tỉ trọng người có nhãn | M_MAV | +1.03 mất | +1.07 mất | +1.05 mất | 0.017 | +1.05 | [+0.58, +1.52] |

- **Luật: R1** (SD lớn nhất 0.055 < 0.15): nhiễu học nhỏ so với các hiệu báo trong bài. Khoảng gộp ghi để tham khảo (luật R2 không áp).
- Theo từng seed: L30, C11, Q1 mất ở cả ba seed. L23 chỉ mất ở seed A; Δ ổn định quanh +0.29 nên đây là hiệu sát ngưỡng 0.3, không phải nhiễu seed. Bài phải nói L23 mất ở một trên ba seed.
- Dự đoán: L30 và Q1 giữ (đúng); C11 và L23 dao động quanh ngưỡng: đúng một nửa (L23 dao động nhãn, C11 giữ ở cả ba seed).
- Hệ quả cho bài: câu "two replicate-seed controls … suggest but do not establish" thay bằng kết quả này; CLOOB thêm "mất ở hai seed nữa", bỏ khối Whisper thêm "mất ở một trên ba seed".

# EXTV3-01: kiểm ngoài thứ hai trên MAV-Celeb v3 (English + German)

Ghi trước khi có media hay điểm, 12/12/2026 tối. Kế hoạch chung:
docs/PLAN_P2_STRENGTHEN_2026-12-12.md mục E. Nhận xét phản biện: "chưa … mở rộng tập / ngôn ngữ". Limitations của bài: "SpeakingFaces is English only, so it gives no
evidence on languages absent from training". Khuôn: [EXTSF-01](../EXTSF-01/README.md) (đường chạy, cặp thử, khẳng định
E1–E7, kiểm K1–K4) và [SFSUB-01](../SFSUB-01/README.md) (trò chơi 128 tập con).

## 1. Lý do

- Kho ngoài thứ hai, khác SpeakingFaces: người nổi tiếng châu Âu, phỏng vấn YouTube (gần miền MAV hơn), và **ngôn ngữ thứ
  hai là tiếng Đức**, không có trong người có nhãn mà đầu nào học (v4: English; MAV v1 / v2: English + Urdu / Hindi).
- Lưu ý để viết trung thực: tiếng Đức có thể có trong kho người phụ (VoxCeleb2) và trong dữ liệu pretrain của encoder. Bài sẽ
  gọi nó là "a language absent from the labelled training identities", không gọi là "unheard" theo nghĩa của FLAG.

## 2. Dữ liệu

- **Nguồn:** MAV-Celeb v3, phần `v3_train` (Google Drive id trong `kaggle/flag_extract.py` `EXT_SOURCES`, khoảng 1.6 GB, 50
  người theo ghi chú trong repo; trang chính thức ghi 58 người, 428 video, 3 812 đoạn). Bản đã tải trước có thể nằm trong
  một dataset Kaggle của dự án (EXT-01, sao lưu `flag2027-backup-external-data-mavceleb`); tìm bằng `kapi.py find` trước
  khi tải lại.
- **Luật:** **chỉ dùng để chấm**, không học, không chỉnh, không chọn gì trên v3. Không có Bengali. Phải khai báo trong bài.
  Không tìm thông tin cá nhân, không liên kết người với nguồn khác (quy ước dự án §3); tên người trong metadata (nếu có) không
  dùng ở đâu.
- **Media:** như EXTSF-01 §2: mặt cắt bằng YuNet + FLAG crop, lưu PNG; giọng 16 kHz mono. Đoạn không tìm được mặt thì bỏ.
- **Manifest:** `MANIFEST_v3.csv` theo khuôn `MANIFEST_sf.csv`; split `v3`, source `mavceleb_v3`, person `v3|<id>`, video theo
  id video của bản phát hành, ngôn ngữ `English` / `German` theo thư mục của bản phát hành.
- **Giới** (chỉ để dựng ô g): lấy từ metadata của bản phát hành nếu có; nếu không, theo đa số của ước lượng giới mặt
  (`pf` của notebook 01) trên mọi ảnh của người đó, chốt trước khi có bất kỳ điểm nào và ghi vào đây ("ghi thêm").
- **EDA trước khi dựng cặp thử** (ghi thêm vào mục này, trước khi có điểm): số người, số video và số đoạn theo ngôn ngữ,
  phân bố giới, số người có đủ cả hai ngôn ngữ.

- **Ghi thêm 12/12 23:10, trước khi có điểm (media, EDA):**
  - `kapi.py find` không thấy bản sao v3 nào trên Kaggle, nên tải lại zip `v3_train` từ Drive (1.69 GB, 44 667 file). Zip
    **không có file metadata nào** (không bảng giới, không tên): giới theo nhánh "nếu không" ở trên (đa số pf).
  - 50 người, **cả 50 có đủ English và German**. Video: English 185, German 169 (mỗi video có cả mặt và giọng). Đoạn giọng:
    English 1 422, German 1 595, đều 16 kHz, trung vị 8.7 s; đoạn dài hơn 12 s cắt lấy 12 s giữa (đúng cửa sổ notebook 02
    dùng cho file MAV-Celeb train). Khung mặt trong bản phát hành: English 19 297, German 22 353.
  - **Mặt: khác dòng "YuNet + FLAG crop, PNG" ở trên.** v3 phát hành sẵn ảnh mặt đã cắt, cùng khuôn MAV v1 / v2, và hệ dùng ảnh
    MAV v1 / v2 nguyên byte JPEG của bản phát hành (8 khung cách đều mỗi video). Cắt lại bằng YuNet sẽ làm ảnh v3 khác cách xử lí
    ảnh MAV mà hệ đã thấy (SpeakingFaces thì phát hành khung hình đầy đủ nên mới phải cắt). Nên v3 theo đúng quy tắc MAV v1 / v2:
    8 khung cách đều (linspace trên tên khung đã sắp) mỗi (người, ngôn ngữ, video), giữ nguyên byte JPEG. Kiểm: quy tắc này tái
    tạo đúng 2 791 khung, cùng thứ tự, của bộ trích cũ `kaggle/output/feats_ext_full/ext_v3_train_face_meta.csv`.
  - Kết quả: 2 791 mặt (English 1 462, German 1 329), 3 017 giọng. 357 nhóm (người, ngôn ngữ, video) trên 354 id video: 3 id
    video có mặt dưới hai người (phỏng vấn chung). Cặp dương lấy mặt từ id video khác với đoạn giọng; cặp âm không loại trường hợp
    mặt người b cùng id video với giọng người a (hiếm, ghi lại).
  - Notebook `kaggle/clean_nb/src/55_v3_media.py`, lượt `flag-2027-r01-55-v3-media`, dataset riêng tư
    `flag2027-r01-v3-p`, bản lưu `E:/FLAG2027_r01_v3/`.

## 3. Kiểm trùng người (trước khi có điểm)

- Như ISPA-FACTOR-01 §3b (`out/aux_overlap.csv`): tâm VGG-Face mỗi người v3 so với tâm của mọi người có nhãn (v4 train, MAV
  v1 / v2) và mọi người phụ mà đầu học thấy (VoxCeleb2, VoxBlink sau lọc), ngưỡng cos ≥ 0.698. Chỉ so embedding, không tra cứu
  ngoài.
- **Tập chính:** người v3 **không bị cờ**, nếu còn ≥ 25 người. Kết quả trên mọi người báo kèm làm độ nhạy.
- Nếu còn < 25 người không bị cờ: tập chính = mọi người, và bài ghi kho này **không phải kiểm ngoài sạch** (nêu số người bị
  cờ); các khẳng định đọc là "in-pool".
- **Ghi thêm 13/12 03:05, trước khi có điểm (notebook 56, `flag-2027-r01-56-v3-prep-r2`):** so với 224 người có
  nhãn: max cos (trung vị / 90 % / max) 0.44 / 0.54 / 0.61, **0 người bị cờ**; so với 21 287 người phụ: 0.64 / 0.87 / 0.94,
  **18 / 50 người bị cờ**. Max cos giữa hai người v3 khác nhau 0.643 < 0.698 (ngưỡng không cờ nhầm hai người khác nhau trong kho). **Tập
  chính = 32 người không bị cờ** (≥ 25 → kiểm ngoài sạch theo §3). Độ nhạy: ô `v3all_en` / `v3all_de` trên cả 50 người, dựng
  cùng luật §4 (hạt giống 0, fold riêng), thước đo M_V3all.

## 4. Cặp thử

- Người (tập chính) chia 5 fold theo người, phân tầng theo giới. Ô `v3_en` (giọng English), `v3_de` (giọng German); protocol
  `ng` / `g`.
- **Dương:** một đoạn giọng của người a ở ngôn ngữ L, một ảnh mặt của chính a lấy từ **video khác** (nếu id video có; nếu
  không thì đoạn khác, ghi lại).
- **Âm:** mặt của người b ≠ a cùng fold; ô g: b cùng giới với a; ô ng: b bất kỳ.
- Mỗi fold × ngôn ngữ × protocol × nhãn: tối đa 500 cặp (ít hơn nếu không đủ, ghi lại). Hạt giống 0. Danh sách cố định trước
  khi có điểm. Fold chỉ chọn mô hình fold nào chấm cặp; không bộ trộn nào học trên ô v3 (không thuộc `EN_CELLS`).
- **Ghi thêm 13/12 03:05, trước khi có điểm:** giới mỗi người = đa số pf của ảnh: 34 nam, 16 nữ, không hoà (tỉ lệ đa số
  thấp nhất 0.78; trùng luật theo trung bình pf ở 50 / 50 người). pf học lại khớp `face_pmale` (lệch lớn nhất 3.0e-8, cùng
  phía 100 %). Tập chính 32 người: mỗi fold 2 nữ và 4–5 nam. **20 000 cặp**, đủ 500 cặp ở mọi fold × ngôn ngữ × protocol ×
  nhãn (2 500 mỗi ô × protocol × nhãn, không ô nào thiếu). Mọi cặp dương lấy mặt ở video khác; 59.7 % cặp dương lấy mặt từ
  video ngôn ngữ kia. Ô g: 100 % cặp âm cùng giới. Ô ng: 48.5 % cặp âm cùng giới. Tập độ nhạy `v3all`: 20 000 cặp, không ô
  nào thiếu. File: `oof_trials_v3.csv` (40 000 hàng) trong relay `flag2027-r01-v3feats-p`, bản lưu `E:/FLAG2027_r01_v3/prep56/`.

## 5. Đường chạy (như EXTSF-01 §4)

1. Media notebook (Kaggle CPU, internet) → dataset riêng tư `flag2027-r01-v3-p` (`MANIFEST_v3.csv`, media).
2. Đặc trưng: notebook r01 01–05 với `MANIFEST_NAME=MANIFEST_v3.csv` (thêm nguồn `mavceleb_v3` vào danh sách `TEST_ONLY` như
   đã làm cho `speakingfaces`); gom bằng `relay.py`.
3. Giới (nếu cần, §2) → `oof_trials_v3.csv` (§4) → thêm vào dataset.
4. Đầu học notebook 20 / 21 / 22, chín lượt như EXTSF-01 (L00, L01, I00, I01, X00, L0x, IF3, IF0, IF2), mỗi lượt gắn thêm
   dataset v3; notebook tìm thêm `MANIFEST_v3.csv` / `oof_trials_v3.csv`.
5. Chấm ở máy bằng cell 1–2 của notebook 32 (khuôn `EXTSF-01/score.py`), thêm bốn ô v3.

- **Ghi thêm 12/12 23:35, trước khi có điểm (cách hiện thực; chạy trên Kaggle,
  máy quá tải, mọi bước nặng chạy Kaggle):**
  - Bước 1: notebook `55_v3_media` (CPU, Internet). Bước 2: notebook 01–05 sửa để nhận nguồn `mavceleb_v3` (thêm vào
    `TEST_ONLY` của 01 / 02 / 22 và `EXTRACT_SOURCES` của 05; 20 / 21 / 22 tìm thêm `MANIFEST_v3.csv`, `oof_trials_v3.csv`);
    đường chính không đổi khi không gắn manifest phụ (kiểm bằng K1).
  - Bước 3 (§2–§4): notebook `56_v3_prep` (Kaggle CPU) học lại pf như Cell 8 notebook 01, kiểm khớp `face_pmale`, chốt giới,
    kiểm trùng, dựng `oof_trials_v3.csv`; output đi vào relay `flag2027-r01-v3feats-p` cùng đặc trưng 01–05.
  - Bước 5: notebook `57_v3_score` (Kaggle CPU) chạy `Experiment/EXTV3-01/score.py` rồi `game.py` từ dataset
    `flag2027-r01-v3score-p` (mã + file kết quả cũ, dựng bằng `make_kit.py`). Ước lượng EER chính thức (như bài, EERPIN-01),
    10 000 lần rút seed 1. Kiểm nối dây trước: cùng notebook với `MODE=sf` (1 000 lần, seed 0) phải trùng
    `EERPIN-01/out/extsf_official/score.json` và `SFSUB-01/out/report.json` (sai lệch ≤ 1e-9; khác máy: xem ghi thêm 13/12 00:55).
  - Khoảng của L1 (Δ_lang) lấy từ bộ rút theo ô như mọi phép so khác (mỗi ô rút người độc lập), nên bỏ qua tương quan giữa
    hai ngôn ngữ của cùng người: khoảng rộng hơn, thận trọng.
  - K1 so với output gốc đúng như EERPIN-01 đã dùng (`…-abl-l01`, `…-ifac-if2`, …). Phát hiện phụ: từ
    05/12 output nhánh SF cũng nằm trong `E:/FLAG2027_r01_outputs`, và `IS.arm_folder()` ở máy nay chọn nhánh SF cho L01 / IF2
    (tên xếp sau); `make_kit.py` bỏ thư mục `-sf-` / `-v3-` để lấy đúng nhánh gốc.
- **Ghi thêm 13/12 00:55, trước khi có điểm v3 (kiểm nối dây lần 1 trên Kaggle):** notebook 57 ghim `scikit-learn==1.7.2`
  (bản ở máy, có Internet; numpy Kaggle 2.1.3, ở máy 2.3.5). Lượt `MODE=sf` cho K2, H_src, mọi sàn seed trừ F1s / H7s−lpca
  và 15 hệ (mọi hệ của I01 / IF0 / IF2, mọi H6s, H7s−ca) trùng EERPIN-01 ≤ 1e-9. Lệch chỉ ở các hệ có F1s học trên luồng CA
  của I00 (base / L01 / L0x / IF3 × H7s / F1s / H7s−lpca): ≤ 0.027 EER ở mức hệ, ≤ 0.031 ở CI. Nguyên nhân: điểm F1s lệch
  tới 0.17 trên các hàng của fold 5 (27 640 / 138 095 hàng) còn bốn fold kia ≤ 1e-6, tức bộ trộn F1s của fold đó chọn khác ở một điểm gần hoà
  khi đổi máy. Không phải lỗi nối dây. Vì vậy kiểm nối dây khác máy dùng dung sai 0.05 EER (`EXTV3_WIRE_TOL`, chỉ cho
  `MODE=sf`). Trò chơi so hệ đủ với `score_systems` do `score.py` cùng lượt, cùng máy ghi (≤ 1e-9). Hệ quả cho v3: mọi số v3
  và mọi mốc MAV / OOF4 đi kèm tính lại cùng lượt trên Kaggle, nên các phép so trong bảng E nhất quán. Mốc MAV / OOF4 có thể
  lệch tới khoảng 0.03 so với số của bài (tính ở máy).
  Lượt nối dây r3 (`flag-2027-r01-57-v3score-sf-r3`, 01:00): `score.py` đạt (lệch lớn nhất 0.031 ≤ 0.05,
  `wiring.json`); trò chơi: mọi nhãn đọc S1–S3, số tập dư / bù, Kendall τ 0.524 trùng SFSUB-01; mọi số lẻ ≤ 0.031, các tổng
  của bảy nhóm ≤ 0.067 (ρ_alone 2.657 [2.390, 2.916] so với [2.389, 2.914]; ρ_loo 0.413 [0.263, 0.550] so với 0.411
  [0.265, 0.559]). Lượt dừng ở phép kiểm chặt của trò chơi (tổng bảy nhóm vượt 0.05); so lại ở máy trên output đã tải:
  đạt với dung sai bảy lần cho tổng. Coi kiểm nối dây là đạt; không chạy lại.

## 6. Thước đo, bootstrap

- **M_V3** = trung bình EER của bốn ô `v3_en/ng`, `v3_en/g`, `v3_de/ng`, `v3_de/g`. Báo kèm M_V3-En, M_V3-De (hai ô mỗi ngôn
  ngữ) và từng ô (mô tả).
- Bootstrap: 10 000 lần rút người mặt, seed 1 (chính, như bài) và 10 000 lần dyadic cho các phép so §7. Biên δ = 0.3, nhãn
  như bài; sàn seed như EXTSF-01 §5.

## 7. Khẳng định được kiểm (ghi trước)

Đúng bảng E1a, E1b, E2, E3, E4, E5, E6, E7 của EXTSF-01 §6, đo trên M_V3, cùng luật đọc (tái lập / trái chiều / tương đương /
chưa kết luận) và cùng giả thuyết H_src (với Δ_V3(E4) thay Δ_SF(E4)). Thêm:
- **L1 (ngôn ngữ):** Δ_lang = M_V3-De − M_V3-En của H7s, khoảng 10 000 lần rút. CI95 trên 0 → "German costs Δ_lang points";
  chứa 0 → "not detectably different". Chỉ mô tả, không phải phép so hệ.
- **L2:** E2 và E3 đo riêng trên M_V3-De: lợi của hai cosine có còn trên ngôn ngữ không có trong người có nhãn.
- **Trò chơi (thăm dò, như SFSUB-01):** 128 tập con giữ điều kiện trên M_V3, hai tỉ số ρ_alone, ρ_loo với khoảng 10 000 lần
  rút; luật đọc của SFSUB-01 (S1–S4) áp nguyên.

## 8. Kiểm trước khi đọc

K1–K4 của EXTSF-01 §7 với "SF" đổi thành "v3" (K2: EER giọng–giọng và mặt–mặt khác video ≤ 15 % vì đoạn YouTube ngắn và ồn
hơn lab; K3: ≥ 25 người trong tập chính, ≥ 98 % hàng có đủ đặc trưng). Trượt kiểm nào thì không đọc §7.

## 9. Dự đoán

- H7s M_V3 khoảng 20–30; M_V3-De tệ hơn M_V3-En 1–4 điểm (như Urdu / Hindi trong OOF).
- E1a, E1b, E2: tái lập (khoảng 0.7). E3: tái lập (khoảng 0.5; miền YouTube gần MAV hơn SF).
- H_src: chưa kết luận. Trò chơi: ρ_alone > 1, ρ_loo < 1.
- Số người bị cờ trùng: 10–30 % của v3 (người nổi tiếng châu Âu có thể có trong VoxCeleb2).

## 10. Hệ quả cho bài

- §6.9 thêm kho thứ hai (một bảng nhỏ hoặc thêm cột vào bảng kiểm ngoài), một câu về tiếng Đức (L1, L2).
- Khẳng định nào tái lập trên cả SF và v3 → bài nói "corroborated on two external corpora"; khẳng định trái chiều ở một kho
  → nêu kho đó.
- Limitations "SpeakingFaces is English only…" sửa: có bằng chứng trên một ngôn ngữ không có trong người có nhãn, nhưng có
  thể có trong kho phụ / pretrain.
- Không chọn hay sửa hệ theo điểm v3.

## 11. Kết quả (13/12/2026)

Lượt chấm: `flag-2027-r01-57-v3score-v3` (Kaggle CPU, đẩy 09:40, xong 10:24; `score.py` 993 s, `game.py`
1 265 s). Ước lượng EER chính thức, 10 000 lần rút, seed 1. File: `out/score.json`, `out/score_report.txt`,
`out/game_report.json`, `out/game_report.txt` (bản đủ kèm `score_systems.parquet` ở `out/v3_kaggle/`, không commit).
Mọi số dưới đây và mọi mốc M_MAV / M_OOF4 đi kèm tính cùng lượt trên Kaggle (§5, ghi thêm 00:55).

### 11.1 Kiểm §8: đạt cả bốn → đọc §7

| Kiểm | Kết quả |
|---|---|
| K1 | Spearman nhỏ nhất theo nhánh: L00 / L01 / L0x / IF3 / X00 1.0000; I00 0.9991, I01 0.9990, IF0 0.9991, IF2 0.9984 (≥ 0.99). ΔH7s M_OOF4 (v3 − gốc) từ −0.027 tới +0.030 ở 7 bộ (≤ 0.3) |
| K2 | EER khác video trên v3: giọng `ecapa_btc` 12.74 %, mặt `vggface` 12.88 % (≤ 15); 2 500 cặp dương, 304 cặp âm |
| K3 | 32 người (≥ 25); 40 000 / 40 000 hàng được chấm; phủ thấp nhất `voice_ecapa_btc` 0.9997 (≥ 0.98); điểm hữu hạn 100 % |
| K4 | theo thiết kế, như EXTSF-01 §7: hàng v3 có split `v3`, kho học của notebook 20 / 22 lọc `split == "train"`, notebook 21 học trên bảng hàng dựng sẵn; nguồn `mavceleb_v3` chỉ nằm trong `TEST_ONLY` |

### 11.2 Mức tuyệt đối (EER %, tập chính 32 người)

| Hệ | M_V3 | M_V3-En | M_V3-De | en/ng | en/g | de/ng | de/g | M_V3all (50 người) |
|---|---|---|---|---|---|---|---|---|
| H7s (L00) | 25.61 [23.36, 27.97] | 22.98 [19.67, 26.09] | 28.24 [25.17, 31.67] | 18.64 | 27.32 | 23.20 | 33.28 | 26.15 [24.18, 28.05] |
| H6s (chỉ logit LPCA) | 26.29 | 23.00 | 29.58 | 19.68 | 26.32 | 24.64 | 34.52 | 26.59 |
| F1s (chỉ logit danh tính) | 27.38 | 24.44 | 30.32 | 20.12 | 28.76 | 25.44 | 35.20 | 27.95 |
| H7s − LPCA | 28.81 | 26.50 | 31.12 | 24.12 | 28.88 | 27.08 | 35.16 | 28.91 |
| H7s − ISPA | 26.77 | 24.54 | 29.00 | 20.12 | 28.96 | 24.20 | 33.80 | 26.62 |

Cùng lượt: H7s M_MAV 24.77, M_OOF4 21.18. Sàn seed trên M_V3: H7s 0.13, H6s 0.15, F1s 0.04, H7s − LPCA 0.11, H7s − ISPA
0.04. Bộ trộn chỉ điều kiện: 35.92.

### 11.3 Các phép so §7 (Δ M_V3, dương = tệ hơn)

| # | Phép so | Δ | CI95 mặt | CI95 dyad | Luật | Nhãn | Trong miền (cùng lượt) |
|---|---|---|---|---|---|---|---|
| E1a | F1s − H7s | **+1.77** | [+0.93, +2.29] | [+0.48, +2.74] | có tác động | **tái lập** | M_OOF4 +0.73, M_MAV +0.22 |
| E1b | H6s − H7s | +0.68 | [−0.20, +1.43] | [−0.77, +2.06] | chưa kết luận | chưa kết luận | M_OOF4 +1.13, M_MAV +1.79 |
| E2 | H7s − LPCA − H7s | **+3.20** | [+2.05, +3.97] | [+1.44, +4.58] | có tác động | **tái lập** | M_OOF4 +1.16, M_MAV +0.83 |
| E3 | H7s − ISPA − H7s | +1.16 | [+0.43, +1.69] | [−0.07, +2.03] | chưa kết luận (nhạy cách rút) | chưa kết luận | M_OOF4 +0.57, M_MAV +0.99 |
| E4 | H6s(IF3) − H6s(L0x) | +0.37 | [−0.49, +1.39] | [−1.19, +2.12] | chưa kết luận | chưa kết luận | M_MAV −1.47, M_OOF4 −0.03 |
| E5 | H6s(IF3) − H7s(L0x) | +0.99 | [−0.12, +2.25] | [−0.89, +3.11] | chưa kết luận | chưa kết luận | M_OOF4 +1.20, M_MAV +0.29 |
| E6 | H7s(IF3) − H7s(L0x) | +0.05 | [−0.44, +0.59] | [−0.76, +0.93] | chưa kết luận | chưa kết luận | M_MAV −0.50 |
| E7 | H7s(IF2) − H7s(IF0) | +0.65 | [+0.03, +1.13] | [−0.40, +1.41] | chưa kết luận (nhạy cách rút) | chưa kết luận | M_MAV +1.08 |

Không phép so nào trái chiều trên tập chính.

**H_src:** Δ_V3(E4) = +0.37 ≥ −0.3; Δ_MAV(E4, SOLO-01) = −1.47; hiệu +1.84, CI95 [+0.71, +3.15] không chứa 0 → **được ủng hộ**
(như trên SpeakingFaces: +2.17 [+1.25, +3.26]).

**L1 (ngôn ngữ):** Δ_lang = M_V3-De − M_V3-En = **+5.26** (28.24 so với 22.98), CI95 [+0.99, +10.18] trên 0 → theo luật ghi
trước: "German costs 5.26 points". Khoảng dyadic [−2.32, +13.54] chứa 0. Khoảng rộng vì chỉ 32 người và rút độc lập theo ô
(§5). Chỉ mô tả: cùng 32 người nhưng video khác nhau giữa hai ngôn ngữ, nên chênh lệch gồm cả khác biệt video, không riêng
ngôn ngữ.

**L2:**

| Phép so | Thước đo | Δ | CI95 mặt | CI95 dyad | Nhãn |
|---|---|---|---|---|---|
| E2 (bỏ LPCA) | M_V3-De | **+2.88** | [+1.14, +3.79] | [+0.27, +4.56] | **tái lập** |
| E2 | M_V3-En | **+3.52** | [+2.15, +4.99] | [+1.35, +6.03] | **tái lập** |
| E3 (bỏ ISPA) | M_V3-De | +0.76 | [−0.25, +1.44] | [−1.00, +2.03] | chưa kết luận |
| E3 | M_V3-En | +1.56 | [+0.61, +2.48] | [−0.02, +2.95] | chưa kết luận (nhạy cách rút) |

**Độ nhạy trên cả 50 người (M_V3all, gồm 18 người bị cờ trùng kho phụ):** E1a +1.80 tái lập; E1b +0.44 chưa kết luận; E2
+2.76 tái lập; E3 +0.47 chưa kết luận; **E4 +1.17 [+0.59, +2.02], dyad [+0.15, +2.63]: có tác động, trái chiều** (lô người
có nhãn làm H6s tệ hơn trên v3); E5 +1.52 [+0.82, +2.58] tái lập; E6 +0.59 [+0.24, +1.07], dyad [−0.00, +1.42] chưa kết
luận; E7 −0.12 chưa kết luận. Nhãn của E1a, E1b, E2, E3, E6, E7 không đổi so với tập chính; E4 và E5 đổi.

### 11.4 Trò chơi 128 tập con (thăm dò, luật S1–S4 của SFSUB-01)

| Nhóm | Riêng | Shapley | Bỏ nhóm (CI95; dyad) | Chỉ giữ nhóm (CI95; dyad) |
|---|---|---|---|---|
| G1 LPCA cosine | +8.82 | +4.63 | +3.20 [+2.05, +3.97] tệ hơn; [+1.44, +4.58] | +1.49 [+0.38, +2.32] tệ hơn; [−0.55, +3.13] |
| G2 ISPA cosine | +8.19 | +3.45 | +1.16 [+0.43, +1.69] tệ hơn; [−0.07, +2.03] | +2.12 [+1.00, +3.07] tệ hơn; [+0.15, +3.88] |
| G3 T3 cosine | +7.02 | +2.01 | −0.08 [−0.77, +0.48] chưa kết luận | +3.29 [+1.86, +4.54] tệ hơn |
| G4 XALL cosine | −0.03 | −0.05 | +0.03 [−0.31, +0.15] tương đương | +10.34 [+8.11, +12.49] tệ hơn |
| G5 CCA | +3.33 | +0.52 | −0.18 [−0.69, +0.21] chưa kết luận | +6.98 [+4.82, +8.81] tệ hơn |
| G6 tuổi | −0.99 | −0.39 | −0.05 [−0.50, +0.21] chưa kết luận | +11.30 [+9.05, +13.58] tệ hơn |
| G7 LPCA log-norm | +0.56 | +0.14 | −0.09 [−0.30, +0.20] tương đương | +9.75 [+7.70, +11.67] tệ hơn |

- Tổng: riêng 26.90, Shapley 10.31 (= lợi của hệ so với bộ trộn chỉ điều kiện), bỏ một nhóm 3.99. **ρ_alone 2.61
  [2.20, 2.99], ρ_loo 0.39 [0.16, 0.51]** (SpeakingFaces 2.66 / 0.41; M_OOF4 lồng 2.84 / 0.18).
- Chỉ giữ: họ LPCA +1.49 [+0.41, +2.34] (dyad [−0.53, +3.10]); họ danh tính +2.92 [+1.87, +3.57] (dyad [+1.14, +4.11]); hai
  cosine +0.03 [−0.77, +0.53] chưa kết luận; J2 −0.01 [−0.81, +0.48] chưa kết luận; J1 −0.38 [−0.99, +0.19] chưa kết luận.
- Thêm ISPA vào LPCA −1.46 [−2.42, −0.53] (dyad [−3.05, +0.11]); thêm LPCA vào ISPA −2.09 [−2.97, −1.35] (dyad
  [−3.63, −0.74]).
- Tương tác (21 cặp): 6 dư thừa (LPCA × ISPA −3.55 [−4.35, −2.88], ISPA × T3 −2.80, T3 × CCA −2.09, LPCA × T3 −2.04, ISPA ×
  CCA −0.80, LPCA × CCA −0.63), 1 bù nhau (LPCA × tuổi +0.62), 6 tương đương, 8 chưa kết luận.
- Kendall τ giữa thứ hạng Shapley trên M_V3 và trên M_OOF4 lồng: 0.81 (SpeakingFaces 0.52).
- **Đọc theo luật:** S1 đúng (2.61 > 1 > 0.39) → "the disagreement between the three views recurs" trên kho thứ hai. S2:
  LPCA × ISPA dư thừa. S3: hai cosine chưa kết luận (không phải tổn thất, cũng không phải lợi như trên SpeakingFaces). S4:
  chỉ đặt các miền cạnh nhau.

### 11.5 Đối chiếu dự đoán §9

| Dự đoán | Kết quả | |
|---|---|---|
| H7s M_V3 20–30 | 25.61 | đúng |
| M_V3-De tệ hơn M_V3-En 1–4 điểm | +5.26 | chiều đúng, lớn hơn dự đoán |
| E1a, E1b, E2 tái lập (≈ 0.7) | E1a, E2 tái lập; E1b chưa kết luận (+0.68, cùng chiều trong miền) | hai trên ba |
| E3 tái lập (≈ 0.5) | +1.16, CI95 mặt loại 0, dyad chứa 0 → chưa kết luận | chiều đúng, nhãn sai |
| H_src chưa kết luận | được ủng hộ | sai |
| Trò chơi: ρ_alone > 1, ρ_loo < 1 | 2.61, 0.39 | đúng |
| 10–30 % người v3 bị cờ trùng | 36 % (18 / 50) | cao hơn một chút |

### 11.6 Đọc theo §10

- **Tái lập trên cả hai kho ngoài** (SpeakingFaces và v3; "corroborated on two external corpora"): E1a (chỉ chấm bằng logit
  danh tính thì tệ hơn hệ ghép) và E2 (bỏ LPCA cosine). E2 tái lập riêng trên các ô tiếng Đức (L2).
- **Tái lập trên SpeakingFaces, chưa kết luận trên v3:** E3 (bỏ ISPA cosine; +1.16, khoảng dyadic chạm 0 ở −0.07) và E7 (Q1;
  +0.65, khoảng dyadic chứa 0). Cả hai cùng chiều với trong miền; v3 chỉ có 32 người.
- **Chưa kết luận trên cả hai kho:** E1b (hệ ghép so với chỉ logit LPCA; SpeakingFaces −0.51, v3 +0.68: ước lượng điểm
  ngược dấu nhau), E4, E5, E6.
- **H_src được ủng hộ trên cả hai kho:** lợi của lô người có nhãn cho LPCA đứng riêng trên M_MAV (−1.47) không lặp lại
  trên SpeakingFaces (+0.70) lẫn v3 (+0.37). Trên cả 50 người v3, phép so này thành "trái chiều" (+1.17).
- **Ba cách nhìn bất đồng** theo cùng kiểu trên kho thứ hai (S1); thứ hạng Shapley gần với trong miền hơn SpeakingFaces
  (τ 0.81 so với 0.52), hợp với việc v3 gần miền MAV hơn.
- **Hai cosine:** ngang hệ đủ theo ước lượng điểm (+0.03), chưa kết luận; lợi phát hiện được trên SpeakingFaces không lặp
  lại, tổn thất cũng không xuất hiện.
- **Ngôn ngữ:** hệ tệ hơn 5.26 điểm trên các ô tiếng Đức, khoảng theo người mặt trên 0, khoảng dyadic chứa 0; bài viết
  "a language absent from the labelled training identities", không viết "unheard" (§1). Limitations sửa theo §10: nay có
  bằng chứng trên một ngôn ngữ như vậy, nhưng tiếng Đức có thể có trong kho phụ và dữ liệu pretrain, chỉ 32 người, và
  36 % người của bản phát hành bị cờ trùng kho phụ (đã loại khỏi tập chính).
- Không hệ nào được chọn hay sửa theo điểm v3.

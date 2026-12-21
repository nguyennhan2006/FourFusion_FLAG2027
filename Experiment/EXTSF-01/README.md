# EXTSF-01: kiểm ngoài trên SpeakingFaces (người hoàn toàn mới, miền khác)

Ghi luật 29/11/2026 ~20:00, **trước khi dựng hay chạy bất cứ thứ gì** (smoke đầu tiên đẩy lúc 20:05). Người dùng chọn SpeakingFaces ngày 29/11, sau SOLO-01.

## 1. Lý do

Bài P2 (paper/p2_analysis/) và các thí nghiệm 28–29/11 đều đo trên cùng một họ dữ liệu:
- ô OOF của v4 và MAV v1 / v2, 196 người có nhãn;
- dev CodaBench, khoảng 17 người.

SOLO-01 (515) có một dấu hiệu đáng lo:
- Lô người có nhãn khép 83 % khoảng cách trên ô MAV.
- Trên dev, chính thay đổi đó đổi chiều: H7s(IF3) tệ hơn H7s(L0x) 0.76; H6s(IF3) tệ hơn H6s(L0x) 1.52.

Vậy cần một tập kiểm mà **không đầu học, adapter hay bộ trộn nào từng thấy người hay miền của nó**, để biết các khẳng định của P2 có đúng ngoài MAV-Celeb không.

## 2. Dữ liệu

- **Nguồn:** SpeakingFaces (Abdrakhmanova và cộng sự, *Sensors* 2021). HF `issai/Speaking_Faces` @ `eb2f822`, thư mục `image_audio/`. Giấy phép **CC BY 4.0**, người tham gia đồng ý chia sẻ.
- **Người:** 140 người (thiếu 16, 28). Đọc câu lệnh tiếng Anh trong lab, 2 phiên cách nhau ≥ 2 tuần. EDA: docs/EDA_SPEAKINGFACES_2026-11-02.md.
- **Luật:** tiếng Anh, không có Bengali. **Chỉ dùng để chấm**, không học gì trên đó. Phải khai báo trong bài.
- **Media**, rút trên Kaggle CPU bằng đọc theo đoạn (như FLAG_137 của SPKF-01). Mỗi câu lệnh lấy:
  - khung RGB giữa câu, cắt mặt bằng YuNet + FLAG crop như FLAG_69, lưu **PNG** (không mất mát);
  - wav `mic1_audio_cmd_trim`, đổi về 16 kHz mono.
  - Câu không tìm được mặt thì bỏ.
- **Manifest:** `MANIFEST_sf.csv` theo khuôn `MANIFEST_hi.csv`. Split `sf`, source `speakingfaces`, person `sf|<sub>`, video `<sub>_s<phiên>`.
- **Giới** của người lấy từ `subjects.csv` của dataset, chỉ để dựng ô g. Không dùng thông tin cá nhân nào khác, không liên kết với nguồn khác.

## 3. Cặp thử

- **Khuôn:** như `Experiment/ABL-01/make_hindi.py`.
  - 140 người chia 5 fold theo người, phân tầng theo giới (28 người mỗi fold).
  - Mỗi fold × protocol × nhãn: 1 500 cặp, tổng 30 000 cặp. Ô `sf_en`, protocol `ng` / `g`.
- **Dương:** giọng của người a, mặt của chính a ở **phiên kia** (khác ngày).
- **Âm:** mặt của người b ≠ a trong cùng fold.
  - ô g: b cùng giới với a;
  - ô ng: b bất kỳ.
- **Fold chỉ chọn mô hình fold nào chấm cặp đó.** Không mô hình fold nào thấy người SpeakingFaces. Không bộ trộn nào học trên ô `sf_en`: nó không thuộc `EN_CELLS`, nên cross_fit chỉ chấm, không học.
- Hạt giống cặp thử: 0. Danh sách cặp cố định trước khi có bất kỳ điểm nào.

## 4. Đường chạy

1. **SF-media** (Kaggle CPU, internet, `HF_TOKEN`): rút media, dựng `MANIFEST_sf.csv` và `oof_trials_sf.csv`.
   - Đóng gói thành dataset riêng tư `flag2027-r01-sf-p`. CC BY 4.0 cho phép công khai, nhưng giữ riêng tư theo mặc định.
2. **Trích đặc trưng** trên các hàng `sf` bằng notebook r01, mỗi notebook đặt `MANIFEST_NAME=MANIFEST_sf.csv`:
   - 01: vggface, imagebind, clip, farl16, age. Cần sửa: nhận `MANIFEST_NAME`, bỏ ô học bộ đoán giới người phụ khi không phải manifest đầy đủ.
   - 02: ecapa_btc, imagebind, imagebind_full, age_gender, whisper.
   - 03: sam, sam100p, sam100f, r221, rn293, ecapa1024.
   - 04: clipc5s, nạp `c5s_adapter.pt` của `flag-2027-r01-04-c5s`. Cần sửa: thêm chế độ nạp.
   - 05: imagebind_c1, `LORA_FROM=1` với `lora_c1.pt` của `flag-2027-r01-05-c1lora`.
   - Gom output vào `flag2027-r01-sf-p` bằng `relay.py`.
3. **Đầu học** notebook 20 / 21 / 22. Cần sửa: tìm thêm `MANIFEST_sf.csv` và `oof_trials_sf.csv` bên cạnh bản `_hi`. Chín lượt, mỗi lượt gắn thêm dataset SF:

   | Nhánh | Notebook | Cấu hình | Để làm gì |
   |---|---|---|---|
   | L00, L01 | 20 | đối chứng ABL-01, hai bộ seed | hệ gốc, sàn seed |
   | I00, I01 | 21 | như trên | hệ gốc, sàn seed |
   | X00 | 22 | đối chứng | họ F1s′ |
   | L0x, IF3 | 20 | như ISPA-FACTOR-01 | E4–E6 |
   | IF0, IF2 | 21 | như ISPA-FACTOR-01 | E7 |

4. **Chấm** ở máy bằng cell 1–2 của notebook 32, khung NLREG-01 (`score.py` của thí nghiệm này). Thêm ô `("sf_en", "ng")`, `("sf_en", "g")`.

## 5. Thước đo, bootstrap, sàn

- **Thước đo chính:** `M_SF` = trung bình EER của `sf_en/ng` và `sf_en/g`. Từng ô chỉ mô tả.
- Bootstrap theo người mặt và dyadic, 1 000 lần, seed 0 (`boot_table` của NLREG-01).
- Sàn seed trên M_SF:
  - phép so phía RFX dùng |L01 − L00| của đúng hệ;
  - phía ISPA dùng |I01 − I00|;
  - phép so khác hệ dùng giá trị lớn hơn của hai sàn liên quan.

## 6. Khẳng định được kiểm (ghi trước)

Δ = (hệ được thử) − (hệ tham chiếu) trên M_SF. Dương = tệ hơn. Ký hiệu hệ như SOLO-01 §3; `H7s−X` = H7s bỏ luồng X.

| # | Phép so | Kết quả trong miền (để so chiều) |
|---|---|---|
| E1a | F1s − H7s(L00) | ghép tốt hơn họ F1s′ đứng riêng (SOLO-01: +0.72 M_OOF4) |
| E1b | H6s(L00) − H7s(L00) | ghép tốt hơn họ RFX đứng riêng (+1.18 M_OOF4) |
| E2 | H7s−lpca − H7s (L00) | P2: bỏ LPCA tệ hơn ở cả ba thước đo |
| E3 | H7s−ca − H7s (L00) | P2: bỏ ISPA tệ hơn trên M_MAV |
| E4 | H6s(IF3) − H6s(L0x) | SOLO-01 S2: −1.47 M_MAV, −0.02 M_OOF4 |
| E5 | H6s(IF3) − H7s(L0x) | SOLO-01 S1: +0.29 M_MAV, +1.23 M_OOF4 |
| E6 | H7s(IF3) − H7s(L0x) | ISPA-FACTOR Q3: −0.50 M_MAV |
| E7 | H7s(IF2) − H7s(IF0) | ISPA-FACTOR Q1: +1.03 M_MAV (có tác động) |

**Luật đọc từng phép so** (`verdict()` của NLREG-01 trên M_SF, sàn §5):
- **tái lập:** có tác động, cùng dấu với kết quả trong miền;
- **trái chiều:** có tác động, ngược dấu;
- **tương đương:** không tác động (CI90 ⊂ ±0.3);
- còn lại: **chưa kết luận**.

Với E2 và E3, "dấu trong miền" là dương. E1 cũng dương.

**Giả thuyết nguồn H_src** (lợi của lô người có nhãn gắn với nguồn MAV). Được ủng hộ khi cả hai điều sau đúng:
- Δ_SF(E4) ≥ −0.3;
- Δ_SF(E4) − Δ_MAV(E4) > 0 với CI95 không chứa 0. Hiệu tính trên các lần rút bootstrap mặt độc lập của hai tập người; Δ_MAV lấy trên M_MAV từ SOLO-01.

Bị bác khi E4 trên SF là "tái lập" (Δ < 0, có tác động). Còn lại là chưa kết luận.

## 7. Kiểm trước khi đọc

- **K1, thêm SF không đổi phần học:** với mỗi nhánh, luồng OOF trên các ô cũ so với lượt gốc của nhánh đó phải có Spearman ≥ 0.99 mỗi luồng, và |Δ H7s M_OOF4| ≤ 0.3 (gồm cả chênh GPU). Lượt gốc là đối chứng ABL-01 hoặc ISPA-FACTOR-01.
- **K2, nhãn SF đúng:** EER giọng–giọng khác phiên (ecapa_btc) ≤ 10 % và EER mặt–mặt khác phiên (vggface) ≤ 10 %. Âm là khác người cùng giới.
- **K3, phủ:** ≥ 120 người; ≥ 98 % hàng SF có đủ mọi khối đặc trưng; mọi cặp `sf_en` có điểm hữu hạn ở mọi luồng.
- **K4, không rò:** đếm hàng split `sf` trong bảng cặp học của notebook 20 / 21 / 22 phải bằng 0. In ra trong log; theo thiết kế vì kho học lọc split `train`.

*Ghi thêm 29/11 20:15, trước khi có bất kỳ đặc trưng hay điểm SF nào. K4 kiểm bằng đọc code:*
- Notebook 20: bảng cặp học (`pair_table`) và hằng số giới / tuổi lọc `split == "train"` (l.206–207, 421–422); danh sách người học lấy từ split `train` (l.611).
- Notebook 21: học trên bảng hàng ghép `rows_labelled` / `rows_aux` dựng sẵn ở notebook 09, không lấy từ manifest.
- Notebook 22: hàng học lọc `split == "train"` (l.374–375).
- Chuẩn hoá đặc trưng là chuẩn L2 theo từng hàng (`unit_block`), không có thống kê nào tính trên nhiều hàng.

Hàng SF vì vậy chỉ được chấm. Sửa code liên quan:
- 01: nhận `MANIFEST_NAME`, tìm thư mục media qua `split_tables`, bỏ ô bộ đoán giới khi dùng manifest phụ.
- 04: chế độ `C5S_FROM`; `max(STEPS, 1)` trong lịch tốc độ học, không đổi gì khi `STEPS > 0`.
- 20 / 21 / 22: tìm thêm `MANIFEST_sf.csv` / `oof_trials_sf.csv`.
- 01 / 02 / 05 (ghi thêm 20:52, sau smoke, trước khi có đặc trưng thật): các encoder tuổi mặt, ImageBind giọng, ImageBind đầy đủ, tuổi / giới giọng và `imagebind_c1` vốn chỉ trích cho `btc_v4` và MAV v1 / v2; thêm nguồn `speakingfaces` (`TEST_ONLY`). Manifest chính không có nguồn này, nên lượt chính không đổi.
- 22 (ghi thêm 23:25, sau smoke X00 lỗi, trước khi có điểm SF): bảng đặc trưng `x` / `t` chỉ dựng cho nguồn có nhãn (và VoxCeleb2), nên cặp SF trỏ ra ngoài bảng. Thêm `speakingfaces` (`TEST_ONLY`) vào bốn lời gọi `feature_table`. Hàng SF nằm cuối bảng nên chỉ số hàng học không đổi; mọi trung bình / độ lệch / PCA / hồi quy logistic vẫn tính trên hàng học.
- Hàng đợi (ghi thêm 00:03 ngày 30/11): 7 nhánh GPU nằm QUEUED quá mốc log đầu + 30 phút → xoá, đẩy lại slug mới (`-r2`, X00 là `-r3`); notebook không đổi.

Trượt kiểm nào thì không đọc §6. Tìm lỗi trước.

## 8. Dự đoán (trước khi có media)

- **Mức tuyệt đối:** H7s(L00) M_SF khoảng 22–32 EER. Ô g tệ hơn ô ng khoảng 8–12. Người Kazakhstan / châu Âu đọc trong lab là miền xa với MAV (phỏng vấn YouTube, Nam Á).
- **E1a / E1b:** tái lập (xác suất khoảng 0.7).
- **E2, bỏ LPCA:** tái lập (khoảng 0.6). LPCA học trên khoảng 19 nghìn người phụ nhiều nguồn, nên nhiều khả năng tổng quát hơn.
- **E3, bỏ ISPA:** tương đương hoặc chưa kết luận (khoảng 0.6). Vai trò của ISPA gắn với ô MAV.
- **E4 / H_src:** Δ_SF(E4) ≥ −0.3; H_src được ủng hộ với xác suất khoảng 0.55.
- **E5:** tệ hơn trên SF (Δ > 0); "tái lập" theo luật với xác suất khoảng 0.5.
- **E6:** chưa kết luận hoặc trái chiều.
- **E7:** chưa kết luận (khoảng 0.6).

## 9. Hệ quả

- **Phần lớn E1–E3 tái lập:** P2 thêm mục "kiểm ngoài" và nói khẳng định thành phần đứng được ngoài MAV-Celeb.
- **H_src được ủng hộ:** P2 sửa luận điểm "dữ liệu, không phải kiến trúc" thành "tỉ trọng người có nhãn giúp trong cùng nguồn", và nêu đây là giới hạn chính.
- **Trái chiều ở E2 / E3:** P2 phải nói khẳng định đó gắn với miền.
- Không chọn hay sửa hệ theo điểm SF. SF chỉ dùng để đọc các khẳng định đã ghi ở §6.

## 10. Kết quả

Chạy 29/11 20:08 → 30/11 06:02.
- Media `flag-2027-r01-50-sf-media`.
- Trích đặc trưng 01–05, relay `flag2027-r01-sffeats-p`.
- 9 nhánh đầu (`docs/RUNS.md`): `flag-2027-r01-sf-l00-r3`, `…-l01-r2`, `…-l0x-r2`, `…-if3`, `…-i00-r3`, `…-i01-r5`, `…-if0`, `…-if2-r2`, `…-x00-r4`.
- Nhiều nhánh phải đẩy lại vì hàng đợi GPU; notebook không đổi.
- Chấm: `python Experiment/EXTSF-01/score.py` (máy, 18 phút) → `out/score_report.txt`, `out/score.json`, `out/score_systems.parquet`.

### 10.1 Kiểm §7: đạt cả ba → đọc §6

| Kiểm | Kết quả |
|---|---|
| K1 | Spearman nhỏ nhất của mọi luồng trên 90 000 cặp cũ = 1.0000 ở cả 9 nhánh; ΔH7s M_OOF4 (SF − gốc) trong ±0.003 ở 7 bộ |
| K2 | EER khác phiên trên SF: giọng `ecapa_btc` 7.23 %, mặt `vggface` 5.11 % (≤ 10) |
| K3 | 140 người; 30 000 / 30 000 cặp `sf_en`; phủ 18 khối đặc trưng = 1.0; điểm hữu hạn 100 % |
| K4 | đọc code (ghi thêm 20:15): kho học của 20 / 21 / 22 chỉ lấy `split == "train"` |

Cột "cùng lượt M_MAV" của E4 / E5 tái tạo đúng SOLO-01 (−1.47; +0.29 / +1.23 M_OOF4), nên bảng gốc được nối đúng.

### 10.2 Mức tuyệt đối (M_SF, EER %)

| Hệ | M_SF | sf/ng | sf/g | M_MAV | M_OOF4 |
|---|---|---|---|---|---|
| H7s (L00) | 28.46 | 22.84 | 34.08 | 24.79 | 21.16 |
| H6s (họ RFX) | 27.95 | 22.75 | 33.15 | 26.56 | 22.31 |
| F1s (họ F1s′) | 31.27 | 25.71 | 36.84 | 24.97 | 21.87 |
| H7s − LPCA | 32.34 | 27.85 | 36.83 | 25.58 | 22.31 |
| H7s − ISPA | 29.83 | 23.92 | 35.73 | 25.76 | 21.75 |

Sàn seed trên M_SF: H6s 0.12, F1s 0.01, H7s 0.05 (RFX 0.05, ISPA 0.03), H7s − LPCA 0.01.

### 10.3 Các phép so §6 (Δ M_SF, dương = tệ hơn)

| # | Phép so | Δ | CI95 mặt | CI95 dyad | Luật | Nhãn | Trong miền (cùng lượt) |
|---|---|---|---|---|---|---|---|
| E1a | F1s − H7s | **+2.81** | [+2.10, +3.50] | [+1.71, +3.86] | có tác động | **tái lập** | M_OOF4 +0.71 |
| E1b | H6s − H7s | −0.51 | [−1.12, +0.09] | [−1.75, +0.59] | chưa kết luận | chưa kết luận | M_OOF4 +1.15, M_MAV +1.77 |
| E2 | H7s − LPCA − H7s | **+3.88** | [+3.10, +4.66] | [+2.41, +5.12] | có tác động | **tái lập** | M_OOF4 +1.15, M_MAV +0.79 |
| E3 | H7s − ISPA − H7s | **+1.37** | [+0.76, +1.96] | [+0.32, +2.37] | có tác động | **tái lập** | M_MAV +0.98 |
| E4 | H6s(IF3) − H6s(L0x) | +0.70 | [+0.19, +1.35] | [−0.35, +1.85] | chưa kết luận (nhạy cách rút) | chưa kết luận | M_MAV −1.47 |
| E5 | H6s(IF3) − H7s(L0x) | +0.37 | [−0.27, +1.06] | [−0.91, +1.67] | chưa kết luận | chưa kết luận | M_OOF4 +1.23, M_MAV +0.29 |
| E6 | H7s(IF3) − H7s(L0x) | +0.44 | [+0.10, +0.80] | [−0.12, +1.06] | chưa kết luận (nhạy cách rút) | chưa kết luận | M_MAV −0.50 |
| E7 | H7s(IF2) − H7s(IF0) | **+0.87** | [+0.41, +1.28] | [+0.04, +1.56] | có tác động | **tái lập** | M_MAV +1.03 |

**H_src:**
- Δ_SF(E4) = +0.70, nên điều kiện Δ_SF(E4) ≥ −0.3 đúng.
- Δ_MAV(E4, SOLO-01) = −1.47. Hiệu Δ_SF − Δ_MAV = +2.17, CI95 [+1.25, +3.26], không chứa 0.
- Theo luật, H_src **được ủng hộ**: thêm lô người có nhãn vào LPCA giúp trên MAV nhưng không giúp trên SF (nghiêng về tệ hơn).

### 10.4 Đối chiếu dự đoán §8

| Dự đoán | Kết quả | |
|---|---|---|
| H7s M_SF 22–32; ô g tệ hơn ô ng 8–12 | 28.46; g − ng = 11.24 | đúng |
| E1a / E1b tái lập (≈ 0.7) | E1a tái lập; E1b chưa kết luận, nghiêng ngược chiều (−0.51) | một nửa |
| E2 tái lập (≈ 0.6) | tái lập, Δ lớn hơn trong miền | đúng |
| E3 tương đương / chưa kết luận (≈ 0.6) | tái lập (+1.37) | sai |
| E4 Δ_SF ≥ −0.3; H_src được ủng hộ (≈ 0.55) | +0.70; được ủng hộ | đúng |
| E5 Δ > 0, tái lập (≈ 0.5) | +0.37, chưa kết luận | chiều đúng, nhãn sai |
| E6 chưa kết luận hoặc trái chiều | chưa kết luận | đúng |
| E7 chưa kết luận (≈ 0.6) | tái lập (+0.87) | sai |

### 10.5 Đọc theo §9

- **Phần lớn E1–E3 tái lập** (E1a, E2, E3; không phép so nào trái chiều).
  - P2 thêm mục "kiểm ngoài miền" và nói ba khẳng định thành phần đứng được trên một tập người lạ, ngôn ngữ đọc, ghi trong phòng lab (SpeakingFaces):
    - ghép tốt hơn họ F1s′ đứng riêng;
    - LPCA cần cho hệ;
    - ISPA cần cho hệ.
  - Lợi của LPCA và của phép ghép so với F1s′ còn lớn hơn trong miền.
- **E1b không tái lập.** Trên SF, họ RFX đứng riêng (H6s 27.95) ngang hoặc hơn hệ ghép (28.46). Lợi của hệ ghép so với họ RFX (+1.15 M_OOF4, +1.77 M_MAV) chỉ thấy trong miền.
  - Mô tả, không phải phép so ghi trước: H7s − ISPA (29.83) tệ hơn H6s (27.95). Vậy với trọng số bộ trộn học trong miền, các luồng XALL / T3 làm hệ tệ đi trên SF, còn ISPA bù lại phần đó.
- **H_src được ủng hộ.**
  - P2 sửa luận điểm "dữ liệu, không phải kiến trúc" thành "tăng tỉ trọng người có nhãn trong đầu LPCA chỉ giúp trong cùng nguồn (MAV-Celeb)", và nêu đây là giới hạn chính.
  - Kèm E7 (tái lập): giảm tỉ trọng người có nhãn trong ISPA làm hệ tệ đi cả trên SF. Như vậy tỉ trọng sẵn có của ISPA (20 %) không gắn riêng với nguồn MAV; chỉ phần **thêm** vào LPCA (IF3) là gắn với nguồn.
- Không chọn hay sửa hệ theo điểm SF.

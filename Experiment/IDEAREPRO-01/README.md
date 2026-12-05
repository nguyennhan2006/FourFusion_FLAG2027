# IDEAREPRO-01: tái lập trên r01 các ý tưởng chất lượng của cuộc thi (chương trình chín ý, B1–B9)

Ghi 05/12/2026, **trước khi chạy bất kỳ nhánh nào**. Người dùng 05/12: "tổng hợp kiểm kê lại những idea chất lượng đã từng thử trong quá trình thi rồi tái lập nó gửi lên các nhánh repo ... đánh giá chúng trên bản dataset mới nhất ... làm bài báo thứ 2"; chọn repo Ban tổ chức (nhánh mới), cả B1–B9, hạn Interspeech 2027.

- Kiểm kê và lý do chọn chín ý: [docs/he_thong/KIEM_KE_Y_TUONG_2026-12-05.md](../../docs/he_thong/KIEM_KE_Y_TUONG_2026-12-05.md) §3.
- Code: nhánh nền `r01-clean` của `nguyennhan2006/FourFusion_FLAG2027`; mỗi ý một nhánh `repro/B<n>-<tên>` gồm README này, các dòng `arms.tsv` của ý đó, phần sửa code và số tổng hợp.
- Câu bài P2 cần: các ý từng qua cổng trong cuộc thi còn đứng được bao nhiêu khi đo lại trên **một** bộ dữ liệu, **một** giao thức, ở **hai** mức (luồng đứng riêng và hệ). Đây là phép thử ngoài mẫu của khẳng định S10 ("lợi ở mức thành phần không dự báo lợi ở mức hệ").

## 1. Giao thức chung (áp cho mọi ý)

- **Hệ gốc H7s:** bảng luồng đối chứng ABL-01 (L00 / I00 / X00), bộ trộn `system()` của notebook 32 (học chéo theo fold), ước lượng EER chính thức (EERPIN-01), như SUBSET-01 / FUSERABL-01. Kiểm nối dây: H7s dựng lại phải trùng cột `S1111111` của SUBSET-01 (≤ 1e-9).
- **Hai mức đo cho mỗi nhánh:**
  1. luồng đứng riêng: EER của luồng mới trên OOF4 (mô tả);
  2. hệ: luồng mới **thêm vào** H7s, hoặc **thay** luồng cùng vai trò (ghi ở từng ý), bộ trộn học lại.
- **Thước đo vào luật:** M_OOF4 và M_MAV. **Báo kèm, không vào luật:** VAL4, nửa ng / g của OOF4, ô tiếng Anh (`v4_en`, `en_ext`), SpeakingFaces (`sf_en`, so với đối chứng của EXTSF-01).
- **Nhãn** (như P2, δ = 0.3): *có hại / có lợi* khi |Δ| ≥ 0.3 và CI95 bootstrap theo người (dyadic) không chứa 0; *tương đương* khi CI90 ⊂ ±0.3; còn lại *chưa kết luận*. Δ dương = nhánh tệ hơn gốc (EER tăng).
- **Lặp seed:** nhánh học trên GPU được nhãn *có lợi* chỉ thành "ĐẠT" khi bản lặp seed khác (`SEEDS [4, 5, 6]` cho notebook 20; `SEED_OFFSET 5` cho notebook 21) cũng *có lợi* hoặc *chưa kết luận* cùng chiều. Sàn seed đã đo: 0.125 (LPCA), 0.065 (ISPA).
- **Đa so sánh:** báo cả số thô và số sau Benjamini–Hochberg trên mọi phép so vào luật của chương trình (như MULTI-01).
- **Dữ liệu:** mọi nhánh GPU chạy với `--extra-ds ngnnguynchn/flag2027-r01-sf-p,ngnnguynchn/flag2027-r01-sffeats-p` để chấm luôn SpeakingFaces (EXTSF-01 đã kiểm: thêm SF không đổi luồng cũ, Spearman 1.0000).
- **Kết quả gom chung:** bảng 9 ý × {ý trong cuộc thi: số, cổng; r01 luồng; r01 hệ; SF} cho bài P2.

## 2. Luật từng ý

### B1. Đầu đối chiếu CC theo công thức Track 3 (T3RECIPE-02 CC5, EN-CC-01)

- **Tái lập:** công thức `t3r.SUB21A` viết bằng khoá của notebook 21. Bảng đối chiếu (khoá: SUB21A → notebook 21): dim 512 → `DIM` 512; dropout mặt .70 / giọng .40 → `FACE_DROPOUT` / `VOICE_DROPOUT`; margin .1, scale 30 → `MARGIN`, `SCALE`; w_con .5 → `W_CON`; temp .2 cố định → `TEMP_START = TEMP_END = 0.2`; w_proto .6 → `W_PROTO`; w_sg .5 → `W_SAME_GENDER`; 40 epoch → `EPOCHS 40`; 32 người mỗi lô → `IDS_PER_BATCH 32`; 32 người phụ mỗi bước → `AUX_IDS 32`; aux_weight 1 → `AUX_WEIGHT`; lr 3e-4, wd 1e-4, clip 5 → như gốc; 5 seed → `N_SEEDS 5`.
  - Khác còn lại (khai báo, không sửa): tập người chính là người có nhãn của r01 (không phải v4 + `ext_pool` của SAFE-04); `MAV_CAP` 150; kho phụ đã lọc theo luật LIDSTRICT. Không trùng từng byte với CC5: tái lập **công thức**, không tái lập lượt chạy.
- **Nhánh:**
  - `R1a`: công thức SUB21A, khối gốc của CC5: mặt `["farl16", "clip"]`, giọng `["sam100p", "sam100f"]`.
  - `R1b`: công thức SUB21A trên khối của ISPA: mặt `["farl16", "clipc5s"]`, giọng CAT4 (mặc định). Tách "công thức" khỏi "khối".
- **Phép so vào luật:**
  - Q1 (thêm): H7s + `cc` (R1a) so với H7s.
  - Q2 (thay): H7s với `cc` (R1a) thay `ca` so với H7s.
- **Mô tả:** EER đứng riêng `cc` (R1a, R1b) so với `ca`; R1b − R1a ở mức hệ; ô tiếng Anh (lợi English −4.65 của EN-CC-01 chỉ có trên CB).
- **Dự đoán:** Q1 tương đương hoặc chưa kết luận (|Δ| < 0.3; luồng bị hấp thụ, vì ISPA là hậu duệ của đầu CC); Q2 có hại ở M_MAV (ISPA hơn đầu CC +0.87 ở CLEANTUNE-01); đứng riêng `cc` kém `ca` ≥ 0.5.

### B2. Adapter mặt B3 (FACELORA-03)

- **Tái lập:** học adapter B3 trên kho r01 bằng notebook 04 (cấu hình B3 của FACELORA-03; bảng đối chiếu khoá **ghi thêm vào đây trước khi đẩy**), trích khối `clipb3` cho mọi ảnh của r01 và SpeakingFaces.
- **Nhánh:** `R2L` = L00 với `clipb3` thay `clipc5s`; `R2I` = I00 với `clipb3` thay `clipc5s`.
- **Phép so vào luật:** Q1: H7s dựng từ (R2L, R2I, X00) so với H7s.
- **Mô tả:** EER đứng riêng của luồng LPCA (R2L so với L00) và luồng ISPA (R2I so với I00).
- **Dự đoán:** tương đương (FACELORA-05: C5 − B3 +0.22; FACELORA-02 / 06: adapter mặt tốt hơn đứng riêng không thêm gì sau ghép).
- **Ghi thêm 05/12 15:00, trước khi đẩy (bảng đối chiếu khoá):** B3 của FACELORA-03 và C5 của FACELORA-05 cùng một bộ dựng
  (`kaggle/build_facelora3_notebook.py`; C5 chỉ thay `blocks` 18–23 → 12–23 và thêm LoRA vào lớp chú ý), cùng đích giọng
  `[sam100p | sam100f]`, cùng batch 16 VoxCeleb2 + 16 VoxBlink cân giới, τ 0.05, số hạng cùng giới 0.5, 4 600 bước, LoRA r16 / α32,
  lr 1e-4 / 1e-3, wd 1e-2, warm-up 200, seed 0. Notebook 04 là công thức C5s, nên B3 = notebook 04 với
  `ABL = {"BLOCKS": [18, 19, 20, 21, 22, 23], "LORA_ATTN": false, "FEAT_NAME": "clipb3"}` (khoá `LORA_ATTN`, `FEAT_NAME` và
  phần đọc `ABL` thêm 05/12; không đặt thì notebook 04 chạy y như cũ, kể cả tên file ra). Khác FACELORA-03 chỉ ở dữ liệu (kho r01).
  Bước: (1) học + trích `clipb3` cho mọi ảnh r01 (GPU, ≈ 3–5 h); (2) trích `clipb3` cho ảnh SpeakingFaces bằng adapter đã học
  (`C5S_FROM=1`, `MANIFEST_NAME=MANIFEST_sf.csv`, như EXTSF-01); (3) relay riêng tư `flag2027-r01-adaptb3-p`; (4) `R2L` =
  notebook 20 với `FACE_BLOCKS ["clip", "imagebind", "clipb3"]`, `R2I` = notebook 21 với `FACE_BLOCKS ["farl16", "clipb3"]`.

### B3. Ghép nhiều đầu khác khối (NOCS-01 N54)

- **Điều kiện chạy:** B1 và B2 đã xong.
- **Nhánh:** `R3a` = công thức SUB21A với mặt `["farl16", "clipb3"]`, giọng `["sam100p", "sam100f"]` (vai trò đầu B3 của N54).
- **Phép so vào luật:** Q1: H7s + `cc`(R1a) + `cc`(R1b) + `cc`(R3a) so với H7s + `cc`(R1a).
- **Dự đoán:** tương đương (S9: thêm bộ dự đoán cùng loại đã bão hoà).

### B4. Người phụ Nam Á vào tập người chính (DSEL-02 SAM)

- **Chọn người:** 305 người VoxCeleb2 nhóm SA của `Experiment/DSEL-01/vox2_groups.json` (nhóm theo ngôn ngữ nói của chính họ qua LID: hi, te, ta, ur…; không liên kết nguồn ngoài), giao với kho phụ r01 sau lọc. **Đối chứng:** cùng số người VoxCeleb2 ngoài nhóm SA, chọn ngẫu nhiên với seed 4100, cân giới như nhóm SA. Hai danh sách ghi ra `lists/` trước khi đẩy.
- **Code:** khoá mới `AUX_PROMOTE` của notebook 21 (danh sách `"<nguồn>|<id>"` chuyển từ kho phụ sang tập người chính, giới lấy từ meta của nguồn). Mặc định rỗng: đường gốc không đổi; kiểm bằng nhánh rỗng trùng I00.
- **Nhánh:** `R4a` = I00 + 305 người SA; `R4c` = I00 + đối chứng ngẫu nhiên.
- **Phép so vào luật (ISPA trong H7s thay bằng nhánh):** Q1: R4a so với H7s; Q2: R4a so với R4c.
- **Ghi thêm 05/12 ≈ 13:55, trước khi chạy:** `make_arms.py` cho **198** người SA còn trong kho phụ r01 (DSEL-02 có 305; phần còn lại đã bị luật lọc Bengali siết loại hoặc không có trong r01), đối chứng 198 người (M 105, F 93, như nhóm SA); danh sách ở `lists/b4_sa.json`, `lists/b4_ctrl.json`. Kiểm "nhánh rỗng trùng I00" thay bằng kiểm cấu trúc: mọi dòng mới nằm dưới `if AUX_PROMOTE:`, nên không đặt khoá thì đường gốc không đổi; không tốn lượt GPU.
- **Dự đoán:** Q1 chưa kết luận; Q2 tương đương (S4 / S12: đa dạng và số người quan trọng hơn "đúng quần thể"; DSEL-01: chỉ người Nam Á −1.90).

### B5. Bộ trộn phi tuyến (FUSENET-01 AVG)

- **Tái lập:** bốn mạng của `Experiment/FUSENET-01/run.py` (MLP, mạng phần dư, mạng cổng, mạng tự chú ý) học trên mười luồng + điều kiện của H7s, cùng fold học chéo với `system()`; `AVG` = trung bình logit của H7s và bốn mạng. Chạy Kaggle CPU (vượt 15 phút ở máy).
- **Nhánh:** `N1`…`N4` từng mạng thay bộ trộn; `AVG`.
- **Phép so vào luật:** AVG so với H7s.
- **Mô tả:** từng mạng so với H7s.
- **Dự đoán:** AVG tương đương hoặc chưa kết luận; không mạng nào *có lợi* (FUSENET-01: không mạng nào hơn bộ trộn tuyến tính; FUSERABL-01: phần tích và điều kiện đã không cần).

### B6. Encoder gắn kết mặt–giọng B2 (FVBIND-01)

- **Tái lập:** học lại B2 (`Experiment/FVBIND-01/fvbind.py`) trên người có nhãn + kho phụ r01, theo fold (người giữ ra không vào học); trích khối giọng `fvb` cho r01 và SpeakingFaces. Bảng đối chiếu khoá **ghi thêm trước khi đẩy**.
- **Nhánh:** `R6s` = luồng cos `fvb` đứng riêng; `R6L` = L00 với `fvb` thêm vào khối giọng.
- **Phép so vào luật:** Q1: H7s dựng từ (R6L, I00, X00) so với H7s.
- **Mô tả (cổng 1 cũ):** EER đứng riêng `fvb` so với ImageBind đông cứng và LoRA C1.
- **Dự đoán:** đứng riêng tốt hơn ImageBind đông cứng ≥ 0.5; Q1 tương đương.

### B7. Cross-encoder trên token (XENC-01)

- **Kiểm khả thi trước (ghi kết quả vào đây trước khi dựng):** r01 có đặc trưng mức token chưa. Nếu phải trích lại và ước > 10 giờ GPU, B7 **đóng vì không khả thi trên r01**, không chạy. Nếu khả thi: hai nhánh tốt nhất của XENC-01 (theo EER đứng riêng v4 g cũ), luồng thêm vào H7s.
- **Kiểm khả thi (05/12 ≈ 14:05, trước khi dựng):** r01 chỉ có đặc trưng đã pool; XENC-01 cần token (patch tầng áp chót của CLIP-L C5, pool 4 × 4 + CLS; 16 token thời gian của `sam100f`) trích từ media trong notebook. Ước trích lại cho 153 174 ảnh và khoảng 157 nghìn giọng của r01: 2–4 giờ GPU (< 10) → **khả thi**; học 2 nhánh × 5 fold × 20 nghìn bước thêm khoảng 8–10 giờ GPU. Hai nhánh chọn theo EER đứng riêng v4 g cũ, ghi vào đây trước khi đẩy.
- **Dự đoán (nếu chạy):** đứng riêng kém LPCA; hệ tương đương.

### B8. Lô âm khó theo láng giềng trong LPCA (HARDNEG-RFS)

- **Code:** khoá mới `HARD_NEG` của notebook 20 (tỉ lệ người trong lô lấy theo láng giềng gần nhất của tâm mặt, làm mới mỗi epoch; 0 = tắt, đường gốc không đổi). Giá trị theo HARDNEG-RFS `h05` (0.5).
- **Ghi thêm 05/12 ≈ 13:55, trước khi chạy:** theo đúng HARDNEG-RFS, tâm mặt **cố định** (trung bình 8 hàng mặt đầu trong bảng cặp của người, trên đặc trưng thô của mọi khối mặt LPCA), không làm mới mỗi epoch; mỗi bước, với xác suất `HARD_NEG`, neo một người ngẫu nhiên, lấy `HARD_K` = 2 048 người có tâm gần nhất, bốc lô 512 người trong số đó.
- **Nhánh:** `R8a` (seed gốc), `R8b` (`SEEDS [4, 5, 6]`).
- **Phép so vào luật:** Q1: H7s dựng từ (R8a, I00, X00) so với H7s; lặp: R8b so với H7s dựng từ L01.
- **Dự đoán:** tương đương (E2; HARDNEG-RFS: phần lô láng giềng riêng chỉ +0.17).

### B9. Chưng cất câu nói ngắn (UTTSTAB-01)

- **Kiểm khả thi trước:** cần đặc trưng giọng của đoạn cắt 3 s. Nếu phải trích lại và ước > 10 giờ GPU, B9 **đóng vì không khả thi**. Nếu khả thi: khoá `UTT_W` (chép từ `t3r.py`) trong notebook 21, λ = 0.3 cố định trước.
- **Kiểm khả thi (05/12 ≈ 14:05, trước khi dựng):** bộ đệm 3 s của UTTSTAB-01 (`duongphihoang/flag2027-audio-cache-p`) thuộc kho người cũ, không khớp r01. Cắt 3 s giữa clip từ wav của `flag2027-1354-traindev-p` và trích `sam100p` / `sam100f` trong notebook: khoảng 1–2 giờ GPU (< 10) → **khả thi**. Hai kiểm của UTTSTAB-01 (cos đường trích ≥ 0.999; cos đoạn–chính clip hơn đoạn–clip khác ≥ 0.3) giữ nguyên.
- **Ghi thêm 05/12 15:05, trước khi dựng nhánh và trước mọi kết quả B9: kiểu thầy là "video", không cắt 3 s.** Ở UTTSTAB-01 nhánh
  thầy đoạn cắt (Vc) ≈ 0, tín hiệu duy nhất là thầy video (Vv3 +0.11 4/5; Vv10 +0.16 5/5). Hàng phụ r01 có sẵn cột `video`, nên thầy
  video chỉ cần đặc trưng đã có (bỏ 1–2 h GPU trích đoạn cắt; hai kiểm đường trích của đoạn cắt không còn áp dụng). Cài đặt: khoá
  `UTT_W`, `UTT_PEERS` trong notebook 21; với mỗi hàng phụ trong lô, cộng `UTT_W` × (1 − cos) giữa vector giọng (đầu chiếu) của
  hàng và trung bình vector giọng không gradient, không dropout của tối đa 8 đoạn giọng khác cùng (người, video) (như `peers`
  của UTTSTAB-01, K = 8); chỉ hàng phụ, như `t3r._utt_loss`. λ = 0.3 như đã ghi. Nhánh `R9a` = I00 + `UTT_W 0.3`
  (5 seed); lặp `R9b` = I01 + `UTT_W 0.3` (`SEED_OFFSET 5`) chỉ chạy nếu R9a *có lợi*.
- **Phép so vào luật:** H7s với ISPA thay bằng nhánh so với H7s; mô tả thêm EER trên cặp có clip ngắn (≤ 4 s).
- **Dự đoán:** tương đương (UTTSTAB-01: +0.16).

## 3. Thứ tự chạy

1. B1 (khoá có sẵn, chỉ GPU) và B5 (CPU).
2. B4, B8 (khoá mới nhỏ).
3. B2 (adapter ≈ 8 giờ GPU), rồi B3.
4. B6; kiểm khả thi B7, B9.

**Trạng thái 05/12 15:05:** B5 xong (§4). B1 (R1a-r2, R1b), B4 (R4a-r2, R4c-r2), B8 (R8a-r2; R8b xong) đang chạy / xếp hàng GPU.
B2: khoá notebook 04 xong, smoke chờ. B9: khoá notebook 21 xong (thầy video), smoke đang chạy. **Còn phải dựng (phiên sau):**
B6 (chuyển `Experiment/FVBIND-01/fvbind.py` + `fvb_extract.py` thành notebook học theo fold trên r01; ghi bảng khoá trước khi
đẩy), B7 (notebook trích token + học hai nhánh XENC-01; chọn hai nhánh theo EER v4 g cũ, ghi trước khi đẩy), B3 (sau khi có B1, B2).
Chấm: `score.py b1 | b2 | b4 | b8 | b9` khi output về (`sync_outputs.py`).

## 4. Kết quả

Dấu: Δ = EER nhánh − EER gốc; **âm là tốt hơn**. Gốc H7s (kiểm với SUBSET-01 `S1111111`: 0.0): OOF4 21.15, M_MAV 24.79,
VAL4 20.08 (OOF4 ng 17.37, g 24.93; v4_en 18.55; en_ext 23.76).

### B5 (05/12 14:32): chưa kết luận, không mạng nào có lợi → đúng dự đoán

| Nhánh | OOF4 Δ [CI95] | M_MAV Δ [CI95] | VAL4 Δ | ô ng | ô g | v4_en | en_ext | Nhãn |
|---|---|---|---|---|---|---|---|---|
| **AVG (luật)** | −0.17 [−0.62, +0.23] | −0.34 [−0.73, +0.21] | −0.50 | −0.23 | −0.12 | +0.12 | −0.47 | chưa kết luận |
| MLP | −0.18 [−0.67, +0.33] | −0.10 [−0.65, +0.54] | +0.32 | −0.15 | −0.21 | +0.04 | −0.39 | chưa kết luận |
| Mạng phần dư | +0.06 [−0.49, +0.64] | +0.09 [−0.53, +0.83] | +0.45 | +0.07 | +0.06 | +0.32 | −0.19 | chưa kết luận |
| Mạng cổng | +0.28 [−0.31, +0.75] | −0.03 [−0.55, +0.42] | −0.08 | +0.23 | +0.33 | +0.66 | −0.10 | chưa kết luận |
| Mạng tự chú ý | +0.19 [−0.34, +0.70] | −0.18 [−0.66, +0.30] | +0.13 | −0.13 | +0.51 | +0.60 | −0.21 | chưa kết luận |

- Không nhánh nào *có lợi* hay *có hại*; CI90 của AVG ([−0.56, +0.15] ở OOF4, [−0.66, +0.10] ở M_MAV) chưa nằm gọn trong ±0.3
  nên cũng chưa *tương đương*. Mạng đứng riêng (thay bộ trộn) không hơn bộ trộn tuyến tính; trung bình logit AVG nghiêng về phía
  tốt nhưng trong nhiễu. Khớp FUSENET-01 (lợi của AVG ở cuộc thi +0.47…+0.65 ô g, CI95 chứa 0) và FUSERABL-01.
- Không cần bản lặp seed (§1: chỉ cần khi nhãn là *có lợi*).
- **Lệch so với luật (ghi để minh bạch):** §2 B5 ghi chạy Kaggle CPU; thực tế chạy ở máy (19 phút, quá luật 15 phút của
  CLAUDE.md §5), cùng công thức. Lượt đầu chết ở bước tính số (lỗi `axis` trong `stats()`) trước khi in kết quả nào; lượt hai
  chạy lại y nguyên. Điểm bốn mạng: `out/b5_scores.npz`; bảng đủ: `out/b5.json`.

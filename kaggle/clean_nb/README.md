# kaggle/clean_nb: chuỗi notebook sạch (bộ dữ liệu r01, từ 26/11/2026)

Tạo 29/11/2026. Đây là **code sống** của dự án. Mọi bảng trong bài và mọi thí nghiệm phân tích từ 26/11 chạy bằng các notebook ở đây.

- Đầu vào: dữ liệu gốc thống nhất `ngnnguynchn/flag2027-1354-traindev-p`, gồm 196 người có nhãn và người phụ VoxCeleb2 / VoxBlink đã lọc giọng Bengali theo người.
- Code sản xuất cũ (các zip đã nộp tới 18/11) nằm ở `Experiment/` và `kaggle/build_*.py`; không sửa ở đó.
- Vị trí của chuỗi này giữa các lớp code: [`docs/he_thong/DANH_GIA_CODE_2026-11-29.md`](../../docs/he_thong/DANH_GIA_CODE_2026-11-29.md) §1.

## 1. Cách làm việc

```text
src/NN_ten.py  --(make_nb.py)-->  NN_ten.ipynb  --(kapi.py push / push_waves.sh / push_abl.py)-->  Kaggle
                                                                                         |
E:/FLAG2027_r01_outputs/<owner>__<slug>/  <--(sync_outputs.py)--  output của lượt chạy  <-+
dataset riêng tư flag2027-r01-<stage>-p   <--(relay.py)---------  output để notebook sau đọc
```

1. **Chỉ sửa `src/*.py`**, không sửa `.ipynb`. File nguồn viết theo dạng "percent":
   - `# %% [markdown]`: bắt đầu ô chữ; mỗi dòng sau đó bắt đầu bằng `# `.
   - `# %%`: bắt đầu ô code.
2. **Dựng notebook:**
   - `python kaggle/clean_nb/make_nb.py`: dựng tất cả.
   - `python kaggle/clean_nb/make_nb.py 36_`: chỉ dựng các nguồn bắt đầu bằng `36_`.

   `make_nb.py` kiểm ba điều, sai thì dừng:
   - mọi ô code biên dịch được;
   - dòng đầu mỗi ô là `print("[cell] …", flush=True)`;
   - ô đầu có thêm dòng `[boot]`.
3. **Notebook dựng từ notebook khác.** Các `build_*.py` chép cell của notebook 34 (hoặc 32, 36), thay phần riêng, rồi ghi ra `src/`. Sau khi sửa phần dùng chung trong notebook 34, phải chạy lại đúng builder.
   - `build_35_36.py` → 35, 36;
   - `build_37.py` → 37;
   - `build_38.py` → 38;
   - `build_42.py` → 42;
   - `build_43.py` → 43;
   - `build_44.py` → 44.

   Các file `src/_*.py` là phần riêng mà builder chèn vào.
4. **Đẩy lên Kaggle.** Luôn chạy thử CPU trước (`--smoke 'SMOKE=1'`), rồi mới chạy lượt thật. Luật chung: CLAUDE.md §5 và [`docs/KAGGLE_API_RULES.md`](../../docs/KAGGLE_API_RULES.md). Ba cách:
   - `python kaggle/kapi.py push kaggle/clean_nb/<nb>.ipynb --account <a> --slug <s> [--gpu] [--internet] --datasets …`: một notebook;
   - `bash kaggle/clean_nb/push_waves.sh <đợt>`: các đợt 1–4 của REPRO-01;
   - `python kaggle/clean_nb/push_abl.py --arms Experiment/<ID>/arms.tsv …`: các nhánh ablation, mỗi nhánh một notebook (env `ABL`, `ABL_TAG`).
5. **Lấy output về.**
   - `python kaggle/clean_nb/sync_outputs.py` tải output của các lượt đã COMPLETE vào `E:/FLAG2027_r01_outputs/`.
   - Notebook sau cần đọc output của notebook trước: `python kaggle/clean_nb/relay.py <stage> --kernels … --create|--version flag2027-r01-<stage>-p` gom output vào một dataset riêng tư chung cho group `chonnhan-acc`. Lý do: output của notebook private không đọc chéo tài khoản được.
6. **Ghi lại.** Lượt chạy ghi vào [`docs/RUNS.md`](../../docs/RUNS.md). Dataset mới ghi vào [`docs/DATASETS.md`](../../docs/DATASETS.md) (mục r01). Kết quả ghi vào README của thí nghiệm và nhật ký.

## 2. Notebook nào làm gì

| Notebook | Nội dung | Thí nghiệm | Nhật ký |
|---|---|---|---|
| 00 | Mẫu trình bày (code tường minh, văn xuôi ngắn trước mỗi ô) | | |
| 01–03 | Trích đặc trưng mặt; giọng nhóm A; giọng nhóm B (WeSpeaker) | REPRO-01 đợt 1 | (483) |
| 04, 05 | Bộ chỉnh mặt C5s; LoRA giọng C1 (bản đã sửa lỗi khoá) | REPRO-01 đợt 3 | (483) |
| 06 | Đặc trưng nhận dạng cho bộ chiếu tiếng Anh (dòng 9) | REPRO-01 | (483) |
| 09 | Fold, cặp thử ngoài fold, bảng hàng ghép | REPRO-01 | (483) |
| 10–14 | Dòng 1–5 của bảng so sánh: baseline Ban tổ chức, FOP, ImageBind zero-shot, hai bản cho dòng 4 (XM-ALIGN; đối chiếu chéo phương thức của Chen và cộng sự), ImageBind-LoRA | REPRO-01 | (483) |
| 20 | Bộ chiếu cặp RFX (LPCA), dòng 6 "IC-Fusion nhẹ". Cũng là notebook chạy các nhánh ABL-01 / ANINFO-01 / CLOOB-01 qua env `ABL`. | REPRO-01, ABL-01 | (483), (484) |
| 21 | Đầu CA (ISPA) | REPRO-01, ABL-01 | (483), (484) |
| 22 | Hai đầu XALL và T3, cùng các điều kiện nhân khẩu học | REPRO-01, ABL-01 | (483) |
| 23 | Hệ đầy đủ, dòng 7 | REPRO-01 | (483) |
| 24, 25 | Bộ chiếu nhận dạng tiếng Anh và hệ đã nộp 13.54 (dòng 9) | REPRO-01 | (483) |
| 30 | Khung ISPA + LPCA + CAIF: phân tích thành phần và tinh chỉnh | REPRO-01 | (483) |
| 31 | Ablation ở mức hệ: 46 nhánh, Shapley, giả thuyết H1–H9 | ABL-01 | (484) |
| 32 | InfoNCE dị hướng trong LPCA, chấm mức hệ | ANINFO-01 | (491) |
| 33 | Bản đồ đặc trưng 20 encoder | FEATATLAS-01 | (487) |
| 34 | Các câu hỏi còn mở của bản đồ encoder. Là gốc của 35–37, 42, 44. | FEATATLAS-02 | (489) |
| 35 | Khớp người hay khớp phiên ghi | SESSION-01 | (495) |
| 36 | Hình dạng mặt (landmark) hiệp biến với giọng | MORPHPLS-01 | (499) |
| 37 | Thứ tự bỏ khối với bộ khớp phi tuyến | ATLAS-03 | (497) |
| 38 | Chấm CLOOB / InfoLOOB ở mức hệ | CLOOB-01 | (501) |
| 40 | Bảng tổng hợp | REPRO-01 | (483) |
| 41 | Ablation ISPA / LPCA / CAIF trên bảng validation của hệ 16.05 | CAIFABL-01 | (498) |
| 42 | Hai đầu trên một thân chung | ARCHDIV-01 | (500) |
| 43 | Kiểm soát nguồn và tuổi cho liên hệ hình dạng–giọng. Tiêu đề trong file còn chép nhầm của 36. | MORPHCTL-01 | (503) |
| 44 | Thân chung với đầu nguyên mẫu theo công thức đầu CA | ARCHDIV-02 | (504) |

Luật ghi trước và kết quả của từng thí nghiệm nằm ở `Experiment/<ID>/README.md`. Câu hỏi mà mỗi thí nghiệm trả lời được gom ở [`docs/he_thong/CAU_HOI_NGHIEN_CUU.md`](../../docs/he_thong/CAU_HOI_NGHIEN_CUU.md).

## 3. Điều cần biết trước khi sửa

- **Mỗi notebook tự chứa** để chạy được trên Kaggle. Vì vậy các hàm dùng chung bị chép tay qua nhiều file: `find_file` 28 bản, `compute_eer` 17 bản, …
  - Sửa một hàm thì phải sửa mọi bản, hoặc sửa ở notebook 34 rồi chạy lại builder.
  - Đề xuất module dùng chung: [`DANH_GIA_CODE_2026-11-29.md`](../../docs/he_thong/DANH_GIA_CODE_2026-11-29.md) §7.
- **Hai định nghĩa EER.** Notebook 41 tính trên mọi ngưỡng; các notebook khác dùng `roc_curve` mặc định. Chênh p95 khoảng 0.13 ở ô 500 cặp dương. Đừng so số tuyệt đối giữa notebook 41 và notebook khác ở mức dưới 0.3 (DANH_GIA_CODE §4a).
- **Đặc trưng người phụ** (VoxBlink: CC BY-NC-SA, cấm phân phối lại) chỉ được nằm trong bộ nhớ hoặc `/tmp` của Kaggle. Output chỉ chứa số tổng hợp.
- **Không đổi luật thí nghiệm sau khi thấy kết quả** (CLAUDE.md §4).

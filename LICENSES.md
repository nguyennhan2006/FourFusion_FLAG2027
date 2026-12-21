# Giấy phép

## Code

Code trong nhánh này do nhóm FourFusion viết và công khai để người khác xem và chạy lại kết quả. Thư viện và code của bên thứ ba được tải lúc chạy, giữ giấy phép riêng của chúng và không được chép vào đây.

## Dữ liệu

Repo không chứa dữ liệu, đặc trưng hay trọng số nào.

| Dữ liệu | Điều khoản |
|---|---|
| MAV-Celeb v4 (tập train, dev của cuộc thi) | theo điều khoản của FLAG 2027, không phân phối lại |
| MAV-Celeb v1, v2 | theo điều khoản của bản phát hành MAV-Celeb |
| VoxCeleb2 | theo điều khoản của VoxCeleb, dùng cho nghiên cứu |
| VoxBlink | CC BY-NC-SA, không phân phối lại; đặc trưng và trọng số học từ nó cũng phải giữ riêng tư |

## Mô hình học sẵn

Notebook 01–04 tự tải các mô hình dưới đây. Nhiều mô hình chỉ dành cho nghiên cứu phi thương mại, hãy đọc thẻ mô hình trước khi dùng. Dòng ghi "chưa rõ" là mô hình mà nhóm chưa xác nhận được giấy phép.

| Mô hình | Nguồn | Giấy phép | Dùng ở |
|---|---|---|---|
| VGG-Face | robots.ox.ac.uk/~albanie, `vgg_face_dag.pth` | nghiên cứu phi thương mại | 01 |
| ImageBind-huge | `PKU-Alignment/AnyRewardModel` (bản sao trên Hugging Face) | CC BY-NC-SA 4.0 | 01 |
| CLIP ViT-L/14 | `openai/clip-vit-large-patch14` | MIT | 01, 04 |
| CLIP ViT-B/16 | github.com/openai/CLIP | MIT | 01 (khung để nạp FaRL) |
| FaRL ViT-B/16 ep16 | github.com/FacePerceiver/FaRL | code MIT; trọng số học trên LAION-Face, dùng cho nghiên cứu | 01 |
| Ước tuổi ViT | `nateraw/vit-age-classifier` | chưa rõ | 01 |
| ECAPA-TDNN của Ban tổ chức | `yangwang825/ecapa-tdnn-vox2` | chưa rõ | 02 |
| Tuổi / giới wav2vec2 | `audeering/wav2vec2-large-robust-24-ft-age-gender` | CC BY-NC-SA 4.0 | 02 |
| Whisper-large-v3 | `openai/whisper-large-v3` | Apache-2.0 | 02 |
| SimAM-ResNet100, bản gốc và bản tinh chỉnh | WeSpeaker, học trên VoxBlink2 | CC BY-NC-SA | 03 |
| ResNet221, ResNet293, ECAPA1024 | WeSpeaker, học trên VoxCeleb | Apache-2.0 | 03 |

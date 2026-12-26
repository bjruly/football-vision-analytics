# Football Vision Analytics

Mục tiêu là phân tích video bóng đá chuyên nghiệp 11 người và phong trào 5, 7 người. Phase 1 cung cấp môi trường Python, kiểm tra phần cứng và kiểm thử CPU. Các bước xử lý video nằm trong [lộ trình](ROADMAP.md).

## Kiến trúc dự kiến

Video → khung hình có thời gian → YOLO11n → ByteTrack → phân tích quỹ đạo → FastAPI → React.

YOLO11n dự đoán hộp, lớp và độ tin cậy cho cầu thủ, thủ môn, trọng tài và bóng. ByteTrack nối các hộp qua nhiều khung hình thành chuỗi có ID. Tách hai bước giúp phân biệt lỗi bỏ sót bóng với lỗi đổi ID khi cầu thủ che nhau. Chỉ cân nhắc YOLO11s sau khi đo tốc độ và bộ nhớ GPU.

- `src/football_vision/` chứa mã Python. Cài editable để sửa mã mà không cần cài lại sau mỗi lần sửa.
- `tests/` dùng unittest và chạy được trên CPU.
- `datasets/metadata/` mô tả nguồn công khai và dữ liệu tự gán nhãn. Chia theo trận hoặc video gốc để các khung hình gần giống nhau không lọt sang tập đánh giá.
- `configs/models/` mô tả mô hình. `configs/experiments/` lưu cách chạy từng thử nghiệm.
- Giữ dữ liệu cục bộ trong `data/`, trọng số trong `weights/` và kết quả trong `runs/`. Không đưa các tệp này hoặc bí mật vào Git.

## Cài đặt trên Windows x64

Các lệnh bên dưới dùng chung cho CMD và PowerShell tại thư mục gốc dự án.
Nếu đã có môi trường hoạt động, chuyển thẳng tới phần kiểm tra.
Để tạo mới, dùng Python Launcher với Python 3.11 (máy phát triển dùng 3.11.9).

```bat
py -3.11 -m venv .venv
```

Chọn đúng một bản PyTorch cho môi trường mới. Phiên bản 2.6.0 dùng để
tái lập Phase 1. Chỉ chạy phép thử tensor, không nạp checkpoint.

### CPU

```bat
.\.venv\Scripts\python.exe -m pip install torch==2.6.0+cpu --index-url https://download.pytorch.org/whl/cpu
```

### NVIDIA CUDA

Ví dụ cho RTX 4050 với driver 566.07 trên máy phát triển.
Máy khác cần chọn [bản dựng PyTorch](https://pytorch.org/get-started/previous-versions/)
phù hợp với driver và thay cả hậu tố, URL và giá trị kiểm tra tương ứng.

```bat
.\.venv\Scripts\python.exe -m pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
```

### Cài dự án sau khi chọn CPU hoặc CUDA

```bat
.\.venv\Scripts\python.exe -m pip install -e .
```

## Kiểm tra

```bat
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m football_vision.hardware
```

Mặc định kiểm tra CPU và tất cả GPU CUDA khả dụng. Máy chỉ có CPU
vẫn đạt nếu phép tính đúng. Trên máy NVIDIA dùng thêm

```bat
nvidia-smi
.\.venv\Scripts\python.exe -m football_vision.hardware --require-cuda --expected-cuda 12.4
```

### Kiểm tra manifest dữ liệu (Phase 2)

```bat
.\.venv\Scripts\python.exe -m football_vision.data --manifest data\manifest.csv --data-root data --sources datasets\metadata\sources.csv
```

### Kiểm tra điều kiện chạy phát hiện (Phase 3)

```bat
.\.venv\Scripts\python.exe -m football_vision.detection --config configs\experiments\yolo11n_baseline.yaml --sources datasets\metadata\sources.csv
```

Hiện tại chưa cài `ultralytics`, chưa đo baseline và chưa fine-tune. Chỉ xem xét `YOLO11s` sau khi đã đo VRAM đỉnh và tốc độ của `YOLO11n` trên tập validation.

`--expected-cuda` đối chiếu `torch.version.cuda` của gói đã cài.
`--require-cuda` yêu cầu GPU hoạt động. Mã 0 là đạt, mã 1 là lỗi kiểm tra.
`cuda:0 tensor OK` xác nhận tổng bình phương 2 và 3 bằng 13 trên GPU đầu tiên.
Phép thử chưa đo tốc độ hay VRAM huấn luyện.

## Điều kiện bảo mật trước Phase 3

1. Rà soát lại [cảnh báo PyTorch](https://github.com/pytorch/pytorch/security/advisories)
   cho cả bản đang dùng và bản dự kiến. [GHSA-63cw-57p8-fm3p](https://github.com/pytorch/pytorch/security/advisories/GHSA-63cw-57p8-fm3p)
   ảnh hưởng tới 2.6.0 kể cả khi dùng `weights_only=True`.
2. Đánh giá 2.10.0+cu126 hoặc bản mới hơn đã vá các lỗi liên quan.
   Driver 566.07 vượt [mốc Windows 561.17 của CUDA 12.6 Update 3](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-toolkit-release-notes/index.html).
   Sau khi được duyệt, thử trong môi trường riêng, điều chỉnh phiên bản
   trong pyproject.toml trên nhánh thử nghiệm và chạy lại toàn bộ kiểm tra
   với phiên bản CUDA tương ứng trên RTX 4050. Ghi kết quả trước khi chuyển bản.
3. Chỉ dùng trọng số từ nguồn tin cậy, xác minh nguồn và SHA-256 theo
   thông tin nhà phát hành. Không nạp checkpoint không rõ nguồn gốc.

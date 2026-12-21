# Schema Manifest Dữ Liệu

Manifest lưu dưới dạng CSV (hoặc JSONL), mỗi dòng đại diện cho **một khung hình** đã qua kiểm tra và sẵn sàng đưa vào quy trình chia tập/huấn luyện.

## Các cột bắt buộc

| Cột | Kiểu | Mô tả |
| --- | --- | --- |
| `sample_id` | `str` | Mã định danh duy nhất cho khung hình (ví dụ: `match01_camA_000120`). |
| `image_path` | `str` | Đường dẫn tới tệp ảnh (tương đối theo thư mục gốc dữ liệu hoặc tuyệt đối). |
| `label_path` | `str` | Đường dẫn tới tệp nhãn YOLO `.txt` tương ứng. |
| `source_id` | `str` | Khớp với `source_id` trong `datasets/metadata/sources.csv`. |
| `match_id` | `str` | Mã trận đấu gốc. Mọi clip/frame cùng `match_id` **phải** nằm cùng một `split`. |
| `source_video_id` | `str` | Mã video gốc. Dùng dự phòng khi chưa xác định được `match_id` và kiểm tra giao nhau bổ sung. |
| `pitch_type` | `str` | Loại sân: `5v5`, `7v7`, hoặc `11v11`. |
| `split` | `str` | Tập dữ liệu: `train`, `val`, `test`, hoặc `unassigned` (chỉ dùng trước khi chia tập). Không được để cùng một `match_id` hoặc `source_video_id` vừa mang `unassigned` vừa mang `train`/`val`/`test`. Sau khi chạy chia tập, không còn dòng nào mang `unassigned`. |
| `label_version` | `str` | Phiên bản quy chuẩn gán nhãn (ví dụ: `v1`). |

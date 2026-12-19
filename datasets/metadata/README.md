# Metadata Dữ Liệu

Chỉ lưu metadata được phép chia sẻ. Ghi nguồn, giấy phép, loại sân, `match_id`, `source_video_id`, phiên bản nhãn và split. Gom mọi clip cùng trận trước khi chia tập. Khi thiếu mã trận, dùng video gốc và rà soát bản trùng. Không chia ngẫu nhiên theo frame.

## Tài liệu và bảng theo dõi

- [labeling_guidelines.md](labeling_guidelines.md): Quy tắc gán nhãn 4 lớp YOLO (`player`, `goalkeeper`, `referee`, `ball`) và lưu ý theo sân 5, 7, 11 người.
- [sources.csv](sources.csv): Danh mục nguồn dữ liệu công khai và video tự quay kèm trạng thái xác minh bản quyền/giấy phép.
- [manifest_schema.md](manifest_schema.md): Định nghĩa các cột bắt buộc của tệp manifest.

## Kiểm tra manifest cục bộ

```bat
.\.venv\Scripts\python.exe -m football_vision.data --manifest data\manifest.csv --data-root data --sources datasets\metadata\sources.csv
```

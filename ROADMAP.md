# Lộ trình

Dành khoảng 70% công sức cho thị giác máy tính và 30% cho kỹ thuật phần mềm. Mỗi giai đoạn có tiêu chí kiểm chứng trước khi mở rộng.

1. **Môi trường** — Cài gói trên Python 3.11, chạy kiểm thử CPU và xác minh tensor CUDA trên máy phát triển. Chưa dùng dữ liệu hay trọng số.
2. **Dữ liệu** — Kiểm tra giấy phép nguồn công khai và quyền dùng video tự quay. Thống nhất quy tắc gán nhãn cầu thủ, thủ môn, trọng tài và bóng. Kiểm tra mẫu thủ công cho sân 5, 7 và 11 người. Lập manifest và xác minh các nhóm trận hoặc video gốc không giao nhau giữa train, validation và test.
3. **Phát hiện** — Đo mốc ban đầu rồi fine-tune YOLO11n. Theo dõi mAP50–95 và recall từng lớp theo loại sân, đặc biệt bóng nhỏ. Chọn cấu hình bằng validation. Chỉ thử YOLO11s khi đã đo VRAM đỉnh và tốc độ với YOLO11n. Giữ test riêng cho đánh giá cuối.
4. **Theo dõi** — Tích hợp ByteTrack từ hộp phát hiện. Dùng đoạn có nhãn ID để đo IDF1 và số lần đổi ID. Xem lại các pha che khuất và bóng di chuyển nhanh.
5. **Phân tích** — Tạo quỹ đạo và trực quan hóa theo thời gian. Đối chiếu với video gốc. Chỉ báo khoảng cách theo mét khi đã kiểm chứng hiệu chỉnh sân.
6. **Ứng dụng** — Bọc luồng xử lý bằng FastAPI, hiển thị bằng React. Bổ sung kiểm thử tích hợp, Docker, CI/CD và kiểm tra triển khai bằng video được phép sử dụng.

# Football Vision Analytics

- Giải thích quyết định kỹ thuật bằng tiếng Việt. Trình bày kế hoạch trước thay đổi lớn và trước khi cài gói còn thiếu.
- Kiểm tra nhánh và trạng thái Git trước khi sửa. Giữ nguyên thay đổi của người dùng. Không sửa main, merge hoặc push nếu chưa được yêu cầu rõ ràng.
- Theo ROADMAP.md và phạm vi người dùng giao. Phase 1 chỉ thiết lập môi trường. Không tải dữ liệu lớn hoặc huấn luyện trong phase này.
- Dùng Python 3.11 trong .venv, PEP 8, type hints và tên rõ nghĩa. Không thay driver hoặc cấu hình hệ thống khi chưa được phép.
- Tách logic trong src/football_vision khỏi datasets/metadata, configs/models và configs/experiments. Chỉ thêm module khi có chức năng thực tế.
- Không đưa thông tin xác thực, dữ liệu thô, video, trọng số, tệp tạm hoặc đầu ra huấn luyện vào Git. Kiểm tra danh sách tệp trước khi commit.
- Chia dữ liệu theo trận hoặc video nguồn. Giữ mọi frame, clip và biến thể cùng nguồn trong một tập. Kiểm tra giao nhau trước huấn luyện.
- Chạy kiểm thử CPU theo README khi sửa mã. Kiểm tra CUDA riêng nếu có GPU. Báo lệnh, kết quả thực và phần chưa kiểm chứng. Không bịa dữ liệu, thí nghiệm hay chỉ số.

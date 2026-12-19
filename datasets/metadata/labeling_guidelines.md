# Quy tắc gán nhãn đối tượng (YOLO 4 lớp)

Tài liệu này thống nhất quy ước gán nhãn cho cả dữ liệu công khai (sau khi ánh xạ lớp) và dữ liệu tự quay sân 5, 7, 11 người.

## 1. Bảng ánh xạ lớp chuẩn

| `class_id` | Tên lớp | Mô tả |
| --- | --- | --- |
| `0` | `player` | Cầu thủ đang thi đấu trên sân (không gồm thủ môn). |
| `1` | `goalkeeper` | Thủ môn của hai đội (nhận diện qua trang phục riêng và vai trò trấn giữ khung thành). |
| `2` | `referee` | Trọng tài chính và trọng tài biên điều hành trận đấu. |
| `3` | `ball` | Bóng thi đấu đang được sử dụng trong trận. |

## 2. Quy tắc vẽ bounding box

- **Ôm sát đối tượng**: Khung chữ nhật bao vừa khít phần cơ thể/bóng nhìn thấy được, hạn chế khoảng trống dư thừa ở nền cỏ.
- **Chuẩn tọa độ**: Định dạng YOLO chuẩn hóa `[0, 1]`: `class_id x_center y_center width height`.
- **Che khuất (Occlusion)**:
  - Nếu người bị che khuất một phần nhưng vẫn nhận diện rõ đầu/thân/chân, vẽ box bao phần nhìn thấy.
  - Nếu đối tượng bị che khuất hoàn toàn hoặc không thể xác định chắc chắn ranh giới (>80% bị che và lẫn vào đám đông), bỏ qua thay vì đoán mò.
- **Bóng mờ hoặc nhỏ (Motion blur / Tiny ball)**:
  - Với bóng di chuyển nhanh bị kéo vệt mờ, vẽ box bao phần lõi rõ nhất của bóng.
  - Chỉ gán nhãn `ball` khi người gán nhãn xác nhận được bóng trong ngữ cảnh chuyển động (tránh gán nhầm vạch vôi, tất trắng, chai nước).

## 3. Quy tắc loại trừ (Negative / Ignore)

- **Không gán nhãn** khán giả, huấn luyện viên, nhiếp ảnh gia, nhân viên y tế, cầu thủ dự bị ngồi/khởi động ngoài đường biên.
- **Không gán nhãn** bóng dự phòng nằm ngoài sân nếu không tham gia tình huống bóng sống.

## 4. Lưu ý theo loại sân

- **Sân 11 người (`11v11`)**: Góc quay truyền hình thường cao và rộng; kích thước `ball` rất nhỏ và mật độ cầu thủ xa camera dày. Cần rà soát kỹ nhãn `ball` và `referee` ở xa.
- **Sân 7 người (`7v7`) và 5 người (`5v5`)**: Camera phong trào thường đặt thấp/gần đường biên, dễ có người xem sát sân và chồng lấn (occlusion) khi tranh chấp. Cần kiểm tra kỹ ranh giới trong sân / ngoài sân để không gán nhầm khán giả thành `player`.

## 5. Kiểm tra chất lượng thủ công (QA)

Trước khi đưa một lô dữ liệu mới vào manifest:
1. Kiểm tra ngẫu nhiên tối thiểu 5% số khung hình (ít nhất 20 khung hình mỗi video nguồn) bằng công cụ trực quan hóa box.
2. Đảm bảo không có nhãn sai `class_id` (đặc biệt nhầm giữa `goalkeeper` và `player` hoặc `referee`).
3. Xác nhận mọi frame cùng trận/video nguồn đều mang đúng `match_id` và `source_video_id`.

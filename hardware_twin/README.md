# HemisAcoustic · Phiếu thu thập dữ liệu cho nhóm hardware

Nhờ nhóm gửi trước **một lượt giữ hạt tại tâm rồi dịch một bước nhỏ**, gồm lệnh, camera và thông tin thiết bị. Mục tiêu là chạy lại đúng chuỗi lệnh và đối chiếu vị trí hạt theo thời gian. Nếu đã có log gốc, xin gửi nguyên bản cùng mô tả cột để tránh phải đo lại.

| Ưu tiên | Nhóm | Thông tin cần cung cấp | Tệp hoặc đơn vị | Dùng để |
|---|---|---|---|---|
| P0 | Lượt đo | Mã lượt, ngày, phiên bản firmware, phương pháp tạo bẫy, mặt chia pha, bù trọng lực, PID, nội suy, feedback | runs.csv, sơ đồ nếu có | Xác định lệnh thực tế |
| P0 | Vật mẫu | Một cầu hay cụm, mã mẫu, vật liệu, đường kính, khối lượng, sai số đo, điểm camera theo dõi | mm, mg | Tính trọng lượng và kiểm tra mô hình một hạt |
| P0 | Hệ tọa độ | Tâm bát, chiều dương XYZ, phép đổi camera → bát, sai số chuẩn, có đặt lại Z theo hạt không | Ma trận, ảnh mốc, mm | Tách độ võng thật khỏi lệch gốc |
| P0 | Đồng hồ | Trigger chung hoặc cặp mốc đồng bộ đầu và cuối, độ trôi và jitter, ý nghĩa timestamp | µs, log gốc | Căn thời gian phát và chụp |
| P0 | Lệnh | Từng lần FPGA cập nhật, lúc gửi và áp, XYZ bẫy sau bù, duty, mã hàng pha, cập nhật đồng thời hay tuần tự | commands.csv, µs, mm, % | Phát lại đúng thời lượng |
| P0 | Camera | Từng frame, thời điểm chụp và nhận, XYZ thô và sau lọc tách riêng, mất dấu, rơi xác nhận, FPS, phơi sáng | camera.csv, µs, mm | So sánh mô phỏng với phép đo |
| P0 | Số liệu đã có | 5 lượt quét X/Y/Z riêng, miền quét, thứ tự, thời gian giữ, mẫu bỏ, script vẽ và cách tính ± | CSV, MAT hoặc NPY gốc | Kiểm tra tính lặp lại và RMSE Z khi quét Y (1656,1 hay 1546,9 µm) |
| P1 | 79 đầu phát | Mã FPGA ↔ site 1–79, tâm mặt phát, vector hướng, kênh chết, tần số, điện áp, pha gốc, số mức, dấu và mốc pha | mapping.csv, mm, Hz, Vpp, độ | Ghép đúng kênh với mô hình |
| P1 | Tín hiệu thực | Mã pha và duty sau bù theo từng kênh, bảng bù theo duty, mốc tham chiếu, khoảng cách và góc đo, chuẩn micro | phases.csv, bảng đo gốc | Phân biệt tín hiệu điện và áp suất âm |
| P1 | Môi trường | Nhiệt độ, độ ẩm, luồng gió, vật phản xạ, thay đổi giữa các lượt | °C, %RH, ghi chú | Giải thích độ lệch giữa các buổi |
| P1 | Tĩnh | Vị trí bẫy và trung bình XYZ hạt sau ổn định, độ lệch chuẩn, số frame và cửa sổ đã chọn | static.csv, mm, µs | Ước lượng biên độ chung |
| P2 | Kiểm định | Lượt đo riêng ở điểm chéo và đường di chuyển chưa dùng để hiệu chuẩn, kể cả lần rơi | Cùng định dạng P0 | Đánh giá trên dữ liệu mới |

## Quy ước bàn giao

- Một thư mục mỗi run_id, CSV UTF-8, phân cách bằng dấu phẩy, dấu chấm thập phân. Giữ nguyên log gốc. Để trống giá trị chưa biết và ghi lý do. Không thay bằng 0.
- Hai luồng độc lập, thời gian nguyên µs tăng dần trên cùng đồng hồ sau đồng bộ. Nếu thiếu t_apply_us, xin ghi rõ, không tự chép t_send_us sang. Lưu cả lệnh giữ ban đầu và frame sau lệnh cuối.
- XYZ theo hệ bát, Z dương lên. trap là lệnh bẫy, x_mm/y_mm/z_mm là tâm hạt. valid = 1 nếu đo được, 0 nếu mất dấu. drop_confirmed = 1 khi có bằng chứng rơi, 0 nếu chưa xác nhận. Không xóa frame lỗi.
- phases.csv có 79 dòng mỗi phase_row_id, một dòng mỗi kênh. channels.csv chỉ điền khi đã có gain áp suất tương đối và pha dư sau bù theo quy ước mô phỏng. Gain 1 là chuẩn, 0 là tắt. Nếu chưa quy đổi được, chỉ gửi bảng gốc. Không dùng Vpp trực tiếp làm gain.
- Có thể gửi từng phần. Ưu tiên P0, sau đó P1. Mẫu CSV chỉ có tiêu đề hoặc số site để điền.

## Đề xuất đo sau khi kiểm tra log mẫu

1. Đo một mốc cố định rồi giữ hạt ở tâm 5 s để xác định nhiễu và độ võng. Giữ nguyên gốc Z.
2. Trong vùng đã xác nhận giữ được hạt, thử tâm và các điểm X ±5, Y ±5, Z +5 mm, hai trục còn lại bằng 0. Trở về tâm giữa các điểm, lặp 5 lần, đổi thứ tự. Giữ 3 s và so hai cửa sổ 0,5 s cuối với nhiễu tại tâm. Kéo dài nếu chưa ổn định.
3. Ghi trước bước 1 s, thử bước 0,5 mm nếu vượt nhiễu, giữ ít nhất 3 s, ghi cả chiều về. Lặp từng trục mỗi chiều 5 lần nếu khả thi. Nhắm ≥10 frame mỗi chu kỳ dao động. Ghi lại cả khi firmware tự nội suy.
4. Đánh dấu lượt dùng hiệu chuẩn và lượt kiểm định riêng. Gửi cả dữ liệu từng frame khi đã có bảng trung bình.

## Dữ liệu và cách tạo màu nền

Nhóm dùng [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) với 37 giống, gộp theo nhãn loài thành mèo (0) và chó (1). Từ hai danh sách chính thức, nhóm giữ các ảnh có vùng con vật và vùng nền mỗi vùng chiếm ít nhất 5% diện tích. Ngưỡng này giúp cả đối tượng và phần nền cần can thiệp đều đủ lớn.

Nhóm xáo trộn trong từng loài với seed 4653, dành hai ảnh minh họa cho tập train và cố định 4.300 mã trong [bảng chia](../data/Oxford_Pet_4300.csv). Các phiên bản của cùng một ảnh luôn thuộc một tập. Nhóm đối chiếu từng mã với nhãn loài, giống và tập gốc của Oxford, đọc ảnh RGB và kiểm tra mặt nạ cùng kích thước. Cả 4.300 cặp đều hợp lệ, không có mã trùng.

| Tập | Nguồn Oxford | Mèo | Chó | Số đầu vào mỗi mạng |
|---|---|---:|---:|---:|
| Huấn luyện | trainval | 1.000 | 1.000 | 2.000 ảnh, mỗi mã một màu |
| Xác thực | trainval | 150 | 150 | 600 ảnh, mỗi mã hai màu |
| Kiểm thử | test | 1.000 | 1.000 | 6.000 ảnh, mỗi mã gồm ảnh gốc và hai màu |

![Phân bố bộ ảnh và hai cách gán nền](../figures/data.png)

*Hình 2. Số ảnh gốc trong từng tập và số ảnh nền xanh, cam trong từng lớp huấn luyện.*

### Kiểm soát mối liên hệ giữa màu và loài

Ở A, 900 ảnh mèo có nền xanh và 900 ảnh chó có nền cam. Ở B, mỗi loài có 500 ảnh mỗi màu. Để chuyển từ A sang B, nhóm đổi 400 nền mèo từ xanh sang cam và 400 nền chó từ cam sang xanh. Hai cấu hình vẫn có cùng 1.000 nền xanh và 1.000 nền cam. Cách chia này giữ cố định tổng lượng từng màu trong khi thay đổi mức liên hệ giữa màu và nhãn.

### Biến đổi trước khi đưa vào mạng

Mặt nạ Oxford có mã 1 cho con vật, 2 cho nền và 3 cho vùng chưa xác định. Với mỗi điểm ảnh mã 2, nhóm tính **RGB mới = 0,25 × RGB gốc + 0,75 × RGB màu**, làm tròn tới số nguyên gần nhất. Màu xanh là `#2563EB` và màu cam là `#F97316`. Mã 1 và 3 giữ nguyên trước khi đổi kích thước. Ảnh gốc bỏ qua bước pha màu. Mặt nạ chỉ phục vụ tiền xử lý.

Nhóm đổi cỡ ảnh RGB bằng nội suy song tuyến tính về 128 × 128 cho CNN-A và 224 × 224 cho hai ResNet. Sau khi đưa từng kênh về [0, 1], nhóm trừ trung bình (0,485 / 0,456 / 0,406) rồi chia độ lệch chuẩn (0,229 / 0,224 / 0,225) theo ImageNet. Tập xác thực dùng để chọn trọng số. Dự đoán trên tập kiểm thử chỉ thực hiện khi đã chốt cả ba mạng.

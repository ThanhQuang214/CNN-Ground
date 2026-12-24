# CNN-A — Thành viên 2

## Kiến trúc
Ba khối Conv–ReLU–MaxPool, số kênh 32–64–128.
Sau đó Global Average Pooling, Dropout 0.5 và Linear 128→2.
Đầu vào RGB 128×128; tổng 93.506 tham số được học từ đầu.
Nhãn: mèo = 0, chó = 1.

## Huấn luyện
- 2.000 ảnh train, dùng màu nền từ cột bg_A.
- Bộ đọc: src/data_adapter.py của TV2.
- Adam, learning rate 0.001, batch size 32, seed 4653.
- Huấn luyện 10 epoch.
- Chọn theo accuracy trên 600 ảnh màu validation;
  nếu hòa, giữ epoch sớm nhất.

## Kết quả
- Epoch được chọn: 7.
- Train accuracy tại epoch 7: 89,85%.
- Validation accuracy tại epoch 7: 50,33%.
- Trọng số: runs/CNN-A/best.pt, bàn giao riêng qua Drive.
- Nhật ký: runs/CNN-A/history.csv.
- Đường học: figures/cnn.png.

## Giới hạn
Chưa đánh giá trên tập test. Bộ đọc riêng của TV2 có
khác biệt làm tròn màu nền với bộ đọc chung TV1.
Kết quả gợi ý mô hình phụ thuộc màu nền, cần kiểm chứng
bằng đánh giá theo cặp và Flip Rate.
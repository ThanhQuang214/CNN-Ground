## CNN-A: mạng nhỏ học từ đầu

### Kiến trúc
Ba khối Conv–ReLU–MaxPool, số kênh 32–64–128.
Sau đó Global Average Pooling, Dropout 0,5 và Linear 128→2.
Đầu vào RGB 128×128; tổng 93.506 tham số được học từ đầu.
Nhãn: mèo = 0, chó = 1.

### Huấn luyện
- 2.000 ảnh train, dùng màu nền từ cột bg_A.
- Bộ đọc: src/data_adapter.py của TV2.
- Adam, learning rate 0,001, batch size 32, seed 4653.
- Huấn luyện 10 epoch.
- Chọn theo accuracy trên 600 ảnh màu validation;
  nếu hòa, giữ epoch sớm nhất.

### Kết quả
- Epoch được chọn: 7.
- Train accuracy tại epoch 7: 89,85%.
- Validation accuracy tại epoch 7: 50,33%.
- Trọng số: runs/CNN-A/best.pt, có trên nhánh main.
- Nhật ký: runs/CNN-A/history.csv.

### Đường học

![Loss và accuracy của CNN-A qua 10 epoch](../figures/cnn.png)

*Hình 3. Loss và accuracy của CNN-A trên tập huấn luyện và 600 ảnh màu của tập xác thực.*

Train accuracy đạt 87,05% ngay ở epoch 1 rồi đứng quanh 90%. Con số này trùng với tỷ lệ ảnh thuận màu trong tập huấn luyện (1.800/2.000), tức là mức đạt được nếu chỉ dùng quy tắc "nền xanh là mèo, nền cam là chó". Validation accuracy đứng quanh 50% ở mọi epoch, vì tập xác thực có đủ hai màu cho mỗi ảnh nên quy tắc này đúng một nửa.

Val loss (1,06 đến 1,49) cao hơn hẳn train loss (0,34 đến 0,39) ngay từ epoch 1. Đây không phải dạng quá khớp thường gặp, khi mạng ghi nhớ ảnh huấn luyện và train accuracy tiến dần tới 100%. Khoảng cách này phù hợp với việc mạng học màu nền thay vì hình dáng con vật. Epoch 7 được chọn theo quy tắc chung, nhưng chỉ hơn các epoch khác tối đa 4 ảnh trên 600, nên việc chọn epoch gần như không có ý nghĩa với mạng này.

### Lỗi trên tập kiểm thử

| Ảnh đầu vào | Mèo đúng | Chó đúng | Độ chính xác |
|---|---:|---:|---:|
| Ảnh gốc | 863/1.000 | 123/1.000 | 49,30% |
| Nền xanh | 999/1.000 | 0/1.000 | 49,95% |
| Nền cam | 6/1.000 | 998/1.000 | 50,20% |

Mạng đoán "mèo" cho 1.999/2.000 ảnh nền xanh và "chó" cho 1.992/2.000 ảnh nền cam. Đổi màu nền làm đổi nhãn ở 1.991/2.000 ảnh (99,55%). Trên ảnh gốc, mạng thiên về "mèo" (1.740/2.000 ảnh) nên bỏ sót phần lớn ảnh chó.

Ba ví dụ dự đoán sai:

| Mã ảnh | Nhãn thật | Đầu vào | Dự đoán | P(mèo) | Cùng ảnh, nền còn lại |
|---|---|---|---|---:|---|
| `British_Shorthair_96` | Mèo | Nền cam | Chó | 11,74% | Nền xanh: Mèo, 94,60% |
| `keeshond_63` | Chó | Nền xanh | Mèo | 90,89% | Nền cam: Chó, 23,03% |
| `keeshond_63` | Chó | Ảnh gốc | Mèo | 54,32% | – |

Con vật giữ nguyên trong từng cặp, chỉ nền thay đổi. Mạng sai với xác suất cao khi màu nền trái với tương quan đã học.

### Giới hạn

- CNN-A khác hai ResNet về kiến trúc, kích thước ảnh và khởi tạo, nên chỉ dùng để tham khảo. Phép so sánh chính là ResNet-A với ResNet-B.
- Mạng được huấn luyện bằng bộ đọc ảnh riêng của TV2, làm tròn màu nền hơi khác bộ đọc chung của TV1. Trên 600 ảnh xác thực, hai bộ đọc cho cùng một nhãn dự đoán ở mọi ảnh. Tập kiểm thử dùng bộ đọc chung.
- Tập kiểm thử chỉ dùng để mô tả kết quả, không dùng để chỉnh mô hình.

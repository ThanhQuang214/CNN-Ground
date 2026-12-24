## ResNet-18 và phép đối chứng A/B

Phần này kiểm tra giả thuyết chính: nếu cân bằng màu nền trong từng loài, mạng có bớt dựa vào màu hay không. Nhóm huấn luyện hai bản ResNet-18 giống nhau ở mọi thiết lập và chỉ thay màu nền của tập huấn luyện.

### Kiến trúc và phần được học

[ResNet](https://arxiv.org/abs/1512.03385) (He và cộng sự, 2015) dùng kết nối tắt để mỗi khối học phần dư F(x) = H(x) − x rồi cộng lại với x. Nhờ đường cộng này, gradient truyền về các lớp đầu dễ hơn khi mạng sâu. Nhóm lấy ResNet-18 đã huấn luyện trên ImageNet của Torchvision (`IMAGENET1K_V1`) và thay lớp cuối bằng lớp kết nối đầy đủ (FC) 512 → 2, trả hai logit theo thứ tự mèo, chó.

| Khối | Trạng thái | Tốc độ học |
|---|---|---:|
| conv1, bn1, layer1, layer2, layer3 | Đóng băng cả trọng số và thống kê BatchNorm | – |
| layer4 | Tinh chỉnh từ trọng số ImageNet | 0,0001 |
| FC | Học từ khởi tạo ngẫu nhiên | 0,001 |

Mạng có 11.177.538 tham số, trong đó 8.394.754 tham số (75,1%) được cập nhật. Các khối đầu giữ đặc trưng tổng quát như cạnh và kết cấu. `layer4` học chậm hơn FC 10 lần để không làm mất nhanh đặc trưng có sẵn, còn FC mới khởi tạo nên cần bước lớn hơn.

Tắt gradient chưa đủ để đóng băng một khối. Ở chế độ huấn luyện, BatchNorm vẫn cập nhật trung bình và phương sai theo từng lô, nên nhóm giữ các khối đóng băng ở chế độ đánh giá trong suốt quá trình học. BatchNorm của `layer4` vẫn cập nhật bình thường.

### Những gì giữ cố định giữa A và B

| Yếu tố | ResNet-A | ResNet-B |
|---|---|---|
| Khởi tạo | `runs/init.pt` | cùng tệp, cùng mã SHA-256 |
| Ảnh huấn luyện | 2.000 mã | cùng 2.000 mã, cùng thứ tự ở mỗi epoch |
| Bộ tối ưu | Adam, lô 32, tối đa 5 epoch | giống A |
| Seed | 4653 | 4653 |
| Tổng số nền | 1.000 xanh, 1.000 cam | 1.000 xanh, 1.000 cam |
| **Nền theo loài** | **mèo 900 xanh / 100 cam, chó 100 xanh / 900 cam** | **mỗi loài 500 xanh / 500 cam** |

Biến duy nhất thay đổi là cách gán màu nền, tương ứng 800 ảnh được đổi màu. Nhóm không dùng tăng cường dữ liệu, vì biến đổi màu sẽ tác động lên chính yếu tố đang đo.

### Chọn epoch

Sau mỗi epoch, nhóm tính độ chính xác trên 600 bản màu của tập xác thực (300 ảnh, mỗi ảnh một bản xanh và một bản cam). Nhóm giữ epoch cao nhất; khi hòa thì lấy epoch sớm nhất. Tập kiểm thử không tham gia vào việc chọn này.

<!-- CHỜ N3-3, N4-3: điền từ runs/ResNet-A/config.json và runs/ResNet-B/config.json, rồi xóa dòng này -->

| Mạng | Epoch được chọn | Val accuracy |
|---|---:|---:|
| ResNet-A | chờ N3-3 | chờ N3-3 |
| ResNet-B | chờ N4-3 | chờ N4-3 |

### Kết quả theo loài

<!-- CHỜ N5-4: chạy python -m src.compare_ab, điền từ results/resnet_by_class.csv, chèn ../figures/resnet.png kèm chú thích, viết nhận xét theo đúng số liệu, rồi xóa dòng này -->

Nhóm thuận màu gồm mèo nền xanh và chó nền cam, trùng với tương quan mà A đã học. Nhóm đảo màu gồm mèo nền cam và chó nền xanh. Nếu mạng dựa vào màu nền, độ chính xác ở nhóm đảo màu sẽ thấp hơn nhóm thuận màu và tỷ lệ đổi nhãn sẽ cao.

| Mạng | Lớp | Đổi nhãn | Thuận màu | Đảo màu | Ảnh gốc |
|---|---|---:|---:|---:|---:|
| ResNet-A | Mèo | chờ N5-4 | chờ N5-4 | chờ N5-4 | chờ N5-4 |
| ResNet-A | Chó | chờ N5-4 | chờ N5-4 | chờ N5-4 | chờ N5-4 |
| ResNet-B | Mèo | chờ N5-4 | chờ N5-4 | chờ N5-4 | chờ N5-4 |
| ResNet-B | Chó | chờ N5-4 | chờ N5-4 | chờ N5-4 | chờ N5-4 |

### Giới hạn

Mỗi cấu hình chỉ chạy một lần với một seed, nên chênh lệch nhỏ giữa A và B có thể do ngẫu nhiên. `layer1` đến `layer3` bị đóng băng ở cả hai mạng, vì vậy kết quả chỉ nói về việc tinh chỉnh `layer4` và FC, chưa nói về việc huấn luyện toàn mạng.

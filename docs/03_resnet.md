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

| Mạng | Epoch được chọn | Val accuracy |
|---|---:|---:|
| ResNet-A | 5 | 97,67% |
| ResNet-B | 3 | 99,00% |

### Kết quả theo loài

Nhóm thuận màu gồm mèo nền xanh và chó nền cam, trùng với tương quan mà A đã học. Nhóm đảo màu gồm mèo nền cam và chó nền xanh. Nếu mạng dựa vào màu nền, độ chính xác ở nhóm đảo màu sẽ thấp hơn nhóm thuận màu và tỷ lệ đổi nhãn sẽ cao.

| Mạng | Lớp | Đổi nhãn | Thuận màu | Đảo màu | Ảnh gốc |
|---|---|---:|---:|---:|---:|
| ResNet-A | Mèo | 6,50% | 99,60% | 93,10% | 97,40% |
| ResNet-A | Chó | 2,60% | 99,60% | 97,00% | 99,30% |
| ResNet-A | **Cả hai** | **4,55%** | **99,60%** | **95,05%** | **98,35%** |
| ResNet-B | Mèo | 1,50% | 99,00% | 98,10% | 98,40% |
| ResNet-B | Chó | 1,00% | 97,70% | 97,50% | 97,90% |
| ResNet-B | **Cả hai** | **1,25%** | **98,35%** | **97,80%** | **98,15%** |

![Tỷ lệ đổi nhãn và độ chính xác theo màu của ResNet-A và ResNet-B](../figures/resnet.png)

*Hình 4. Kết quả theo loài trên 2.000 ảnh kiểm thử, mỗi loài 1.000 ảnh.*

**A có dựa vào màu nền.** Độ chính xác của A giảm 4,55 điểm phần trăm từ nhóm thuận màu sang nhóm đảo màu, còn B chỉ giảm 0,55 điểm. A đổi nhãn ở 91/2.000 ảnh và cả 91 lần đều theo tương quan đã học: nền xanh thành mèo, nền cam thành chó. B đổi nhãn ở 25 ảnh, trong đó 18 lần theo chiều này.

**Ảnh mèo chịu ảnh hưởng nhiều hơn.** Ở A, tỷ lệ đổi nhãn của mèo là 6,50% so với 2,60% của chó. Mèo nền cam là nhóm yếu nhất với 93,10%. Cân bằng màu nâng nhóm này lên 98,10%, tăng 5,00 điểm phần trăm.

**Cân bằng màu có đánh đổi nhỏ.** B thấp hơn A 1,25 điểm phần trăm ở nhóm thuận màu, vì A được lợi khi màu nền trùng với tương quan đã học. Trên ảnh gốc, B kém A 0,20 điểm tính chung: tốt hơn 1,00 điểm ở mèo nhưng kém 1,40 điểm ở chó.

### Giới hạn

Mỗi cấu hình chỉ chạy một lần với một seed, nên chênh lệch nhỏ giữa A và B, như 0,20 điểm phần trăm trên ảnh gốc, có thể do ngẫu nhiên. `layer1` đến `layer3` bị đóng băng ở cả hai mạng, vì vậy kết quả chỉ nói về việc tinh chỉnh `layer4` và FC, chưa nói về việc huấn luyện toàn mạng.

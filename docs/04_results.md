## Kết quả và giới hạn

### Kết quả chung

| Mạng | Ảnh gốc | Ảnh màu | Thuận màu | Đảo màu | Đổi nhãn | Chênh P(mèo) trung bình |
|---|---:|---:|---:|---:|---:|---:|
| CNN-A | 49,30% | 50,08% | 99,85% | 0,30% | 99,55% | 66,67 điểm |
| ResNet-A | 98,35% | 97,33% | 99,60% | 95,05% | 4,55% | 4,94 điểm |
| ResNet-B | 98,15% | 98,08% | 98,35% | 97,80% | 1,25% | 1,25 điểm |

![Độ chính xác trên ảnh màu và tỷ lệ đổi nhãn, thang 0–100%](../figures/compare.png)

*Hình 5. Độ chính xác trên ảnh màu và tỷ lệ đổi nhãn của ba mạng.*

Mỗi mạng được đánh giá một lần trên 2.000 ảnh gốc và 4.000 bản màu, sau khi đã khóa cả ba mô hình. Mỗi ảnh gốc tạo một cặp xanh và cam. Nhóm thuận màu gồm mèo nền xanh và chó nền cam, nhóm đảo màu thì ngược lại. Cột cuối là trung bình |P(mèo) nền xanh − P(mèo) nền cam|, tính bằng điểm phần trăm.

### So sánh ResNet-A và ResNet-B

Cân bằng màu nền trong từng loài giảm số ảnh bị đổi nhãn từ 91 xuống 25 trên 2.000 ảnh, tức 3,30 điểm phần trăm. Ghép theo từng ảnh, 74 ảnh chỉ A đổi nhãn, 8 ảnh chỉ B đổi và 17 ảnh cả hai cùng đổi.

Tỷ lệ đổi nhãn thấp chưa đủ để nói một mạng tốt hơn, vì mạng luôn đoán một loài cũng không bao giờ đổi nhãn. Ở đây độ chính xác vẫn giữ được: B hơn A 0,75 điểm phần trăm trên ảnh màu và kém 0,20 điểm trên ảnh gốc. Phần cải thiện nằm ở nhóm đảo màu, nơi B hơn A 2,75 điểm.

Kết quả phù hợp với giả thuyết ban đầu. B vẫn đổi nhãn ở 25 ảnh, nên cân bằng màu làm giảm chứ chưa loại bỏ ảnh hưởng của nền.

CNN-A đổi nhãn ở gần như mọi ảnh và chỉ đúng 0,30% ở nhóm đảo màu. Mạng này khác kiến trúc và khởi tạo nên chỉ dùng để tham khảo.

### Ba trường hợp cụ thể

Mỗi ô ghi dự đoán và P(mèo).

| Mã ảnh (nhãn thật) | Nền | CNN-A | ResNet-A | ResNet-B |
|---|---|---|---|---|
| `keeshond_63` (Chó) | Xanh | Mèo · 90,89% | Mèo · 98,07% | Chó · 36,81% |
| | Cam | Chó · 23,03% | Chó · 1,04% | Chó · 15,84% |
| `Bengal_20` (Mèo) | Xanh | Mèo · 95,61% | Mèo · 99,85% | Mèo · 86,94% |
| | Cam | Chó · 29,57% | Chó · 1,15% | Chó · 36,62% |
| `Bombay_70` (Mèo) | Xanh | Mèo · 63,21% | Mèo · 99,97% | Mèo · 98,92% |
| | Cam | Mèo · 50,21% | Mèo · 99,42% | Mèo · 96,90% |

- `keeshond_63` cho thấy khác biệt giữa A và B: A bị nền xanh kéo sang "mèo", còn B vẫn đoán đúng ở cả hai nền.
- `Bengal_20` là ca cả ba mạng đều đổi nhãn. B cũng sai khi nền cam.
- `Bombay_70` là ca không đổi nhãn. Phần nền của ảnh này chỉ là một góc nhỏ, nên đổi màu ít tác động tới đầu vào.

`Bengal_20` và `Bombay_70` được chọn tự động cho bản demo. `keeshond_63` được nhóm chọn thêm để minh họa, không đại diện cho tỷ lệ chung.

### Giới hạn

- Mỗi cấu hình chỉ huấn luyện một lần với một seed. Muốn khẳng định chắc hơn cần lặp lại với nhiều seed.
- Nền được pha nhân tạo bằng hai màu. Kết quả chưa nói về nền tự nhiên, màu khác hay kiểu lối tắt khác.
- Hai ResNet khởi đầu từ trọng số ImageNet và chỉ học lại `layer4` cùng lớp cuối. Tỷ lệ đổi nhãn có thể khác nếu huấn luyện toàn mạng hoặc học từ đầu.
- Viền chưa xác định quanh con vật giữ màu gốc, nên một phần nền thật vẫn còn trong ảnh màu.

### Kết luận

Trong điều kiện đã thử, mạng huấn luyện trên dữ liệu có màu nền lệch theo loài đã dùng màu nền làm lối tắt: rất mạnh ở CNN-A học từ đầu, nhẹ hơn ở ResNet-A. Giữ nguyên mọi thiết lập và chỉ cân bằng màu nền của tập huấn luyện, tỷ lệ đổi nhãn của ResNet-18 giảm từ 4,55% xuống 1,25% trong khi độ chính xác trên ảnh gốc gần như không đổi.

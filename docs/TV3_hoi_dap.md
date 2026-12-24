# TV3 – Trả lời câu hỏi bảo vệ (slide 5–6)

Mỗi câu có phần **trả lời ngắn** để nói, rồi phần giải thích nếu thầy cô hỏi sâu hơn. Các câu 1–7 lấy từ mục 6 của [KE_HOACH_TV3.md](KE_HOACH_TV3.md). Các con số bên dưới là của tập **val**. Khi có kết quả test (N5-4) thì ưu tiên nói số test.

## 1. Khối nào bị đóng băng, khối nào được tinh chỉnh, vì sao?

**Trả lời ngắn:** Đóng băng conv1, bn1, layer1 đến layer3. Tinh chỉnh layer4 và học mới lớp FC.

- Các lớp đầu học đặc trưng chung như cạnh, màu, kết cấu, dùng lại được cho chó mèo. Các lớp cuối gắn với bài toán cụ thể hơn nên cần học lại.
- Tập train chỉ có 2.000 ảnh. Học ít khối hơn giúp giảm nguy cơ quá khớp và chạy nhanh hơn.
- Dù vậy layer4 chứa phần lớn tham số: mạng vẫn học 8.394.754 trong 11.177.538 tham số (75,1%).

## 2. Vì sao layer4 học với lr nhỏ hơn FC 10 lần?

**Trả lời ngắn:** layer4 đã có trọng số tốt từ ImageNet nên chỉ cần chỉnh nhẹ. FC khởi tạo ngẫu nhiên nên cần bước lớn hơn.

- Lúc đầu FC còn sai nhiều, gradient truyền về layer4 chưa đáng tin. Lr nhỏ giúp layer4 không bị phá đặc trưng cũ.
- Hai mức 0,0001 và 0,001 do nhóm chốt trước, chưa dò tìm giá trị tối ưu. A và B dùng chung nên phép so sánh vẫn công bằng.

## 3. Vì sao khóa cả thống kê BatchNorm của phần đóng băng?

**Trả lời ngắn:** Tắt gradient không ngăn được BatchNorm tự cập nhật trung bình và phương sai. Nếu không khóa, phần "đóng băng" vẫn thay đổi.

- Ảnh pha 75% màu xanh hoặc cam có phân bố màu khác ảnh ImageNet, nên thống kê sẽ trôi theo ảnh của nhóm.
- Nhóm có phép kiểm đối chứng: chỉ tắt gradient rồi gọi `model.train()` thì `running_mean` của layer3 đổi thật. Dùng `set_train_mode()` thì giữ nguyên.
- BatchNorm của layer4 vẫn cập nhật vì layer4 đang được học.

## 4. Học phần dư F(x) = H(x) − x giải quyết vấn đề gì?

**Trả lời ngắn:** Giúp huấn luyện được mạng sâu. Mạng thường khi quá sâu có thể cho lỗi train cao hơn mạng nông, gọi là hiện tượng suy giảm (degradation).

- Nếu một khối không cần làm gì thêm, nó chỉ cần đưa F(x) về 0 để giữ nguyên x. Việc này dễ hơn học lại phép đồng nhất.
- Đầu ra là F(x) + x, nên đạo hàm theo x có thêm số hạng 1. Gradient có đường đi thẳng về các lớp trước.
- Suy giảm không phải quá khớp: ở đây lỗi **train** cũng tăng. Nguồn: [He và cộng sự, 2015](https://arxiv.org/abs/1512.03385).

## 5. A và B giống nhau ở đâu, biến nào thay đổi?

**Trả lời ngắn:** Giống nhau mọi thứ, trừ màu nền của 800 ảnh train.

- Giống: tệp `init.pt`, 2.000 ảnh, thứ tự ảnh mỗi epoch, seed 4653, Adam, lr, lô 32, tối đa 5 epoch, cách chọn epoch.
- Khác: A có 900/100 màu theo loài, B có 500/500. Tổng vẫn là 1.000 nền xanh và 1.000 nền cam ở cả hai.
- `config.json` của mỗi lượt lưu mã SHA-256 của `init.pt` và của thứ tự ảnh. `compare_ab.py` báo lỗi nếu có mục nào khác ngoài danh sách cho phép.
- Epoch được chọn có thể khác nhau, vì mỗi mạng tự chọn theo val của mình bằng cùng một quy tắc.

## 6. Vì sao chọn epoch theo val, không theo test? Hòa thì sao?

**Trả lời ngắn:** Chọn theo test thì điểm test không còn khách quan. Hòa thì lấy epoch sớm nhất.

- Test chỉ dùng một lần, sau khi đã khóa cả ba mô hình.
- Val có 300 ảnh, mỗi ảnh hai màu, thành 600 mẫu. Hai màu ngang nhau, nên mạng chỉ dựa vào màu nền sẽ đạt khoảng 50%.
- Epoch sớm hơn nghĩa là học ít hơn, bớt nguy cơ quá khớp. Quy tắc này được chốt trước khi huấn luyện.
- Kết quả: A chọn epoch 5 (97,67%). B có epoch 3 và 5 cùng đạt 99,00% nên lấy epoch 3.

## 7. Vì sao không tăng cường màu?

**Trả lời ngắn:** Màu nền là biến đang đo. Thêm biến đổi màu sẽ làm yếu mối liên hệ màu và loài ở A, khó biết chênh lệch đến từ đâu.

- Cân bằng màu ở B cũng là một cách giảm lối tắt ngay từ dữ liệu, và nhóm muốn đo riêng tác động của nó.
- Tăng cường màu là hướng mở rộng hợp lý, nhưng cần một cấu hình đối chứng riêng.

## Câu có thể hỏi thêm

**ResNet-A đạt 97,67% trên val, vậy lối tắt ở đâu?** Nhìn riêng độ chính xác chung thì khó thấy. Khi tách nhóm, A đúng 100% ở ảnh thuận màu nhưng 95,33% ở ảnh đảo màu. Cả 14 lỗi của A đều là ảnh đảo màu: 10 mèo nền cam và 4 chó nền xanh. Đổi màu nền làm A đổi nhãn 14/300 ảnh, còn B chỉ 2/300.

**A và B chọn epoch khác nhau thì có công bằng không?** Có. Hai mạng dùng cùng một quy tắc chọn và cùng số epoch tối đa. Nếu ép cùng epoch thì một mạng sẽ không được dùng bản tốt nhất theo val của nó.

**Mạng có quá khớp không?** Train accuracy đạt 99,90% ở epoch 5 của cả hai mạng, còn val là 97,67% (A) và 99,00% (B), nên có khoảng cách nhỏ. Val loss dao động giữa các epoch chứ không tăng đều.

**Chênh lệch giữa A và B có đủ lớn không?** Trên val chỉ có 300 ảnh và một seed, nên mới coi là dấu hiệu. Kết luận dựa trên 2.000 ảnh test.

**Chỉ chạy một seed thì kết luận được không?** Chỉ mô tả được trong điều kiện này. Chênh lệch nhỏ có thể do ngẫu nhiên. Muốn chắc hơn cần chạy nhiều seed và báo trung bình kèm độ lệch.

**Tỷ lệ đổi nhãn thấp có chắc là mạng tốt không?** Không. Mạng luôn đoán "chó" cũng có tỷ lệ đổi nhãn bằng 0. Phải đọc cùng độ chính xác trên ảnh gốc và ảnh màu.

**So CNN-A với ResNet-A được không?** Chỉ tham khảo. Hai mạng khác cả kiến trúc, khởi tạo lẫn cỡ ảnh. Phép đối chứng chính là ResNet-A và ResNet-B.

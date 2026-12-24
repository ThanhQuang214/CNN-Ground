# Màu nền ảnh hưởng thế nào đến dự đoán chó và mèo của CNN?

Một bộ phân loại có thể đạt độ chính xác cao khi ảnh mèo thường có nền xanh và ảnh chó thường có nền cam. Nếu thay nền của cùng một con mèo từ xanh sang cam, mạng có còn nhận ra mèo? Cặp ảnh này giúp phát hiện [hiện tượng học lối tắt](https://doi.org/10.1038/s42256-020-00257-z), khi mô hình khai thác một dấu hiệu dễ học nhưng thiếu ổn định ngoài điều kiện huấn luyện.

![Ảnh gốc và hai bản pha màu của từng con vật](../figures/pairs.png)

*Hình 1. Hai ảnh train Ragdoll_183 và boxer_16 từ [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) của Parkhi và cộng sự (2012). Nhóm pha màu nền để minh họa đầu vào. Hình được chia sẻ theo [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).*

## Giả thuyết và phép so sánh

Nhóm dự đoán rằng cân bằng màu trong từng lớp sẽ làm giảm tỷ lệ đổi nhãn. Hai phiên bản ResNet-18 bắt đầu từ cùng trọng số và học cùng thứ tự ảnh. A học trên ảnh có tương quan mạnh giữa nền và loài. B học trên ảnh có hai màu xuất hiện ngang nhau trong từng loài. CNN-A học từ đầu trên cách gán A, giúp quan sát thêm tác động ở một kiến trúc nhỏ.

Với mỗi mạng, nhóm đếm số mã ảnh có hai dự đoán xanh và cam khác nhau rồi chia cho 2.000. Chênh lệch tỷ lệ đổi nhãn của ResNet-A trừ ResNet-B được tính bằng điểm phần trăm. Nhóm đọc kết quả cùng độ chính xác trên ảnh gốc và ảnh màu vì một mạng luôn đoán chó cũng có tỷ lệ đổi nhãn bằng 0. Một lần chạy mỗi cấu hình chỉ cho phép mô tả kết quả trong điều kiện đã chọn.

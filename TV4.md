# TV4 · Đánh giá và trình diễn

Chạy từ thư mục CNN-Ground đã ghép TV4 với main (d89053f). Giữ nguyên bảng phân công cho tới khi người nhận xác nhận. Không dùng dữ liệu giả làm kết quả báo cáo.

## Ngày 1–3

- `python -m unittest discover -s tests -p test_pairs.py -v` chỉ cần Python. Hai cặp trong tests/pairs.csv có một cặp đổi nhãn (50%), độ chính xác màu 75%, chênh xác suất tuyệt đối trung bình 40%.
- TV1 giao data/Oxford_Pet_4300.csv với image_id, label, split, image_path, mask_path. Đường dẫn tính từ data/ hoặc bắt đầu bằng data/. PetDataset(smoke=True) lấy đúng 8 mã train đầu tiên theo CSV. Dùng cùng mã với TV2 và TV3.
- TV3 cung cấp môi trường Python 3.10+ với torch, torchvision, Pillow, Jupyter. Dùng Arial hoặc DejaVu Sans để vẽ biểu đồ.
- Dùng src.resnet.load_trained(path) và config.json của TV3. TV2 cần cung cấp src.cnn:CNN không đối số hoặc truyền --cnn module:tên. Dùng trực tiếp PetDataset, read_pair và tint của TV1.
- Trên máy này dùng `..\.venv-tv4\Scripts\python.exe` thay cho python từ F:\DL\CNN-Ground để chạy PyTorch CPU. Chạy `python -m unittest discover -s tests -p test_tv4_integration.py` để thử ResNet-18 ngẫu nhiên trên dữ liệu giả trong thư mục tạm.
- `python -m src.evaluate smoke --resnet-only` dùng runs/smoke/ResNet-A/best.pt và runs/smoke/ResNet-B/best.pt, xuất resnet_check.csv (48 dòng) và resnet_metrics.csv trong runs/smoke/. Chưa đủ để chuyển sang huấn luyện chính thức.
- `python -m src.evaluate smoke` đọc thêm runs/smoke/cnn.pt. Có thể chỉ định --smoke-weights theo thứ tự CNN-A, ResNet-A, ResNet-B với ba tên tệp. Kiểm tra runs/smoke/check.csv đủ 72 dòng, metrics.csv cùng thư mục, rồi mở demo.ipynb. Chỉ bắt đầu huấn luyện chính thức khi ghép thử đạt.

## Ngày 4–5

1. `python -m src.evaluate val` nạp runs/<model>/best.pt (state_dict trực tiếp hoặc khóa state_dict), cần config.json bên cạnh. Với hai ResNet, mã kiểm tra cấu hình, SHA-256 khởi tạo do TV3 công bố, epoch tốt nhất và độ chính xác khi nạp lại. CNN-A cần đối chiếu thủ công. Kiểm tra runs/val/check.csv có 1.800 dòng và độ chính xác từng mạng khớp epoch tốt nhất trên 600 bản màu trong history.csv. Khi hòa lấy epoch sớm nhất. Nhóm xác nhận cấu hình, epoch, thứ tự lớp mèo/chó và lưu bản sao trọng số.
2. Sau xác nhận, `python -m src.evaluate lock --confirmed` ghi biên bản mã băm runs/val/lock.json. Bảng chia, cấu hình, trọng số hoặc dự đoán val thay đổi thì phải xác thực lại.
3. `python -m src.evaluate test` xuất results/predictions.csv và run.json. TV1 chạy `python -m src.audit_predictions` để kiểm tra 18.000 dòng, 2.000 mã test mỗi mạng và lập results/audit.csv. Chờ TV1 xác nhận.
4. `python -m src.evaluate report --confirmed` xuất results/metrics.csv, docs/04_results.md, figures/compare.png và release/Demo.html. Cờ xác nhận là thủ công. Giao cùng một bản kết quả cho TV1–3. Bước report chạy lại kiểm tra của TV1 và đối chiếu sáu chỉ số ResNet bằng mã TV3. Tiếp theo chạy `python -m src.compare_ab` để xuất bảng theo lớp và biểu đồ. Sau khi chạy lại test phải tạo lại báo cáo.

## Ngày 6–7 · Lời dẫn slide 7–8

- Slide 7. Đọc bảng trong báo cáo. So sánh ResNet-A trừ ResNet-B theo điểm phần trăm, đối chiếu độ chính xác nhóm thuận và đảo. Một cặp có thể giữ nguyên nhãn nhưng thay đổi mạnh xác suất mèo.
- Slide 8. Mở release/Demo.html khi tắt mạng. Đọc mã, nhãn thật, so sánh từng hàng từ xanh sang cam. Chỉ ra mạng đổi nhãn và mạng giữ nhãn nếu có. Nếu tất cả ổn định, nêu ca lệch xác suất lớn nhất. Nhắc rằng demo dùng dự đoán đã lưu. Có thể tra mã khác trong demo.ipynb với stage='test'.
- Kiểm tra lại hai ảnh thật và số liệu sau khi TV1 đóng gói. Không gửi kèm tệp giả dưới tên kết quả chính thức.

## Nhật ký ghép thử TV1 và TV3

Đã chạy python -m src.download_data và python -m src.audit_data. Đạt 4.300 cặp. Mã SHA-256 của runs/init.pt khớp TV3. Trên máy này, hai bộ trọng số CPU và nhật ký tương ứng nằm trong runs/smoke/cpu/. Khi cả hai tệp best.pt ở đường dẫn mặc định đều vắng, evaluate tự tìm tại đây. Có thể chạy lại ngay từ lệnh thứ ba. Hai lệnh đầu dành cho việc huấn luyện lại trong bản sao riêng vì chúng ghi đè config.json và history.csv của TV3 trong runs/smoke/. Bảng resnet_by_class.csv chứa kết quả chạy thử theo lớp.

```powershell
python -m src.train_resnet --model ResNet-A --smoke --workers 0
python -m src.train_resnet --model ResNet-B --smoke --workers 0
python -m src.evaluate smoke --resnet-only
python -c "from pathlib import Path; from src.demo import preview; Path('runs/smoke/Demo_ResNet.html').write_text(preview('resnet-smoke'),encoding='utf8')"
```

Mở runs/smoke/Demo_ResNet.html ngoại tuyến. Mỗi mạng chỉ học 1 epoch trên chính 8 ảnh train này. Các số ở đây chỉ kiểm tra luồng chạy. Cần thêm CNN-A của TV2 để ghép đủ 72 dòng, sau đó mới huấn luyện chính thức.

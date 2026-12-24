# TV1 · Dữ liệu và kiểm tra đầu ra

Chạy các lệnh từ gốc repo bằng Python 3.12 trong môi trường riêng. Dùng phiên bản CPU của PyTorch theo ghi chú trong requirements.txt nếu cần.

```sh
python -m pip install -r requirements.txt
python -m src.download_data
python -m src.audit_data
python -m src.data_figures
python -m unittest tests.test_data -v
```

Trình tải cần khoảng 1,5 GB trống sau khi cài thư viện. Lần đầu tải hai gói Oxford, đối chiếu checksum và chỉ giải nén ảnh, mặt nạ trong bảng chia cùng hai danh sách nhãn. Chạy lại sẽ bỏ qua các tệp đã có. Nếu kiểm tra báo tệp hỏng, di chuyển tệp đó ra ngoài data rồi chạy lại hai lệnh tải và kiểm tra.

## TV2, TV3 và TV4 dùng chung bộ đọc

```python
from src.common import load_config
from src.data import PetDataset
from torch.utils.data import DataLoader

cfg = load_config()
model = cfg["models"]["CNN-A"]  # hoặc ResNet-A, ResNet-B
args = dict(bg_column=model["bg_column"], image_size=model["image_size"])
train = PetDataset("train", **args)
val = PetDataset("val", **args)
ids, x, y, variants = next(iter(DataLoader(train, batch_size=8)))
print(ids, x.shape, y, variants)
smoke = PetDataset("train", smoke=True, **args)  # TV4, 8 mã × 3 phiên bản
```

Mỗi mẫu trả về mã ảnh phân biệt hoa thường, tensor float32 3 × H × W, nhãn 0 hoặc 1 và tên phiên bản. Train giữ thứ tự CSV. TV3 dùng 8 mẫu đầu của train để học thử. TV4 dùng smoke để lấy đúng 8 mã đó theo thứ tự original, blue, orange. Khi ghép dự đoán, dùng khóa model, image_id, variant. Chỉ tạo `PetDataset("test", **args)` để suy luận sau khi đã khóa cả ba mô hình.

## Nhật ký bàn giao

| Mã | Sản phẩm và kiểm tra | Bước còn lại |
|---|---|---|
| N1-1 | data/audit.csv có 4.300 dòng hợp lệ, 8 ảnh train ở data/examples. Các tệp này được sinh trên máy. | TV2–4 kiểm tra |
| N2-1 | src/data.py tương thích với make_dataset. Đã thử CNN ở mức lô đầu vào và chạy hai lệnh ResNet --smoke trên CPU, mỗi lượt 8 train và 16 val. | TV4 ghép với CNN-A để thử đủ 72 dự đoán |
| N3-1 | [Phần dữ liệu](01_data.md) và [biểu đồ](../figures/data.png) | TV2 ghép slide |
| N4-1 | [Mở đầu](00_intro.md) và [ảnh minh họa](../figures/pairs.png) | TV2 ghép slide |
| N5-1 | python -m src.audit_predictions kiểm tra 18.000 dòng, nhãn, xác suất và khóa của results/predictions.csv. Chỉ dùng results/audit.csv nếu lệnh vừa chạy thành công. | Chờ TV4 xuất dữ liệu thật |
| N6-1 | Ghép các mục 00_intro, 01_data, 02_cnn, 03_resnet, 04_results trong docs theo thứ tự, đối chiếu metrics.csv, xuất release/Bao_cao.pdf. | Chờ các mục 02–04 |
| N7-1 | Đối chiếu PDF, Slide.pptx và Demo.html. Kiểm tra README, mã nguồn, notebook, bảng chia, config, kết quả và liên kết trọng số ở môi trường mới trước khi tạo release/IT4653.zip. | Chờ nhóm hoàn thiện và tập bảo vệ |

### Gợi ý nói slide 1 và 2

1. Cho xem cặp ảnh Ragdoll. Nếu cùng một con mèo được dự đoán khác đi sau khi đổi nền, ta đo được độ nhạy với màu. Để kết luận, chúng em so sánh cả 2.000 cặp và độ chính xác trên ảnh gốc.
2. Chỉ vào hai thanh A rồi B. Cả hai cách đều dùng 1.000 nền mỗi màu. Khác biệt nằm ở cách phân bổ trong từng loài. Chúng em đổi đúng 800 nền và giữ nguyên con vật trước khi đổi cỡ ảnh.

### Nguồn

- [Oxford-IIIT Pet, Parkhi và cộng sự](https://www.robots.ox.ac.uk/~vgg/data/pets/) cung cấp ảnh, nhãn và mặt nạ. [Giấy phép CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) áp dụng cho dữ liệu và ảnh minh họa đã pha màu.
- [Torchvision OxfordIIITPet](https://github.com/pytorch/vision/blob/main/torchvision/datasets/oxford_iiit_pet.py) cung cấp checksum hai tệp tải trong src/download_data.py.

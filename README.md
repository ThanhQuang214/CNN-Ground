# Màu nền ảnh hưởng thế nào đến dự đoán chó và mèo của CNN?

Bài tập lớn IT4653: nghiên cứu và giảm hiện tượng học lối tắt (shortcut learning) trong phân loại ảnh. Nhóm pha màu nền ảnh Oxford-IIIT Pet rồi so ba mô hình:

| Mô hình | Kiến trúc | Màu nền khi huấn luyện |
|---|---|---|
| CNN-A | CNN nhỏ, học từ đầu | Lệch: 90% mèo nền xanh, 90% chó nền cam |
| ResNet-A | ResNet-18 ImageNet, tinh chỉnh `layer4` và FC | Lệch, giống CNN-A |
| ResNet-B | Giống hệt ResNet-A | Cân bằng: mỗi loài 50% xanh, 50% cam |

Báo cáo theo thứ tự: [mở đầu](docs/00_intro.md), [dữ liệu](docs/01_data.md), [CNN](docs/02_cnn.md), [ResNet](docs/03_resnet.md), [kết quả](docs/04_results.md).

## 1. Cài đặt

Cần **Python 3.12**. Mọi lệnh chạy từ thư mục gốc của repo.

```sh
git clone https://github.com/ThanhQuang214/CNN-Ground.git
cd CNN-Ground
python -m venv .venv
```

Kích hoạt môi trường: `.venv\Scripts\Activate.ps1` (Windows) hoặc `source .venv/bin/activate` (Linux, macOS). Sau đó chọn **một** cách cài:

```sh
# Máy chỉ có CPU
pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Windows có GPU NVIDIA (cần khoảng 4 GB, cộng 2,2 GB tệp tạm lúc cài)
pip install torch==2.16.0+cu132 torchvision==0.29.2+cu132 --extra-index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt

# Google Colab (không cần tạo .venv)
pip install -r requirements.txt
```

## 2. Dữ liệu và trọng số

```sh
python -m src.download_data   # tải Oxford-IIIT Pet, cần khoảng 1,5 GB trống
python -m src.audit_data      # phải in: PASS: 4300 pairs, 8 train previews
```

Trọng số hiện có trong dự án

| Tệp | Cách lấy |
|---|---|
| `runs/init.pt` | `python -m src.resnet`. Lệnh in mã SHA-256, phải bắt đầu bằng `de88c33d`. |
| `runs/CNN-A/best.pt` | Có trên main, epoch 7. |
| `runs/ResNet-A/best.pt` | Có trên main, epoch 5, SHA-256 bắt đầu bằng `3f4a7379`. |
| `runs/ResNet-B/best.pt` | Có trên main, epoch 3, SHA-256 bắt đầu bằng `acd2dc1b`. |

## 3. Kiểm tra

```sh
python -m unittest tests.test_data
python -m tests.test_resnet
python -m tests.test_train_resnet
python -m tests.test_compare_ab
```

## 4. Huấn luyện ResNet

```sh
python -m src.train_resnet --model ResNet-A --smoke   # chạy thử 8 ảnh, lưu ở runs/smoke/
python -m src.train_resnet --model ResNet-A
python -m src.train_resnet --model ResNet-B
python -m src.compare_ab                              # so cấu hình A/B, và kết quả nếu đã có
```

- Chỉ huấn luyện chính thức khi bản chạy thử của cả nhóm đủ 72 dòng.
- Huấn luyện A và B trên cùng một thiết bị.
- Trên Windows nên thêm `--workers 0`.

## 5. Tái tạo một dự đoán

Mở [run.ipynb](run.ipynb) bằng VS Code, Colab hoặc Jupyter (`pip install notebook`) và chạy các ô từ trên xuống. Khi có `results/predictions.csv`, notebook dự đoán lại một ảnh test và đối chiếu với CSV. Khi chưa có, notebook dùng trọng số chạy thử trong `runs/smoke/`.

## 6. Đánh giá theo cặp và demo

Xem [notebook demo](demo.ipynb), mặc định hiển thị hai ảnh kiểm thử từ `results/predictions.csv`. Các lệnh dưới đây dành cho lần chạy thử, chạy từ thư mục gốc sau khi có trọng số thử.

```sh
python -m unittest tests.test_pairs tests.test_tv4_integration
python -m src.evaluate smoke --resnet-only
python -m src.smoke_real --csv data/Oxford_Pet_4300.csv
python -m src.check_cnn_val
python -m src.evaluate smoke
```

Lệnh thứ hai đối chiếu sáu chỉ số với mã TV3 trên 48 dự đoán và ghi bảng theo lớp vào `runs/smoke/resnet_by_class.csv`. Chỉ lệnh cuối mới kiểm tra đủ 72 dự đoán. Dữ liệu chạy thử thuộc tập train.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `config.json` | Seed, thứ tự lớp, mã màu và siêu tham số của cả ba mô hình |
| `src/`, `tests/` | Mã nguồn và phép kiểm |
| `data/` | Bảng chia `Oxford_Pet_4300.csv`; ảnh tải về máy |
| `runs/` | Trọng số, cấu hình và lịch sử từng lần huấn luyện |
| `results/`, `figures/`, `docs/` | Kết quả, hình và báo cáo |

Dữ liệu: [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/), Parkhi và cộng sự (2012), giấy phép [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

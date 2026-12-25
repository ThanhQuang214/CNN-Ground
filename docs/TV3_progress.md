# TV3 – Nhật ký tiến độ

**Phụ trách:** ResNet-A, ResNet-B và môi trường chạy
**Kế hoạch:** [KE_HOACH_TV3.md](KE_HOACH_TV3.md)

Xong mỗi đầu việc thì thêm một mục theo mẫu ở cuối file. Trạng thái dùng đúng các giá trị của trang Tiến độ: Chưa làm / Đang làm / Vướng mắc / Đã xong. Chỉ ghi **Đã xong** sau khi người nhận đã mở tệp và xác nhận đạt tiêu chí.

## Bảng tổng

| Mã | Ngày | Việc | Trạng thái | Người nhận xác nhận |
|---|---|---|---|---|
| N1-3 | 1 | Môi trường, `config.json`, `runs/init.pt` | Đang làm (phần TV3 xong; chờ TV2, TV4 xác nhận) | |
| N2-3 | 2 | Kiểm tra hai cấu hình ResNet + chạy thử | Đang làm (phần TV3 xong, TV4 đã ghép đủ 72 dòng; chờ TV4 xác nhận) | |
| N3-3 | 3 | Huấn luyện ResNet-A | Đã xong (epoch 5, trọng số có trên main; chờ TV4 xác nhận) | |
| N4-3 | 4 | Huấn luyện ResNet-B, khóa cấu hình | Đã xong (epoch 3, hai cấu hình khớp, trọng số có trên main; chờ TV2, TV4 xác nhận) | |
| N5-3 | 5 | Kiểm tra tính công bằng giữa A và B, viết `03_resnet.md` | Đã xong (đã điền số test, có `figures/resnet.png`; chờ TV1, TV2 đọc lại) | |
| N6-3 | 6 | Kiểm thử lại trên môi trường sạch | Đã xong (đã thử bản CPU và GPU ở môi trường sạch; `run.ipynb` khớp `predictions.csv` thật) | |
| N7-3 | 7 | Kiểm tra khả năng tái lập bản nộp | Chưa làm | |

## Tham khảo

Ghi mọi đoạn code lấy hoặc phỏng theo mã trên git. Trong code cũng phải có comment `# Tham khảo: <link>` ngay trên đoạn đó.

| Link | Dùng ở file / hàm | Lấy gì |
|---|---|---|
| | | |

---

## 2026-12-22 – Lập kế hoạch

- Đọc bảng phân công, trang Bàn giao, trang Tiến độ, bản đề xuất, slide L3–L6 và bài tập B1, B2.
- Viết [KE_HOACH_TV3.md](KE_HOACH_TV3.md) gồm quy tắc code (mỗi file dưới 300 dòng, ghi link khi tham khảo git), 7 đầu việc N1-3 … N7-3 và các mốc phụ thuộc.
- Chưa viết dòng code nào.

## 2026-12-22 – N1-3: Chuẩn bị môi trường và trọng số chung

**Trạng thái:** Đang làm. Code xong và đã tự kiểm, đang chờ TV2 và TV4 mở tệp xác nhận.

**Tệp tạo hoặc sửa**

| File | Số dòng | Vai trò |
|---|---|---|
| `data/ src/ runs/ results/ figures/ docs/ release/` | – | 7 thư mục chung theo trang Bàn giao (ngày 1) |
| `config.json` | 23 | Cấu hình chung của cả nhóm: seed, thứ tự lớp, quy ước màu, siêu tham số 3 mạng |
| `requirements.txt` | 9 | Ghim phiên bản thư viện |
| `src/common.py` | 33 | `ROOT`, `load_config()`, `set_seed()`, `sha256()`. Dùng chung cho cả nhóm. |
| `src/resnet.py` | 62 | `build_resnet()`. Chạy `python -m src.resnet` để tạo `runs/init.pt`. |
| `runs/init.pt` | 44,8 MB | Trọng số khởi đầu chung của ResNet-A và ResNet-B |

**Code chạy thế nào**

- **`config.json`:** chép nguyên quy ước của trang Bàn giao để cả nhóm đọc cùng một chỗ.
  - `classes: ["cat","dog"]` khóa thứ tự lớp: mèo = 0, chó = 1.
  - `seed: 4653`.
  - Dữ liệu: mã màu `#2563EB` / `#F97316`, `color_weight` 0,75 (màu chiếm 75%), mã nền 2 trong mặt nạ, mean/std của ImageNet.
  - Phần `models` ghi cỡ ảnh, cột màu, số epoch và lr của từng mạng.
  - Mọi đường dẫn đều là đường dẫn tương đối.
  - Phần `CNN-A` chép từ Bàn giao. TV2 sửa lại nếu cần.
- **`src/common.py`:**
  - `ROOT`: thư mục gốc dự án, tính từ vị trí của file. Nhờ vậy chạy trên máy nào cũng đúng đường dẫn.
  - `set_seed()`: đặt seed cho `random`, `numpy`, `torch` (CPU và GPU) và bật `cudnn.deterministic`. Cách làm giống `seed_everything` của B2.
  - `sha256()`: tính mã băm của tệp. Dùng để chứng minh hai mạng nạp đúng cùng một tệp trọng số, và để khóa `best.pt` ở N4-3.
- **`src/resnet.py`:**
  - `build_resnet(pretrained)`: dựng `torchvision.models.resnet18`, thay `fc` bằng `nn.Linear(512, 2)`.
    - Ghi rõ `IMAGENET1K_V1` thay vì `DEFAULT`, để torchvision bản sau không âm thầm đổi trọng số.
    - Khi nạp `init.pt` hoặc `best.pt` thì gọi `pretrained=False` cho khỏi tải lại. TV4 dùng hàm này trong `evaluate.py`.
  - `main()`:
    - Đặt seed **trước** khi tạo FC mới, để lớp FC khởi tạo giống nhau mỗi lần chạy (cùng ý tưởng với `build_transfer_model` trong B2 §15).
    - Lưu `state_dict` vào `runs/init.pt` (Bàn giao quy định chỉ lưu state_dict).
    - Tự kiểm: nạp lại vào một mạng mới, cho tensor ngẫu nhiên 4×3×224×224 đi qua. Đầu ra phải có dạng (4, 2) và trùng khớp tuyệt đối với mạng gốc.
  - Chỉ in ASCII, vì console Windows (cp1252) báo lỗi khi in tiếng Việt có dấu.
- Phần đóng băng `layer1`–`layer3` và chia nhóm lr chưa làm ở đây. Hai việc này thuộc N2-3.

**Cách chạy**

Chạy từ thư mục gốc `CNN+Ground/`:

1. Tạo môi trường và cài thư viện:
   ```
   uv venv --python 3.12 .venv
   uv pip install --python .venv/Scripts/python.exe -r requirements.txt
   ```
   Máy chỉ có CPU thì cài torch theo dòng ghi chú trong `requirements.txt`.
2. Tạo `init.pt`:
   ```
   .venv/Scripts/python.exe -m src.resnet
   ```

Trên Colab: `pip install -r requirements.txt` rồi chạy `python -m src.resnet`.

**Kết quả kiểm tra**

- **Khóa phiên bản thư viện → đạt.**
  - Python 3.12.16, torch 2.16.0, torchvision 0.29.2, numpy 2.5.5, pillow 13.0.0, pandas 3.1.2, matplotlib 3.11.2.
  - `uv pip install -r requirements.txt --dry-run` báo "Would make no changes".
- **Khóa thứ tự lớp và seed → đạt** (`classes`, `seed` trong `config.json`).
- **Có một ResNet với FC mới để A và B cùng nạp → đạt.**
  - Tệp `runs/init.pt` có sha256 `de88c33d37d23169a20f635ada276729107e3f73a317f4a4e68b7511920b1073`.
  - Chạy lại 3 lần đều ra **đúng mã băm này**, nghĩa là seed cố định thật sự.
  - Nạp lại cho đầu ra (4, 2), khớp tuyệt đối.
- Số dòng code: `common.py` 33, `resnet.py` 62, đều dưới 300.

**Lưu ý**

- `.venv/` nằm ở gốc dự án nhưng **không chia sẻ và không đưa vào `release/`**: mỗi máy tự tạo.
- `init.pt` nặng 44,8 MB. TV2 và TV4 lấy qua Drive. Ở N3-3 và N4-3, ResNet-A và ResNet-B phải ghi đúng mã sha256 ở trên vào config.
- Lớp FC được khởi tạo trên CPU, nên chạy lại trên Colab **nhiều khả năng** cho cùng trọng số. **Chưa thử trên Colab.** Dù sao cả nhóm chỉ dùng chung một tệp `init.pt` này, không ai tự tạo lại.

**Tham khảo:** không dùng code từ git. Chỉ dùng API của torchvision và cách làm trong bài tập B2 §15.

**Bàn giao:** gửi TV2, TV4 bốn thứ: `config.json`, `requirements.txt`, `src/common.py`, `src/resnet.py`, kèm `runs/init.pt` (qua Drive, ghi đường dẫn vào cột L)

## 2026-12-22 – N2-3: Kiểm tra hai cấu hình ResNet (phần không cần dữ liệu)

**Trạng thái:** Đang làm.
- Đã đạt cả 3 tiêu chí trên trang Tiến độ khi kiểm bằng tensor ngẫu nhiên.
- Còn hai sản phẩm bàn giao: `src/train_resnet.py` và trọng số chạy thử `runs/smoke/` trên 8 ảnh train. Phần chạy thử phải chờ `src/data.py` của TV1 (N2-1).

**Tệp tạo hoặc sửa**

| File | Số dòng | Vai trò |
|---|---|---|
| `src/resnet.py` | 103 (trước đó 62) | Thêm `FROZEN`, `freeze_backbone()`, `set_train_mode()`, `param_groups()`, `load_init_model()` |
| `tests/test_resnet.py` | 89 | 3 phép kiểm ứng với 3 tiêu chí của N2-3 |

**Code chạy thế nào**

- **`FROZEN = ("conv1", "bn1", "layer1", "layer2", "layer3")`:** danh sách khối đóng băng, ghi ở một chỗ duy nhất để mọi hàm dùng chung.
  - `maxpool`, `relu`, `avgpool` không có tham số nên không cần liệt kê.
- **`freeze_backbone(model)`:** đặt `requires_grad=False` cho các khối trong `FROZEN`, nên optimizer không cập nhật chúng nữa.
- **`set_train_mode(model)`:** điểm dễ sai nhất. Gọi hàm này **thay cho `model.train()`** ở mỗi epoch.
  - Chỉ tắt gradient thì **chưa đủ**: ở chế độ train, BatchNorm vẫn tự cập nhật `running_mean`/`running_var` theo từng lô ảnh.
  - Vì vậy sau `model.train()`, hàm đưa các khối trong `FROZEN` về `.eval()` để thống kê ImageNet được giữ nguyên.
  - Khớp với quy ước "đóng băng trọng số **và** thống kê BatchNorm" của trang Bàn giao. Ý tưởng `freeze_bn` lấy từ B2 §15.
  - BN của `layer4` vẫn học bình thường vì `layer4` được fine-tune.
- **`param_groups(model, model_cfg)`:** trả hai nhóm cho Adam.
  - `layer4` học với lr 1e-4, FC học với lr 1e-3, đọc từ `config.json`, không viết cứng trong code.
  - `layer4` học chậm hơn để không phá các đặc trưng ImageNet. FC mới khởi tạo nên cần học nhanh hơn.
- **`load_init_model(cfg, model_name)`:** dựng mạng, nạp `runs/init.pt` chung, rồi đóng băng.
  - ResNet-A và ResNet-B đều đi qua hàm này, nên chắc chắn khởi đầu giống nhau.
  - Nếu thiếu `init.pt`, hàm báo lỗi và chỉ cách tạo.
- **Ba phép kiểm trong `tests/test_resnet.py`:**
  1. **`test_same_init`:** A và B nạp ra cùng trọng số ở mọi tensor. Hai cấu hình trong `config.json` chỉ khác đúng `bg_column`.
  2. **`test_only_layer4_and_fc_update`:**
     - Kiểm tra trước khi học: optimizer có đúng hai mức lr theo config, và chứa đúng các tham số đang bật gradient.
     - Chạy 2 bước Adam trên lô ngẫu nhiên 4×3×224×224, rồi so từng tham số: **mọi** tham số của `layer4`/`fc` đổi, mọi tham số khác giữ nguyên.
     - **Mọi tensor** của phần đóng băng cũng giữ nguyên, kể cả `running_mean`, `running_var`, `num_batches_tracked`.
  3. **`test_frozen_bn_needs_eval`:** phép đối chứng. Nếu chỉ tắt gradient rồi gọi `model.train()` thường, `layer3.0.bn1.running_mean` **bị đổi**.
     - Điều này chứng minh `set_train_mode` là cần thiết.
     - Nó cũng cho thấy phép kiểm số 2 thật sự bắt được lỗi, chứ không phải lúc nào cũng qua.

**Cách chạy**

Chạy từ thư mục gốc. Cần có `runs/init.pt`, nếu chưa có thì chạy `python -m src.resnet` trước.
```
.venv/Scripts/python.exe -m tests.test_resnet
```

**Kết quả kiểm tra** (CPU, khoảng 16 giây)

```
PASS test_same_init
  params: total 11,177,538 | trainable (layer4 + fc) 8,394,754
PASS test_only_layer4_and_fc_update
PASS test_frozen_bn_needs_eval
```

- **A và B khởi đầu giống nhau → đạt.**
- **Chỉ `layer4` và FC được cập nhật → đạt.**
- **BN ở khối đóng băng không đổi → đạt.**
- Tham số: tổng 11.177.538, được học 8.394.754 (75,1%). Dùng con số này cho bảng ở slide 5–6.
- Chạy lại `python -m src.resnet` vẫn cho `init.pt` có sha256 `de88c33d…1073`, tức là việc sửa code không làm đổi khởi tạo.
- Số dòng: `resnet.py` 103, `test_resnet.py` 89, đều dưới 300.

**Tham khảo:** không dùng code từ git. Chỉ dùng API của torchvision và cách làm `freeze_bn` trong bài tập B2 §15.

**Bàn giao:**
- Gửi TV4 `src/resnet.py` và `tests/test_resnet.py`. TV4 nạp trọng số bằng `load_trained("runs/<model>/best.pt")` trong `evaluate.py`. Hàm này được thêm ở bước tiếp theo.
- Trọng số chạy thử sẽ gửi sau, khi có `data.py`.

## 2026-12-22 – N2-3 (tiếp): `src/train_resnet.py`

**Trạng thái:** Đang làm.
- Đã viết xong script huấn luyện và kiểm trên dữ liệu giả.
- Còn một bước: chạy `--smoke` trên 8 ảnh train thật để tạo trọng số chạy thử cho TV4. Bước này phải chờ `src/data.py` của TV1 (N2-1).
- Script này cũng là công cụ cho N3-3 (ResNet-A) và N4-3 (ResNet-B), nên hai việc đó không phải viết thêm code.

**Tệp tạo hoặc sửa**

| File | Số dòng | Vai trò |
|---|---|---|
| `src/train_resnet.py` | 159 | Huấn luyện, đánh giá trên các bản màu của val, chọn epoch, lưu `best.pt` / `history.csv` / `config.json` |
| `src/resnet.py` | 110 (trước đó 103) | Thêm `load_trained(path)` để nạp `init.pt` hoặc `best.pt` về CPU |
| `tests/test_train_resnet.py` | 69 | Chạy `train()` của A và B trên bộ dữ liệu giả `FakePets` |

**Code chạy thế nào**

- **`make_dataset(split, bg_column, image_size)`:** **chỗ duy nhất** gọi tới `src/data.py` của TV1.
  - Theo Bàn giao, mỗi mẫu là `(image_id, ảnh float32 3×H×W, y_true, variant)`.
  - Tên lớp `PetDataset` và các tham số là **đoán trước**, có ghi chú `shortcut:` trong code. Khi TV1 chốt `data.py` thì chỉ cần sửa dòng này.
  - Nếu chưa có `data.py`, script báo rõ là đang thiếu file của TV1 (N2-1).
- **`train_one_epoch()`:**
  - Gọi `set_train_mode()` thay cho `model.train()`, để BN của phần đóng băng giữ nguyên.
  - Dừng ngay nếu loss không còn là số hữu hạn, giống B2 Bài E.
  - Trả về danh sách `image_id` theo đúng thứ tự đã học, để ghi lại "thứ tự dữ liệu" như N3-3 yêu cầu.
- **`evaluate()`:** chỉ tính loss và acc trên bản `blue` / `orange`.
  - Nếu bộ đọc của TV1 có trả thêm bản `original` thì tự bỏ qua, nên luôn đúng tiêu chí "600 bản màu của val".
  - Trả thêm số mẫu đã tính. Khi chạy thật, nếu số này khác 600 thì script dừng ngay sau epoch 1, không để chạy hết rồi mới phát hiện.
- **`train()`:**
  - Đặt seed 4653, nạp `init.pt` qua `load_init_model()`, tạo Adam với hai nhóm lr.
  - **Thứ tự dữ liệu cố định:** `DataLoader` xáo trộn bằng `torch.Generator` có seed 4653. A và B có cùng danh sách ảnh nên học ảnh theo **cùng một thứ tự**, chỉ khác màu nền. Mã băm thứ tự của từng epoch ghi vào `data_order_sha256`.
  - **Chọn epoch:** chỉ cập nhật `best` khi `val_acc` **lớn hơn hẳn** (`>`), nên khi hòa vẫn giữ epoch sớm hơn, đúng quy ước Bàn giao.
  - **Lưu trữ:**
    - `best.pt`: chuyển trọng số về CPU trước khi lưu, để máy không có GPU vẫn nạp được.
    - `history.csv`: ghi lại sau **mỗi** epoch, phòng khi Colab ngắt phiên.
  - **Tự kiểm cuối:** nạp lại `best.pt` vào một mạng mới. Val acc phải đúng bằng con số của epoch đã chọn.
  - **`config.json` của mỗi lượt** gồm những gì Bàn giao và N3-3 yêu cầu: cỡ ảnh, lớp, seed, lr `layer4` / FC, epoch được chọn, val acc / loss, các khối đóng băng, sha256 của `init.pt`, mã băm thứ tự dữ liệu, phiên bản torch, thiết bị.
- **`main()`:**
  - Chạy thật: kiểm tra tập train có đủ 2.000 ảnh, rồi lưu vào `runs/<model>/`.
  - Chạy với `--smoke`: lấy 8 ảnh train, 16 mẫu val, 1 epoch, lưu riêng vào `runs/smoke/<model>/`. Theo Bàn giao, chạy thử không đụng tới test.
- **`load_trained(path)`** (thêm vào `resnet.py`): dựng mạng rồi nạp state_dict với `map_location="cpu"`. `load_init_model()`, phần tự kiểm cuối, và sau này TV4 / N6-3 đều dùng hàm này.

**Cách chạy** (từ thư mục gốc)
```
.venv/Scripts/python.exe -m tests.test_train_resnet                     # kiểm trên dữ liệu giả
.venv/Scripts/python.exe -m src.train_resnet --model ResNet-A --smoke   # khi đã có data.py
.venv/Scripts/python.exe -m src.train_resnet --model ResNet-A           # N3-3
.venv/Scripts/python.exe -m src.train_resnet --model ResNet-B           # N4-3
```
Trên Colab bỏ phần `.venv/Scripts/`, chỉ cần `python -m ...`. Tham số `--workers` mặc định là 2.

**Kết quả kiểm tra**

- `tests.test_train_resnet` dùng dữ liệu giả: train 12 ảnh, val 6 ảnh × (original, blue, orange), 3 epoch, chạy cho cả A lẫn B → **PASS**.
  - Ra đủ `best.pt`, `history.csv` (đúng 5 cột, 3 dòng) và `config.json` (khớp với giá trị hàm trả về).
  - Bản `original` bị bỏ qua: số mẫu val được tính là 12, đúng bằng 6 ảnh × 2 màu.
  - **Quy tắc hòa:** val acc bằng nhau ở cả 3 epoch (0,6667), và code chọn **epoch 1**, đúng quy tắc lấy epoch sớm nhất.
  - **A và B trên cùng dữ liệu cho kết quả trùng khớp ở mọi trường của config**, trừ `model` và `bg_column`. Nghĩa là cùng seed, cùng `init.pt`, cùng thứ tự dữ liệu sẽ cho cùng kết quả, đúng điều kiện công bằng của N4-3.
- Phần tự kiểm cuối của `train()` (nạp lại `best.pt`, val acc khớp) qua ở mọi lượt chạy.
- Chạy với `--workers 2` trên Windows vẫn ổn. Loss epoch 1 trùng với khi chạy 0 worker, tức là thứ tự dữ liệu không phụ thuộc số worker.
- Chạy `--smoke` khi chưa có `data.py` → báo lỗi rõ "src/data.py from TV1 (N2-1) is missing", đúng như mong muốn.
- `tests.test_resnet` vẫn PASS cả 3 phép. `init.pt` vẫn có sha256 `de88c33d…1073`.
- Số dòng: `train_resnet.py` 159, `resnet.py` 110, `test_train_resnet.py` 69, đều dưới 300.

**Chưa kiểm**
- Chưa chạy trên dữ liệu Oxford thật vì chưa có `data.py`.
- Chưa chạy trên GPU hay Colab.
- Thời gian huấn luyện thật chưa biết.

**Tham khảo:** không dùng code từ git. Vòng lặp huấn luyện và phần kiểm loss hữu hạn theo cách làm của B2 Bài E; ý tưởng `freeze_bn` theo B2 §15.

**Bàn giao:** chưa. Khi có `data.py` thì chạy `--smoke` cho A và B, rồi gửi TV4 `runs/smoke/ResNet-A/best.pt` và `runs/smoke/ResNet-B/best.pt` để ghép đủ 72 dòng (N2-4).

## 2026-12-24 – N2-3 (tiếp): Chạy thử trên ảnh Oxford thật

**Trạng thái:** Đang làm. Phần của TV3 đã xong, còn gửi trọng số chạy thử cho TV4 và chờ xác nhận.

**Tệp tạo hoặc sửa**

| File | Số dòng | Vai trò |
|---|---|---|
| `src/train_resnet.py` | 158 (trước đó 159) | Bỏ ghi chú "đoán trước" trong `make_dataset()`, vì `PetDataset` của TV1 khớp đúng tên và tham số |
| `runs/smoke/ResNet-A/`, `runs/smoke/ResNet-B/` | – | Mỗi thư mục có `best.pt` (44,8 MB), `config.json`, `history.csv` |

**Code chạy thế nào**
- `--smoke` lấy 8 ảnh đầu của train và 16 mẫu đầu của val (8 ảnh × 2 màu), học 1 epoch, không đụng tới test.
- 8 ảnh vừa một lô 32, nên mỗi mạng chỉ cập nhật trọng số **một lần**.

**Cách chạy**
```
.venv/Scripts/python.exe -m src.download_data
.venv/Scripts/python.exe -m src.audit_data
.venv/Scripts/python.exe -m unittest tests.test_data -v
.venv/Scripts/python.exe -m src.train_resnet --model ResNet-A --smoke --workers 0
.venv/Scripts/python.exe -m src.train_resnet --model ResNet-B --smoke --workers 0
```

**Kết quả kiểm tra** (CPU)
- Dữ liệu: đủ 4.300 cặp ảnh và mặt nạ hợp lệ. `tests.test_data` qua cả 5 phép.
- Hai config chỉ khác `model`, `bg_column` và kết quả val. `init_sha256` và mã băm thứ tự dữ liệu giống nhau.
- So `best.pt` với `init.pt`: cả hai mạng chỉ đổi `layer4` và `fc`. Phần đóng băng giữ nguyên, kể cả thống kê BN.

| Mạng | val acc (16 mẫu) | sha256 của `best.pt` |
|---|---|---|
| ResNet-A | 0,4375 | `4cdd9b75…03b4` |
| ResNet-B | 0,5625 | `f9e628c4…b3b2` |

- Val acc ở đây **không dùng để so sánh A với B**: chỉ có 16 mẫu và một bước cập nhật.

**Chưa kiểm:** chưa chạy trên GPU hay Colab, chưa đo thời gian huấn luyện thật.

**Tham khảo:** không dùng code từ git.

**Bàn giao:** chưa gửi. Cần gửi TV4 hai tệp `best.pt` trong `runs/smoke/` qua Drive (git bỏ qua `*.pt`) để ghép 72 dòng (N2-4).

## 2026-12-24 – N5-3 (chuẩn bị): So sánh A/B và bản nháp báo cáo

**Trạng thái:** Đang làm. Viết trước phần không cần kết quả test. Chưa có số liệu thật nào.

**Tệp tạo hoặc sửa**

| File | Số dòng | Vai trò |
|---|---|---|
| `src/compare_ab.py` | 131 | So hai config, tính chỉ số theo lớp, đối chiếu `metrics.csv`, vẽ `figures/resnet.png` |
| `tests/test_compare_ab.py` | 72 | Kiểm trên 4 ảnh giả có đáp án tính tay |
| `docs/03_resnet.md` | 58 | Bản nháp báo cáo, các ô ghi "chờ N…" sẽ điền sau |

**Code chạy thế nào**
- `compare_configs()`: A và B chỉ được khác `model`, `bg_column`, `selected_epoch`, `val_acc`, `val_loss`. Khác seed, lr, `init_sha256`, thứ tự dữ liệu hay thiết bị thì dừng. Dùng được ngay ở N4-3, khi chưa có `predictions.csv`.
- `summary()`: tính 6 chỉ số theo đúng định nghĩa của Bàn giao. Dừng nếu một ảnh thiếu bản hoặc trùng khóa.
- `by_class()`: gọi `summary()` cho cả hai lớp, rồi riêng mèo và chó.
- `check_metrics()`: so với `metrics.csv` của TV4, cho lệch tối đa 1e-4 vì CSV có thể làm tròn 4 chữ số.
- `draw()`: tím là A, xanh lá là B. Không dùng xanh dương và cam vì hai màu đó đang chỉ màu nền.

**Cách chạy**
```
.venv/Scripts/python.exe -m tests.test_compare_ab
.venv/Scripts/python.exe -m src.compare_ab
```

**Kết quả kiểm tra**
- `tests.test_compare_ab` qua cả 3 phép: chỉ số khớp đáp án tính tay; bắt được thiếu bản, trùng khóa, lệch `metrics.csv`, và config khác seed, khác thứ tự dữ liệu hoặc sai cột màu.

**Tham khảo:** không dùng code từ git. Bài báo [ResNet](https://arxiv.org/abs/1512.03385) được dẫn trong `03_resnet.md`.

### Nội dung slide 5–6 (gửi TV2)

**Slide 5. ResNet-18: học lại phần cuối**
- ResNet-18 ImageNet, thay lớp cuối bằng FC 512 → 2.
- Đóng băng conv1 đến layer3, gồm cả thống kê BatchNorm.
- layer4 học với lr 0,0001, FC với lr 0,001. Học 8,39 triệu trong 11,18 triệu tham số (75,1%).
- Chọn epoch theo 600 bản màu của val: A lấy epoch 5 (97,67%), B lấy epoch 3 (99,00%).

*Gợi ý nói:* Chúng em giữ đặc trưng tổng quát từ ImageNet và chỉ học lại phần cuối. FC mới khởi tạo nên học nhanh hơn 10 lần.

**Slide 6. A và B chỉ khác cách gán màu nền**
- Giống nhau: trọng số khởi đầu, 2.000 ảnh và thứ tự học, seed 4653, Adam, lô 32, tối đa 5 epoch.
- Khác nhau: màu nền của 800 ảnh. A lệch 900/100, B cân bằng 500/500.
- Hình: `figures/resnet.png` (chờ N5-4).
- Số tạm trên val, ghi rõ chữ "val" nếu dùng: đổi nhãn A 14/300, B 2/300; đảo màu A 95,33%, B 98,67%. Thay bằng số test khi có `metrics.csv`.

*Gợi ý nói:* Mọi thứ khác được giữ cố định, nên chênh lệch giữa A và B phản ánh cách gán màu, trong giới hạn của một lần chạy.

## 2026-12-24 – N1-3 (bổ sung): PyTorch bản GPU

**Trạng thái:** Đang làm. Máy TV3 đã chạy được trên RTX 3050 Laptop 4 GB.

**Tệp tạo hoặc sửa:** `requirements.txt` thêm một dòng ghi chú cách cài bản GPU. Phiên bản ghim không đổi.

**Cách chạy**
```
uv pip install --python .venv/Scripts/python.exe --extra-index-url https://download.pytorch.org/whl/cu132 "torch==2.16.0+cu132" "torchvision==0.29.2+cu132" -r requirements.txt
```
- Không dùng `--no-deps`: bản này tách thư viện CUDA thành gói riêng, thiếu chúng thì torch không nạp được.
- Mạng chậm thì đặt `UV_HTTP_TIMEOUT=300` và `UV_CONCURRENT_DOWNLOADS=3` trước khi cài.

**Kết quả kiểm tra**
- `test_resnet`, `test_train_resnet`, `test_compare_ab`, `test_data` đều qua.
- Smoke trên GPU: val acc giống bản CPU (A 0,4375, B 0,5625), loss lệch ở chữ số thứ tư. Chạy lại ResNet-A hai lần cho trọng số giống hệt nhau. Các tệp trong `runs/smoke/` vẫn là bản CPU ở mục trước.
- Đo với ResNet-A, lô 32, ảnh 224 × 224, 30 lô train:

| `--workers` | Giây mỗi lô (20 lô sau) | 10 lô đầu, gồm khởi động |
|---:|---:|---:|
| 0 | 0,85 | 8 giây |
| 2 | 0,47 | 42 giây |
| 4 | 0,31 | 93 giây |

- VRAM cao nhất: 353 MiB đang dùng, 552 MiB được giữ chỗ.
- **Dùng `--workers 0` trên máy này.** Nhiều worker chạy nhanh hơn nhưng phải khởi động lại ở mỗi epoch, cho cả train và val. Ước tính khoảng 6 phút mỗi mạng (5 epoch × 82 lô).
- A và B phải huấn luyện trên cùng thiết bị. `compare_ab.py` báo lỗi nếu `device` khác nhau.

**Chưa kiểm:** chưa chạy trọn 5 epoch, vì N2-4 chưa đủ 72 dòng.

## 2026-12-24 – N6-3 (chuẩn bị): README, notebook và môi trường sạch

**Trạng thái:** Đang làm. Đã thử toàn bộ quy trình bằng trọng số chạy thử. Còn đối chiếu với `best.pt` và `predictions.csv` thật.

**Tệp tạo hoặc sửa**

| File | Số dòng | Vai trò |
|---|---|---|
| `README.md` | 88 | Cài đặt CPU / GPU / Colab, tải dữ liệu, chạy test, huấn luyện |
| `run.ipynb` | 5 ô | Nạp trọng số, dự đoán lại một ảnh, đối chiếu với CSV |
| `src/common.py` | 36 (trước đó 33) | `set_seed()` tắt thêm TF32 |
| `docs/TV3_hoi_dap.md` | 66 | Trả lời 7 câu hỏi bảo vệ trong kế hoạch và 3 câu hỏi thêm |

**Code chạy thế nào**
- **`run.ipynb`** tự chọn chế độ:
  - Có `results/predictions.csv`: nạp `runs/<model>/best.pt`, dự đoán một ảnh test. `y_pred` phải trùng, `p_cat` lệch không quá 1e-4.
  - Chưa có: dùng `runs/smoke/` và ảnh train, không đụng tới test.
- **Tắt TF32 trong `set_seed()`:** TF32 là chế độ GPU tính nhanh với độ chính xác thấp hơn. Để mặc định thì cùng một trọng số cho `p_cat` trên GPU lệch CPU tới 2,5e-4, vượt ngưỡng 1e-4. Tắt đi còn khoảng 3e-7.

**Kết quả kiểm tra**
- Môi trường sạch (Windows, Python 3.12, bản CPU, thư mục mới chỉ có tệp trong git, ảnh và trọng số chạy thử chép sang):
  - Cài theo README được. `init.pt` tạo lại đúng mã `de88c33d…1073`.
  - `audit_data` và 4 bộ test đều qua. `run.ipynb` chạy hết các ô.
- Chế độ đối chiếu của notebook, thử bằng CSV giả từ ảnh train: qua khi khớp; bắt được `p_cat` lệch 0,001, sai `y_pred` và thiếu bản.
- ResNet-A và ResNet-B dự đoán đủ 48 dòng (8 ảnh × 3 bản × 2 mạng), CPU và GPU cho cùng `y_pred`.
- Sau khi tắt TF32: 4 bộ test vẫn qua, chạy lặp lại vẫn cho trọng số giống hệt, tốc độ không giảm (0,76 giây mỗi lô).

**Chưa kiểm:** Colab, Linux, cài bản GPU ở môi trường mới, và nhờ thành viên khác làm theo README (N7-3).

**Tham khảo:** không dùng code từ git.

**Bàn giao**
- **TV4:** gọi `set_seed(cfg["seed"])` ở đầu `evaluate.py`. Nếu không, `p_cat` tính trên GPU có thể lệch quá 1e-4 khi kiểm lại trên CPU.
- **TV1:** `best.pt` của ResNet-A và ResNet-B đã có trên main (2026-12-25), không cần link tải.

## 2026-12-24 – N3-3 và N4-3: Huấn luyện ResNet-A, ResNet-B và khóa hai cấu hình

**Trạng thái:** Đang làm. Huấn luyện và tự kiểm đã xong. Trọng số đã đưa lên main ngày 2026-12-25. Còn chờ TV2, TV4 xác nhận.

**Điều kiện trước:** N2-4 đã đạt. `runs/smoke/check.csv` của TV4 có đủ 72 dòng, không trùng khóa, nhãn khớp bảng chia.

**Tệp tạo hoặc sửa**

| File | Vai trò |
|---|---|
| `runs/ResNet-A/`, `runs/ResNet-B/` | Mỗi thư mục có `best.pt`, `config.json`, `history.csv` |
| `docs/03_resnet.md` | Điền bảng epoch được chọn |
| `README.md` | Ghi mã băm trọng số ResNet, sửa đường dẫn CNN-A và bỏ link `TV4.md` đã hỏng |

**Cách chạy** (hai lượt chạy song song trên RTX 3050, không sửa code)
```
.venv/Scripts/python.exe -m src.train_resnet --model ResNet-A --workers 0
.venv/Scripts/python.exe -m src.train_resnet --model ResNet-B --workers 0
.venv/Scripts/python.exe -m src.compare_ab
```

**Kết quả trên 600 bản màu của val**

| Mạng | Epoch được chọn | Val acc | Val loss | SHA-256 của `best.pt` |
|---|---:|---:|---:|---|
| ResNet-A | 5 | 97,67% | 0,0693 | `3f4a7379a86b41415e770c6788d0120301090a1f69aed4292048d3fa989f1b94` |
| ResNet-B | 3 | 99,00% | 0,0475 | `acd2dc1b08bb82e125aed0c2135159c4b1c11540eabdbd8d1b4fb8cfb03c2487` |

- ResNet-B hòa giữa epoch 3 và 5 (cùng 99,00%), nên lấy epoch 3 theo quy tắc của Bàn giao.

**Kết quả kiểm tra**
- `compare_ab`: hai cấu hình chỉ khác tên, cột màu, epoch được chọn và kết quả val. `init_sha256` và thứ tự ảnh của cả 5 epoch giống nhau.
- So `best.pt` với `init.pt`: chỉ `layer4` và `fc` thay đổi, phần đóng băng giữ nguyên kể cả BatchNorm.
- Nạp lại `best.pt` trên GPU và CPU đều cho đúng val acc trong `config.json`.

**Đọc thử theo cặp trên val** (300 ảnh, để tham khảo, không thay cho số liệu test)

| Mạng | Thuận màu | Đảo màu | Đổi nhãn | Chênh `p_cat` trung bình |
|---|---:|---:|---:|---:|
| ResNet-A | 100,00% | 95,33% | 14/300 (4,67%) | 0,0436 |
| ResNet-B | 99,33% | 98,67% | 2/300 (0,67%) | 0,0084 |

- ResNet-A sai nhiều hơn khi đảo màu và đổi nhãn nhiều hơn ResNet-B, đúng hướng của giả thuyết. Mỗi mạng mới chạy một seed, nên chờ test rồi mới kết luận.

**Tham khảo:** không dùng code từ git.

**Bàn giao:** hai tệp `best.pt` nằm trên main từ 2026-12-25 (thêm bằng `git add -f` vì git bỏ qua `*.pt`). TV4 `git pull` rồi chạy N4-4. Từ đây không huấn luyện lại hoặc sửa hai thư mục này.

## 2026-12-24 – N6-3 (tiếp): Thử cài bản GPU ở môi trường sạch

**Trạng thái:** Đang làm. Cài và chạy đều đạt. Còn đối chiếu một dự đoán với `predictions.csv` thật.

**Cách làm:** clone repo vào thư mục mới trên ổ D, tạo `.venv` bằng `python -m venv`, cài đúng lệnh "Windows có GPU NVIDIA" trong README. Ảnh và trọng số chép từ dự án sang, không tải lại. Thử xong đã xóa toàn bộ thư mục.

**Kết quả kiểm tra** (Windows, Python 3.12.16, RTX 3050)
- Cài mất khoảng 17 phút, phần lớn là tải. Bản nhận được: torch 2.16.0+cu132, torchvision 0.29.2+cu132, dùng được GPU.
- `python -m src.resnet` tạo lại `init.pt` đúng mã `de88c33d…1073`.
- `audit_data`, `test_data`, `test_pairs`, `test_tv4_integration`, `test_resnet`, `test_train_resnet`, `test_compare_ab` đều qua. `compare_ab` xác nhận cấu hình A/B chính thức khớp.
- `run.ipynb` (chế độ chạy thử) và `demo.ipynb` chạy hết các ô.

**Chưa kiểm:** Colab, Linux, `download_data` trên bản sạch này, và `run.ipynb` ở chế độ chính thức (chờ N5-4).

**Lưu ý:** lúc cài cần thêm khoảng 2,2 GB cho tệp tạm. Muốn ổ C không bị chiếm chỗ thì đặt `TEMP`, `TMP` sang ổ khác và `PIP_NO_CACHE_DIR=1`.

## 2026-12-24 – Chạy thử bước val của TV4 (hỗ trợ N4-4)

**Trạng thái:** Chỉ là chạy thử, chưa khóa mô hình và chưa đụng tới test. Biên bản val chính thức vẫn do TV4 lập.

**Cách chạy**
```
.venv/Scripts/python.exe -m src.evaluate val
```

**Kết quả kiểm tra**
- Đủ 1.800 dòng (3 mạng × 300 ảnh × 2 màu). Cấu hình, epoch được chọn và val acc của cả ba mạng khớp với tệp đã lưu.

| Mạng | Val acc | Thuận màu | Đảo màu | Đổi nhãn |
|---|---:|---:|---:|---:|
| CNN-A | 50,33% | 100,00% | 0,67% | 298/300 |
| ResNet-A | 97,67% | 100,00% | 95,33% | 14/300 |
| ResNet-B | 99,00% | 99,33% | 98,67% | 2/300 |

- CNN-A gần như chỉ dựa vào màu nền: đổi màu là đổi nhãn ở 298/300 ảnh. CNN-A khác kiến trúc và khởi tạo nên chỉ dùng để tham khảo.
- Hai tệp sinh ra (`check.csv`, `validated.json`) đã chuyển khỏi `runs/val/` để không lẫn với bản của TV4.

**Bàn giao cho TV4**
- Chạy `val`, `lock`, `test`, `report` trên **cùng một máy và cùng một bản clone**. Bước khóa so mã băm của cả tệp văn bản, mà trên Windows git có thể đổi kiểu xuống dòng: ở máy TV3, `Oxford_Pet_4300.csv` là CRLF còn trong git là LF.

## 2026-12-25 – N4-4: Xác thực và khóa ba mô hình (làm thay TV4)

**Trạng thái:** Đã khóa trên máy TV3. Chưa chạy test.

**Tệp tạo ra**

| File | Vai trò |
|---|---|
| `runs/val/check.csv` | 1.800 dự đoán val: 3 mạng × 300 ảnh × 2 màu |
| `runs/val/validated.json` | Mã băm đầu vào ngay sau khi val đạt |
| `runs/val/lock.json` | Biên bản khóa: SHA-256 của 12 tệp |

**Cách chạy**
```
.venv/Scripts/python.exe -m src.evaluate val
.venv/Scripts/python.exe -m src.evaluate lock --confirmed
```

**Kết quả kiểm tra**
- Mỗi mạng đủ 300 cặp. Epoch được chọn và val acc khớp `config.json`, `history.csv`.

| Mạng | Val acc | Đúng thuận màu | Đúng đảo màu | Đổi nhãn |
|---|---:|---:|---:|---:|
| CNN-A | 50,33% | 300/300 | 2/300 | 298/300 |
| ResNet-A | 97,67% | 300/300 | 286/300 | 14/300 |
| ResNet-B | 99,00% | 298/300 | 296/300 | 2/300 |

**Lưu ý**
- Không sửa bảng chia, `config.json`, `runs/val/check.csv` và `best.pt`, `config.json`, `history.csv` của ba mạng. Đổi một tệp thì bước test sẽ dừng.
- Biên bản dùng đường dẫn kiểu Windows và mã băm theo kiểu xuống dòng trên máy này, nên chạy `test` và `report` ở chính thư mục này.

## 2026-12-25 – N5-4 và N5-1: Chạy test và soát 18.000 dòng (làm thay TV4, TV1)

**Trạng thái:** Đã chạy test một lần bằng ba mô hình đã khóa. Từ đây không chỉnh mô hình.

**Tệp tạo ra**

| File | Vai trò |
|---|---|
| `results/predictions.csv` | 18.000 dự đoán: 3 mạng × 2.000 ảnh × 3 phiên bản |
| `results/run.json` | Mã băm của tệp dự đoán và biên bản khóa đã dùng |
| `results/audit.csv` | Kết quả soát: 9 tổ hợp, mỗi tổ hợp đủ 2.000 mã |
| `results/metrics.csv` | Sáu chỉ số của từng mạng |
| `docs/04_results.md`, `figures/compare.png`, `release/Demo.html` | Sinh tự động từ các số trên |

**Cách chạy**
```
.venv/Scripts/python.exe -m src.evaluate test
.venv/Scripts/python.exe -m src.evaluate report --confirmed
```

**Kết quả kiểm tra**
- 18.000 dòng, không trùng khóa, không lẫn ảnh ngoài tập test, nhãn khớp bảng chia. Tính lại sáu chỉ số bằng pandas ra cùng số.

| Mạng | Ảnh gốc | Ảnh màu | Thuận màu | Đảo màu | Đổi nhãn |
|---|---:|---:|---:|---:|---:|
| CNN-A | 49,30% | 50,075% | 99,85% | 0,30% | 1.991/2.000 (99,55%) |
| ResNet-A | 98,35% | 97,325% | 99,60% | 95,05% | 91/2.000 (4,55%) |
| ResNet-B | 98,15% | 98,075% | 98,35% | 97,80% | 25/2.000 (1,25%) |

- A trừ B: +3,30 điểm phần trăm về tỷ lệ đổi nhãn. 74 ảnh chỉ A đổi nhãn, 8 ảnh chỉ B đổi, 17 ảnh cả hai cùng đổi.
- Mỗi mạng mới chạy một seed, nên chỉ mô tả kết quả trong điều kiện này.

## 2026-12-25 – N5-2, N5-3 và phần viết N6-4: Phân tích kết quả (làm thay TV2, TV4)

**Trạng thái:** Đã viết xong bản nháp. Chờ TV2, TV4 đọc lại phần của mình.

**Tệp tạo hoặc sửa**

| File | Vai trò |
|---|---|
| `docs/02_cnn.md` | Thêm đường học, lỗi trên test, ba ví dụ dự đoán sai |
| `docs/03_resnet.md` | Điền bảng theo loài, hình và nhận xét |
| `docs/04_results.md` | Viết lại bản sinh tự động: so sánh A/B, ba trường hợp, giới hạn, kết luận |
| `results/resnet_by_class.csv`, `figures/resnet.png` | Sinh từ `python -m src.compare_ab` |
| `src/compare_ab.py`, `src/demo.py` | Chỉ sửa cách ghi số trên hình cho khớp báo cáo |
| `README.md` | Thêm liên kết tới `04_results.md` |

**Kết quả kiểm tra**
- Số trong các bảng kết quả của `03`, `04` và ba ví dụ của `02` khớp với tệp CSV. Biên bản khóa vẫn đúng.

**Lưu ý:** `python -m src.evaluate report` ghi đè `docs/04_results.md`. Không chạy lại lệnh này, hoặc khôi phục tệp bằng git sau khi chạy.

## 2026-12-25 – N6-1 và N6-2: Báo cáo và slide (làm thay TV1, TV2)

**Trạng thái:** Đã xong bản nháp. Chờ điền tên thành viên và cả nhóm đọc lại.

**Tệp tạo ra**

| File | Vai trò |
|---|---|
| `release/Bao_cao.pdf` | 9 trang, ghép `docs/00` đến `docs/04` theo thứ tự, thêm tài liệu tham khảo |
| `release/Slide.pptx` | 8 slide, mỗi thành viên hai slide, lời nói nằm trong phần ghi chú |

**Kết quả kiểm tra**
- Đã xem hình từng trang và từng slide (slide xuất bằng PowerPoint). Số trên slide khớp báo cáo; riêng "11,18 triệu" là làm tròn của 11.177.538 tham số.
- `docs/02_cnn.md`: đổi hai số sang dấu phẩy thập phân cho thống nhất.

**Lưu ý:** PDF không tự cập nhật. Sửa tệp trong `docs/` thì phải xuất lại báo cáo.

## 2026-12-25 – N6-3 và notebook demo của N6-4: Chạy với số test thật

**Trạng thái:** Đã xong trên máy TV3.

**Tệp sửa**

| File | Thay đổi |
|---|---|
| `run.ipynb` | Lưu kèm kết quả chạy ở chế độ chính thức, không đổi code |
| `demo.ipynb` | Mặc định `stage = 'test'`, lưu kèm kết quả |
| `README.md` | Mục 6 ghi demo mặc định dùng kết quả test |

**Kết quả kiểm tra**
- `run.ipynb` chạy hết các ô. Dự đoán lại ảnh `Siamese_44` bằng ResNet-A, cả ba phiên bản khớp `results/predictions.csv` (sai khác `p_cat` tối đa 1e-4). Chạy thêm với ResNet-B cũng khớp.
- `demo.ipynb` hiển thị `Bengal_20` và `Bombay_70`. Cả 12 ô dự đoán khớp CSV.

<!-- Mẫu cho mỗi đầu việc: chép khối dưới đây, điền rồi xóa dòng hướng dẫn

## <ngày> – <Mã việc>: <tên việc>

**Trạng thái:** Đang làm | Vướng mắc (cần <ai>) | Đã xong (<người nhận> xác nhận)

**Tệp tạo hoặc sửa**
| File | Số dòng | Vai trò |
|---|---|---|

**Code chạy thế nào**
- `<hàm>()`: làm gì, vì sao làm như vậy (liên hệ slide hoặc bài tập nếu có)

**Cách chạy**
```
python -m src.<module> ...
```

**Kết quả kiểm tra**
- Tiêu chí trên trang Tiến độ: … → đạt hay chưa, kèm con số cụ thể

**Tham khảo:** link git (nếu có, đồng thời thêm vào bảng Tham khảo)

**Bàn giao:** gửi <ai>, nơi lưu tệp (ghi giống cột L)
-->

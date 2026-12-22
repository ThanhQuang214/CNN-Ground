# TV3 – Nhật ký tiến độ

**Phụ trách:** ResNet-A, ResNet-B và môi trường chạy
**Kế hoạch:** [KE_HOACH_TV3.md](KE_HOACH_TV3.md)

Xong mỗi đầu việc thì thêm một mục theo mẫu ở cuối file. Trạng thái dùng đúng các giá trị của trang Tiến độ: Chưa làm / Đang làm / Vướng mắc / Đã xong. Chỉ ghi **Đã xong** sau khi người nhận đã mở tệp và xác nhận đạt tiêu chí.

## Bảng tổng

| Mã | Ngày | Việc | Trạng thái | Người nhận xác nhận |
|---|---|---|---|---|
| N1-3 | 1 | Môi trường, `config.json`, `runs/init.pt` | Đang làm (chờ TV2, TV4 xác nhận) | |
| N2-3 | 2 | Kiểm tra hai cấu hình ResNet + chạy thử | Đang làm (đã đạt 3 tiêu chí, có `train_resnet.py`; còn trọng số chạy thử, chờ `data.py` của TV1) | |
| N3-3 | 3 | Huấn luyện ResNet-A | Chưa làm | |
| N4-3 | 4 | Huấn luyện ResNet-B, khóa cấu hình | Chưa làm | |
| N5-3 | 5 | Kiểm tra tính công bằng giữa A và B, viết `03_resnet.md` | Chưa làm | |
| N6-3 | 6 | Kiểm thử lại trên môi trường sạch | Chưa làm | |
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

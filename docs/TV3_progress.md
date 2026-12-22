# TV3 – Nhật ký tiến độ

**Phụ trách:** ResNet-A, ResNet-B và môi trường chạy
**Kế hoạch:** [KE_HOACH_TV3.md](KE_HOACH_TV3.md)

Xong mỗi đầu việc thì thêm một mục theo mẫu ở cuối file. Trạng thái dùng đúng các giá trị của trang Tiến độ: Chưa làm / Đang làm / Vướng mắc / Đã xong. Chỉ ghi **Đã xong** sau khi người nhận đã mở tệp và xác nhận đạt tiêu chí.

## Bảng tổng

| Mã | Ngày | Việc | Trạng thái | Người nhận xác nhận |
|---|---|---|---|---|
| N1-3 | 1 | Môi trường, `config.json`, `runs/init.pt` | Đang làm (chờ TV2, TV4 xác nhận) | |
| N2-3 | 2 | Kiểm tra hai cấu hình ResNet + chạy thử | Chưa làm | |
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

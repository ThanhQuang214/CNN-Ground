# Kế hoạch TV3 – ResNet và môi trường chạy

**Đề tài:** Nghiên cứu và giảm hiện tượng học lối tắt (Shortcut Learning) trong phân loại ảnh sử dụng mạng CNN

**Căn cứ:**
- Bản đề xuất BTL
- `Phan_cong_4_thanh_vien.pdf`
- Trang **Bàn giao** (quy ước chung)
- Trang **Tiến độ**: mã việc N1-3 … N7-3

Khi kế hoạch này và trang Bàn giao nói khác nhau, **làm theo Bàn giao**.

---

## 1. Quy tắc code của TV3

1. **Viết đơn giản.**
   - Dùng hàm ngắn, không tự viết class hay lớp trừu tượng khi chưa cần.
   - Có sẵn trong `torch` / `torchvision` thì dùng, không tự viết lại.
2. **Mỗi file code dưới 300 dòng.**
   - Số file không giới hạn: file nào gần chạm 300 dòng thì tách ra.
   - Kiểm tra trước khi bàn giao:
     ```powershell
     python -c "import pathlib; [print(len(p.read_text(encoding='utf-8').splitlines()), p) for p in pathlib.Path('.').rglob('*.py')]"
     ```
3. **Được tham khảo mã trên git, nhưng phải ghi rõ link** ở hai chỗ:
   - (a) comment ngay trên đoạn code đã tham khảo: `# Tham khảo: <link>`
   - (b) mục **Tham khảo** trong `docs/TV3_progress.md`
4. **Dùng đường dẫn tương đối** tính từ gốc dự án (`CNN+Ground/`), không viết đường dẫn tuyệt đối của máy cá nhân.
5. **Giữ đúng tên theo Bàn giao:**
   - Tên mô hình: `CNN-A`, `ResNet-A`, `ResNet-B`
   - Tên variant: `original`, `blue`, `orange`
   - Tên cột: `model,image_id,variant,y_true,y_pred,p_cat`
   - Quy ước nhãn: mèo = 0, chó = 1
6. **Xong mỗi đầu việc thì cập nhật `docs/TV3_progress.md`.** Mỗi lần ghi:
   - Đã làm gì, ở file nào
   - Code chạy ra sao (các hàm chính và lý do chọn cách làm đó)
   - Cách chạy
   - Kết quả kiểm tra
   - Link tham khảo (nếu có)
   - Người nhận đã xác nhận chưa

## 2. Quy ước đã chốt (tóm tắt từ trang Bàn giao, phần liên quan TV3)

| Mục | Quy ước |
|---|---|
| Thư mục | TV3 tạo `data/ src/ runs/ results/ figures/ docs/ release/` vào ngày 1 |
| Dữ liệu | Đọc `data/Oxford_Pet_4300.csv`. Không chia lại tập. Giữ nguyên `image_id` dạng văn bản, phân biệt hoa thường. |
| Màu nền (TV1 làm trong `src/data.py`) | Chỉ pixel có mã 2 trong mặt nạ mới được pha: 25% RGB gốc + 75% `#2563EB` (xanh) hoặc `#F97316` (cam). Pha trước khi đổi cỡ. Giữ nguyên mã 1 và 3. |
| Cột màu | ResNet-A đọc `bg_A`, ResNet-B đọc `bg_B`. Giá trị `both` sinh ra cả bản xanh lẫn bản cam. |
| Tensor đầu vào | float32, N×3×**224×224**, chuẩn hóa theo ImageNet. Mạng trả 2 logit theo thứ tự (mèo, chó). |
| Khởi tạo | A và B cùng nạp **`runs/init.pt`** (ResNet-18 ImageNet với FC mới) |
| Huấn luyện | `conv1`, `layer1`–`layer3` đóng băng cả trọng số lẫn BN. `layer4` học với lr 1e-4, FC với lr 1e-3. Adam, batch 32, tối đa 5 epoch, **seed 4653**. |
| Chọn epoch | Epoch có **val accuracy cao nhất trên 600 bản màu** (300 ảnh × xanh/cam). Khi bằng nhau lấy epoch sớm nhất. Khóa trước ngày 5. |
| Sản phẩm mỗi lượt | `runs/<model>/best.pt` (state_dict), `config.json`, `history.csv` (`epoch,train_loss,val_loss,train_acc,val_acc`) |
| Ghép thử | Dùng thư mục riêng `runs/smoke/`. **Phải có đủ 72 dòng hợp lệ mới bắt đầu huấn luyện chính thức.** |
| Chạy test | **TV4 chạy** (N5-4) bằng `src/evaluate.py`, nạp `best.pt` qua hàm dựng mạng của TV3 |
| Báo cáo / slide | TV3 viết `docs/03_resnet.md`, trình bày **slide 5–6** (ResNet và phần đối chứng) |

## 3. Các file TV3 viết

| File | Nội dung | Ước tính |
|---|---|---|
| `requirements.txt` | Ghim phiên bản theo Colab ngày 1 (`pip freeze`), không đoán trước số phiên bản | < 15 dòng |
| `config.json` | Cấu hình chung: `classes: ["cat","dog"]`, `seed: 4653`, cỡ ảnh, mã màu, tỷ lệ pha, mean/std ImageNet, lr, batch, số epoch | < 40 dòng |
| `src/resnet.py` | `build_resnet()` (FC 512→2), `freeze_backbone()`, `set_train_mode()` (khóa lại BN của phần đóng băng), `param_groups()`. Chạy `python -m src.resnet` để tạo `runs/init.pt`. | ~80 dòng |
| `src/train_resnet.py` | `--model ResNet-A\|ResNet-B [--smoke]`. Nạp `init.pt` → huấn luyện → đánh giá trên 600 bản màu của val → chọn epoch → lưu `best.pt`, `config.json`, `history.csv` | ~180 dòng |
| `tests/test_resnet.py` | Ba phép kiểm bằng `assert` trên tensor ngẫu nhiên, **không cần dữ liệu**: (1) A và B khởi đầu giống hệt, (2) chỉ `layer4` và FC thay đổi, (3) BN của phần đóng băng không đổi | ~80 dòng |
| `src/compare_ab.py` | So hai config A và B (chỉ được khác cột màu). Tính chỉ số theo lớp và theo nhóm thuận / đảo màu từ `results/predictions.csv`, đối chiếu với `metrics.csv`, vẽ `figures/resnet.png` | ~130 dòng |
| `run.ipynb`, `README.md` | Chạy lại trên môi trường sạch | – |
| `docs/03_resnet.md`, `docs/TV3_progress.md` | Phần báo cáo ResNet, nhật ký tiến độ | – |

Nguồn git dự kiến tham khảo (chỉ ghi vào `TV3_progress.md` khi thực sự dùng):
- https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py: cấu trúc `conv1`/`layer1..4`/`fc` để đóng băng đúng khối
- https://github.com/pytorch/tutorials/blob/main/beginner_source/transfer_learning_tutorial.py: vòng lặp fine-tune

## 4. Bảy đầu việc theo trang Tiến độ

Ô **Cần có trước** in đậm là việc của người khác mà TV3 phải chờ.

| Mã | Ngày | Việc | Cần có trước | Tệp bàn giao | Người nhận | Tiêu chí hoàn thành | Cách làm |
|---|---|---|---|---|---|---|---|
| **N1-3** | 1 | Chuẩn bị môi trường và trọng số chung | PyTorch, Torchvision, ImageNet | Thư mục chung, `requirements.txt`, `config.json`, `runs/init.pt` | TV2, TV4 | Khóa phiên bản thư viện, thứ tự lớp và seed. Lưu một ResNet có FC mới để A và B cùng nạp. | Tạo 7 thư mục. Ghim phiên bản theo Colab. Viết `build_resnet()`, đặt seed 4653 rồi lưu `init.pt`. |
| **N2-3** | 2 | Kiểm tra hai cấu hình ResNet | N1-3, **bộ đọc ảnh của TV1 (N2-1)** | `src/resnet.py`, `src/train_resnet.py`, trọng số chạy thử `runs/smoke/ResNet-A.pt`, `runs/smoke/ResNet-B.pt` | TV4 | A và B khởi đầu giống nhau. Chỉ `layer4` và FC được cập nhật. BN ở khối đóng băng không đổi. | Buổi sáng chạy `tests/test_resnet.py` trên tensor ngẫu nhiên (chưa cần TV1). Khi có `data.py` thì chạy `--smoke` trên 8 ảnh train, giao cho TV4 ghép đủ **72 dòng** (N2-4). |
| **N3-3** | 3 | Huấn luyện ResNet-A | **N2-4 đủ 72 dòng**, `runs/init.pt` | `runs/ResNet-A/best.pt`, `history.csv`, `config.json` | TV4 | Dùng `bg_A`, tối đa 5 epoch. Ghi lr của `layer4` và FC, seed, thứ tự dữ liệu và chỉ số val. | `config.json` ghi seed, lr, epoch được chọn, mã băm `init.pt` và mã băm thứ tự `image_id` của từng epoch |
| **N4-3** | 4 | Huấn luyện ResNet-B và khóa hai cấu hình | N3-3, cùng `runs/init.pt` | `runs/ResNet-B/`, `config.json` của cả A và B | TV2, TV4 | B dùng `bg_B` và nạp cùng khởi tạo với A. So hai cấu hình. Lưu `best.pt`, `history.csv` và epoch được chọn của từng mạng. | So hai config: chỉ được khác tên mô hình, cột màu và kết quả. Mã băm thứ tự dữ liệu phải giống nhau. Sao lưu trọng số lên Drive, ghi sha256 vào progress, khóa trước ngày 5. |
| **N5-3** | 5 | Kiểm tra tính công bằng giữa A và B | N4-3, **`results/predictions.csv` và `metrics.csv` của TV4 (N5-4)** | `docs/03_resnet.md`, `figures/resnet.png` | TV1, TV2 | Mô tả khối đóng băng, tốc độ học, seed và **biến duy nhất thay đổi**. Đối chiếu chỉ số theo lớp. | Chạy `src/compare_ab.py`: độ chính xác và tỷ lệ đổi nhãn theo lớp, theo nhóm thuận / đảo màu, hiệu A − B (điểm %). Đối chiếu với `metrics.csv` của TV4, đây là việc "TV3 đối chiếu" trong mục Phân tích của Bàn giao. **Gửi TV2 nội dung slide 5–6.** |
| **N6-3** | 6 | Kiểm thử lại trên môi trường sạch | N5-3, `requirements.txt`, mã của cả nhóm | `README.md`, `run.ipynb` | TV1, TV4 | Chạy các ô từ đầu đến cuối, nạp trọng số đã lưu, tái tạo một dự đoán và đối chiếu với CSV | Dùng Colab mới: cài đặt → nạp `best.pt` → dự đoán lại một `image_id`. Phải ra cùng `y_pred`, và `p_cat` lệch không quá 1e-4. |
| **N7-3** | 7 | Kiểm tra khả năng tái lập của bản nộp | N6-3, thư mục `release/` | README bản cuối, nơi lưu trọng số | TV1 | Một thành viên khác chạy được trên máy mới. Tệp, đường dẫn tương đối và phiên bản thư viện đều đúng. | Nhờ một bạn làm theo README. Kiểm tra đường dẫn tải trọng số mở được. **Tập nói slide 5–6.** |

## 5. Mốc phụ thuộc cần theo dõi

| Khi nào | Chờ ai | Nếu trễ |
|---|---|---|
| Ngày 1 | TV1 đặt CSV và dữ liệu vào `data/` (N1-1) | Vẫn làm được `init.pt` và các phép kiểm, vì không cần dữ liệu |
| Ngày 2 | TV1 xong `src/data.py` (N2-1) | Báo **Vướng mắc** và ghi "TV1" ở cột L. Các phép kiểm trên tensor ngẫu nhiên vẫn giao cho TV4 được. |
| Ngày 2 → 3 | TV4 ghép đủ 72 dòng (N2-4) | **Chưa được** huấn luyện chính thức |
| Ngày 5 | TV4 có `predictions.csv` và `metrics.csv` (N5-4) | Viết trước phần mô tả trong `03_resnet.md`, số liệu điền sau |
| Ngày 5 → 6 | TV2 ghép slide (N6-2) | Gửi nội dung slide 5–6 trước khi hết ngày 5 |

## 6. Câu hỏi bảo vệ cần chuẩn bị (slide 5–6)

1. Khối nào bị đóng băng, khối nào được fine-tune, và vì sao chọn như vậy?
2. Vì sao `layer4` học với lr nhỏ hơn FC 10 lần?
3. Vì sao khóa cả thống kê BN của phần đóng băng? Ảnh nền xanh hoặc cam có làm lệch BN không?
4. Học phần dư `F(x) = H(x) − x` giải quyết vấn đề gì (slide L3 tr.41–42)?
5. A và B giống nhau ở những gì: cùng `init.pt`, seed, thứ tự dữ liệu, lr, số epoch? Biến duy nhất thay đổi là gì (800 ảnh đổi màu)?
6. Vì sao chọn epoch theo val mà không theo test? Khi hai epoch hòa nhau thì xử lý thế nào?
7. Vì sao không có tăng cường màu? (Bàn giao không quy định augmentation, nên TV3 không thêm để tránh nhiễu đúng biến đang đo.)

## 7. Rủi ro

| Rủi ro | Cách xử lý |
|---|---|
| Colab ngắt phiên | Lưu `history.csv` sau mỗi epoch và lưu trọng số lên Drive. Mỗi lượt chỉ 5 epoch trên 2.000 ảnh nên chạy lại nhanh. |
| Kết quả trên GPU và CPU lệch nhau ở chữ số nhỏ | So `y_pred` khớp tuyệt đối, `p_cat` chấp nhận sai số 1e-4. Bật `cudnn.deterministic=True`. |
| File code vượt 300 dòng | Tách phần đánh giá hoặc phần vẽ hình ra file riêng |
| `best.pt` (~45 MB) không đưa được vào git hay file zip | Lưu trên Drive. Ghi link vào README và cột L của Tiến độ. |
| A và B cho kết quả gần như nhau | Vẫn là kết quả hợp lệ. Báo đúng con số, không chỉnh lại theo test. |

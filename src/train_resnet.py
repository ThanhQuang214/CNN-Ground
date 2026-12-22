"""Huấn luyện ResNet-A / ResNet-B (N3-3, N4-3) và chạy thử trên 8 ảnh train (N2-3).

Chạy từ thư mục gốc:
  python -m src.train_resnet --model ResNet-A           -> runs/ResNet-A/{best.pt, config.json, history.csv}
  python -m src.train_resnet --model ResNet-B --smoke   -> runs/smoke/ResNet-B/... (8 ảnh train, 1 epoch)

Chọn epoch (trang Bàn giao): val_acc cao nhất trên các bản màu của val; hòa thì lấy epoch sớm nhất.
"""
import argparse
import csv
import hashlib
import json

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from src.common import ROOT, load_config, set_seed, sha256
from src.resnet import FROZEN, load_init_model, load_trained, param_groups, set_train_mode

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
COLOR_VARIANTS = ("blue", "orange")
HISTORY_COLUMNS = ["epoch", "train_loss", "val_loss", "train_acc", "val_acc"]
N_TRAIN, N_VAL_COLOR = 2000, 600  # Bàn giao: 2.000 ảnh train; 300 ảnh val x 2 màu
SMOKE_IMAGES = 8


def make_dataset(split, bg_column, image_size):
    """Chỗ DUY NHẤT phụ thuộc src/data.py của TV1 (N2-1).

    Theo Bàn giao, mỗi mẫu là (image_id, ảnh float32 3xHxW đã chuẩn hóa ImageNet, y_true, variant).
    """
    try:
        from src.data import PetDataset
    except ImportError as err:
        raise ImportError("src/data.py from TV1 (N2-1) is missing or has no PetDataset") from err
    # shortcut: tên lớp và tham số là đoán trước; sửa dòng này khi TV1 chốt data.py.
    return PetDataset(split=split, bg_column=bg_column, image_size=image_size)


def train_one_epoch(model, loader, opt):
    """Một epoch học. Trả (loss, acc, danh sách image_id theo đúng thứ tự đã học)."""
    set_train_mode(model)  # thay model.train(): giữ BN của phần đóng băng ở eval
    loss_sum, correct, order = 0.0, 0, []
    for ids, x, y, _ in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"loss = {loss.item()}; check lr and data")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        loss_sum += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        order.extend(ids)
    return loss_sum / len(order), correct / len(order), order


@torch.no_grad()
def evaluate(model, loader):
    """Loss và acc chỉ tính trên bản màu (bỏ qua original nếu bộ đọc có trả). Trả (loss, acc, số mẫu)."""
    model.eval()
    loss_sum, correct, n = 0.0, 0, 0
    for _, x, y, variants in loader:
        keep = torch.tensor([v in COLOR_VARIANTS for v in variants])
        if not keep.any():
            continue
        x, y = x[keep].to(DEVICE), y[keep].to(DEVICE)
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return loss_sum / n, correct / n, n


def write_history(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def train(model_name, cfg, train_ds, val_ds, out_dir, workers=2, expected_val=None):
    """Huấn luyện một mạng; lưu best.pt, history.csv, config.json vào out_dir. Trả config đã ghi."""
    mcfg = cfg["models"][model_name]
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"])
    model = load_init_model(cfg, model_name).to(DEVICE)
    opt = torch.optim.Adam(param_groups(model, mcfg))
    # Cùng seed -> A và B học ảnh theo cùng một thứ tự; chỉ màu nền là khác.
    gen = torch.Generator().manual_seed(cfg["seed"])
    batch = cfg["batch_size"]
    train_loader = DataLoader(train_ds, batch, shuffle=True, generator=gen, num_workers=workers)
    val_loader = DataLoader(val_ds, batch, num_workers=workers)

    history, order_hashes, best = [], [], None
    for epoch in range(1, mcfg["max_epochs"] + 1):
        train_loss, train_acc, order = train_one_epoch(model, train_loader, opt)
        val_loss, val_acc, n_val = evaluate(model, val_loader)
        if expected_val is not None and n_val != expected_val:
            raise ValueError(f"val has {n_val} color samples, expected {expected_val}")
        history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss,
                            train_acc=train_acc, val_acc=val_acc))
        order_hashes.append(hashlib.sha256("\n".join(order).encode()).hexdigest())
        write_history(out_dir / "history.csv", history)  # ghi sau mỗi epoch, phòng Colab ngắt
        if best is None or val_acc > best["val_acc"]:  # '>' nghiêm ngặt: hòa thì giữ epoch sớm hơn
            best = history[-1]
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out_dir / "best.pt")
        print(f"epoch {epoch}: train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f} (n={n_val})")

    # Tự kiểm: nạp lại best.pt vào mạng mới phải cho đúng val_acc của epoch đã chọn.
    _, reload_acc, _ = evaluate(load_trained(out_dir / "best.pt").to(DEVICE), val_loader)
    assert reload_acc == best["val_acc"], f"reloaded best.pt gives {reload_acc}, expected {best['val_acc']}"

    run_cfg = {
        "model": model_name, **mcfg,  # image_size, bg_column, max_epochs, lr_layer4, lr_fc, init
        "classes": cfg["classes"], "seed": cfg["seed"], "optimizer": cfg["optimizer"],
        "batch_size": batch, "frozen": list(FROZEN), "selection": cfg["selection"],
        "selected_epoch": best["epoch"], "val_acc": best["val_acc"], "val_loss": best["val_loss"],
        "n_train": len(train_ds), "n_val_color": n_val,
        "init_sha256": sha256(ROOT / mcfg["init"]), "data_order_sha256": order_hashes,
        "torch": torch.__version__, "device": str(DEVICE),
    }
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(run_cfg, f, indent=2, ensure_ascii=False)
    return run_cfg


def main():
    parser = argparse.ArgumentParser(description="Train ResNet-A / ResNet-B")
    parser.add_argument("--model", required=True, choices=["ResNet-A", "ResNet-B"])
    parser.add_argument("--smoke", action="store_true", help="8 train images, 1 epoch, saved to runs/smoke/")
    parser.add_argument("--workers", type=int, default=2, help="DataLoader workers")
    args = parser.parse_args()

    cfg = load_config()
    mcfg = cfg["models"][args.model]
    train_ds = make_dataset("train", mcfg["bg_column"], mcfg["image_size"])
    val_ds = make_dataset("val", mcfg["bg_column"], mcfg["image_size"])
    if args.smoke:
        # Bàn giao: chạy thử chỉ dùng train/val, không đụng test, lưu riêng ở runs/smoke/.
        train_ds = Subset(train_ds, range(SMOKE_IMAGES))
        val_ds = Subset(val_ds, range(2 * SMOKE_IMAGES))
        mcfg["max_epochs"] = 1
        out_dir, expected_val = ROOT / "runs" / "smoke" / args.model, None
    else:
        if len(train_ds) != N_TRAIN:
            raise ValueError(f"train has {len(train_ds)} images, expected {N_TRAIN}")
        out_dir, expected_val = ROOT / "runs" / args.model, N_VAL_COLOR

    run_cfg = train(args.model, cfg, train_ds, val_ds, out_dir, args.workers, expected_val)
    print(f"selected epoch {run_cfg['selected_epoch']} val_acc {run_cfg['val_acc']:.4f} "
          f"-> {out_dir.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()

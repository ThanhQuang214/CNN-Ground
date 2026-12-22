"""ResNet-18 dùng cho ResNet-A và ResNet-B.

Chạy từ thư mục gốc:  python -m src.resnet
-> tạo runs/init.pt = ResNet-18 ImageNet + lớp FC mới 512 -> 2.
ResNet-A và ResNet-B đều nạp đúng tệp này nên khởi đầu giống hệt nhau.
"""
import platform

import torch
import torchvision
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from src.common import ROOT, load_config, set_seed, sha256

# Khối bị đóng băng cả trọng số lẫn thống kê BatchNorm (trang Bàn giao). Chỉ layer4 và fc được học.
FROZEN = ("conv1", "bn1", "layer1", "layer2", "layer3")


def build_resnet(pretrained=True):
    """ResNet-18 trả 2 logit theo thứ tự (mèo, chó).

    pretrained=True tải trọng số ImageNet (chỉ cần khi tạo init.pt).
    Khi nạp init.pt hoặc best.pt thì dùng pretrained=False để khỏi tải lại.
    """
    # Ghi rõ IMAGENET1K_V1 thay vì DEFAULT để phiên bản torchvision sau không đổi trọng số.
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def freeze_backbone(model):
    """Tắt gradient của conv1, bn1, layer1-3 để optimizer không cập nhật chúng."""
    for name in FROZEN:
        for p in getattr(model, name).parameters():
            p.requires_grad = False
    return model


def set_train_mode(model):
    """Gọi thay cho model.train() mỗi epoch.

    requires_grad=False chưa đủ: ở chế độ train, BatchNorm vẫn tự cập nhật running_mean/var
    theo từng lô. Đưa phần đóng băng về eval() để thống kê ImageNet giữ nguyên.
    """
    model.train()
    for name in FROZEN:
        getattr(model, name).eval()
    return model


def param_groups(model, model_cfg):
    """Hai nhóm lr cho Adam: layer4 học chậm (1e-4), fc mới học nhanh hơn (1e-3)."""
    return [
        {"params": list(model.layer4.parameters()), "lr": model_cfg["lr_layer4"]},
        {"params": list(model.fc.parameters()), "lr": model_cfg["lr_fc"]},
    ]


def load_trained(path):
    """Dựng mạng rồi nạp state_dict từ init.pt hoặc best.pt.

    map_location="cpu": best.pt lưu trên GPU Colab vẫn nạp được trên máy không có GPU (TV4, N6-3).
    """
    model = build_resnet(pretrained=False)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


def load_init_model(cfg, model_name):
    """Mạng sẵn sàng huấn luyện cho ResNet-A hoặc ResNet-B: nạp init.pt chung rồi đóng băng."""
    path = ROOT / cfg["models"][model_name]["init"]
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run first: python -m src.resnet")
    return freeze_backbone(load_trained(path))


def main():
    cfg = load_config()
    size = cfg["models"]["ResNet-A"]["image_size"]
    out = ROOT / cfg["models"]["ResNet-A"]["init"]
    assert out == ROOT / cfg["models"]["ResNet-B"]["init"], "A và B phải dùng chung init.pt"

    set_seed(cfg["seed"])  # để lớp FC mới được khởi tạo giống nhau mỗi lần tạo lại
    model = build_resnet(pretrained=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out)

    # Tự kiểm: nạp lại vào một mạng mới, phải ra 2 logit và trùng khớp với mạng gốc.
    again = load_trained(out)
    model.eval()
    again.eval()
    x = torch.randn(4, 3, size, size)
    with torch.no_grad():
        y1, y2 = model(x), again(x)
    assert y1.shape == (4, len(cfg["classes"])), y1.shape
    assert torch.equal(y1, y2), "init.pt nạp lại không khớp"

    print(f"python      {platform.python_version()}")
    print(f"torch       {torch.__version__}")
    print(f"torchvision {torchvision.__version__}")
    print(f"cuda        {torch.cuda.is_available()}")
    print(f"classes     {cfg['classes']}  seed {cfg['seed']}")
    print(f"init.pt     {out.relative_to(ROOT).as_posix()}  sha256 {sha256(out)}")
    # Chỉ in ASCII: console Windows (cp1252) không in được tiếng Việt có dấu.
    print("OK: output shape (4, 2), init.pt reload matches")


if __name__ == "__main__":
    main()

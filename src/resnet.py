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


def build_resnet(pretrained=True):
    """ResNet-18 trả 2 logit theo thứ tự (mèo, chó).

    pretrained=True tải trọng số ImageNet (chỉ cần khi tạo init.pt).
    Khi nạp init.pt hoặc best.pt thì dùng pretrained=False để khỏi tải lại.
    """
    # Ghi rõ IMAGENET1K_V1 thay vì DEFAULT để phiên bản torchvision sau không đổi trọng số.
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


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
    again = build_resnet(pretrained=False)
    again.load_state_dict(torch.load(out, weights_only=True))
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

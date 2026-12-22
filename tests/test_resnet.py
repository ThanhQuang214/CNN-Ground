"""Kiểm tra 3 tiêu chí của N2-3 trên tensor ngẫu nhiên (không cần dữ liệu Oxford).

Chạy từ thư mục gốc:  python -m tests.test_resnet   (pytest cũng chạy được nếu có cài)
Cần có runs/init.pt trước: python -m src.resnet
"""
import torch
from torch import nn

from src.common import load_config, set_seed
from src.resnet import FROZEN, load_init_model, param_groups, set_train_mode

CFG = load_config()
RES_CFG = CFG["models"]["ResNet-A"]
TRAINABLE = ("layer4.", "fc.")


def snapshot(model):
    """Bản sao mọi trọng số và buffer, gồm cả running_mean/var của BatchNorm."""
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def train_steps(model, steps, keep_frozen_bn=True):
    """Vài bước Adam trên lô ngẫu nhiên 4x3x224x224, nhãn mèo/chó ngẫu nhiên."""
    size = RES_CFG["image_size"]
    opt = torch.optim.Adam(param_groups(model, RES_CFG))
    for _ in range(steps):
        if keep_frozen_bn:
            set_train_mode(model)
        else:
            model.train()
        x = torch.randn(4, 3, size, size)
        y = torch.randint(0, 2, (4,))
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()


def test_same_init():
    """Tiêu chí 1: A và B khởi đầu giống hệt nhau, cấu hình chỉ khác cột màu."""
    a = load_init_model(CFG, "ResNet-A").state_dict()
    b = load_init_model(CFG, "ResNet-B").state_dict()
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a), "A and B start from different weights"
    cfg_a, cfg_b = CFG["models"]["ResNet-A"], CFG["models"]["ResNet-B"]
    diff = {k for k in cfg_a | cfg_b if cfg_a.get(k) != cfg_b.get(k)}
    assert diff == {"bg_column"}, f"A/B config differ in {diff}"


def test_only_layer4_and_fc_update():
    """Tiêu chí 2 và 3: sau 2 bước học, chỉ layer4 và fc đổi; phần đóng băng (cả BN) giữ nguyên."""
    set_seed(CFG["seed"])
    model = load_init_model(CFG, "ResNet-A")

    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    groups = param_groups(model, RES_CFG)
    assert [g["lr"] for g in groups] == [RES_CFG["lr_layer4"], RES_CFG["lr_fc"]]
    assert {id(p) for g in groups for p in g["params"]} == trainable, "optimizer params != trainable"

    before = snapshot(model)
    train_steps(model, steps=2)
    after = model.state_dict()

    for name, p in model.named_parameters():
        changed = not torch.equal(before[name], p.detach())
        assert changed == name.startswith(TRAINABLE), f"unexpected update state: {name}"
    for name in before:  # gồm running_mean, running_var, num_batches_tracked
        if name.split(".")[0] in FROZEN:
            assert torch.equal(before[name], after[name]), f"frozen tensor changed: {name}"

    total = sum(p.numel() for p in model.parameters())
    learn = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  params: total {total:,} | trainable (layer4 + fc) {learn:,}")


def test_frozen_bn_needs_eval():
    """Vì sao cần set_train_mode: nếu chỉ tắt gradient rồi gọi model.train(), BN của layer3 vẫn bị đổi."""
    key = "layer3.0.bn1.running_mean"
    set_seed(CFG["seed"])
    model = load_init_model(CFG, "ResNet-A")
    before = model.state_dict()[key].clone()
    train_steps(model, steps=1, keep_frozen_bn=False)
    assert not torch.equal(before, model.state_dict()[key]), "expected plain train() to change BN"


if __name__ == "__main__":
    for test in (test_same_init, test_only_layer4_and_fc_update, test_frozen_bn_needs_eval):
        test()
        print(f"PASS {test.__name__}")

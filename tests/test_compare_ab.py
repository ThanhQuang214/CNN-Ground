"""Kiểm src/compare_ab.py trên 4 ảnh giả có đáp án tính tay, không cần dữ liệu thật.

Chạy từ thư mục gốc:  python -m tests.test_compare_ab
"""
import tempfile
from pathlib import Path

import pandas as pd

from src.compare_ab import MODELS, by_class, check_metrics, compare_configs, draw

VARIANTS = ("original", "blue", "orange")
# y_pred theo thứ tự original, blue, orange. Mèo = 0, chó = 1.
PREDS = {
    "ResNet-A": {"cat1": (0, 0, 1), "cat2": (0, 0, 0), "dog1": (1, 0, 1), "dog2": (0, 0, 1)},
    "ResNet-B": {"cat1": (0, 0, 0), "cat2": (0, 0, 0), "dog1": (1, 1, 1), "dog2": (1, 1, 1)},
}


def fake_predictions():
    return pd.DataFrame([
        dict(model=m, image_id=i, variant=v, y_true=int(i.startswith("dog")), y_pred=y, p_cat=0.9 - 0.8 * y)
        for m, images in PREDS.items() for i, preds in images.items() for v, y in zip(VARIANTS, preds)])


def must_fail(func, *args):
    try:
        func(*args)
    except ValueError:
        return
    raise AssertionError(f"{func.__name__} accepted bad input")


def test_metrics():
    table = by_class(fake_predictions(), ["cat", "dog"])
    expected = {  # acc_original, acc_color, flip_rate, delta_p_cat, acc_aligned, acc_reversed
        ("ResNet-A", "all"): (.75, .625, .75, .6, 1, .25),
        ("ResNet-A", "cat"): (1, .75, .5, .4, 1, .5),
        ("ResNet-A", "dog"): (.5, .5, 1, .8, 1, 0),
        ("ResNet-B", "all"): (1, 1, 0, 0, 1, 1),
    }
    for key, values in expected.items():
        assert all(abs(a - b) < 1e-9 for a, b in zip(table.loc[key], values)), (key, table.loc[key])

    metrics = table.xs("all", level="group").reset_index()
    check_metrics(table, metrics.round(4))
    metrics.loc[0, "flip_rate"] += 0.01
    must_fail(check_metrics, table, metrics)
    with tempfile.TemporaryDirectory() as tmp:
        draw(table, Path(tmp) / "resnet.png")
        assert (Path(tmp) / "resnet.png").stat().st_size > 0


def test_bad_pairs():
    df = fake_predictions()
    must_fail(by_class, df.iloc[1:], ["cat", "dog"])  # thiếu một bản
    must_fail(by_class, pd.concat([df, df.iloc[:1]]), ["cat", "dog"])  # trùng khóa


def test_configs():
    a = dict(model=MODELS[0], bg_column="bg_A", seed=4653, data_order_sha256=["x"], val_acc=.9)
    b = dict(a, model=MODELS[1], bg_column="bg_B", val_acc=.8)
    assert compare_configs(a, b) == {"model", "bg_column", "val_acc"}
    must_fail(compare_configs, a, dict(b, seed=1))
    must_fail(compare_configs, a, dict(b, data_order_sha256=["y"]))
    must_fail(compare_configs, a, dict(b, bg_column="bg_A"))


if __name__ == "__main__":
    for test in (test_metrics, test_bad_pairs, test_configs):
        test()
        print(f"PASS {test.__name__}")

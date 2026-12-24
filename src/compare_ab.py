"""So ResNet-A và ResNet-B: cấu hình (N4-3), rồi chỉ số theo lớp trên test (N5-3).

Chạy từ thư mục gốc:  python -m src.compare_ab
  Chưa có results/predictions.csv: chỉ so hai runs/<model>/config.json.
  Đã có: thêm results/resnet_by_class.csv, figures/resnet.png và đối chiếu results/metrics.csv của TV4.
Chạy python -m src.audit_predictions (TV1) trước để chắc chắn predictions.csv đủ 2.000 mã test.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.common import ROOT, load_config

MODELS = ("ResNet-A", "ResNet-B")
MAY_DIFFER = {"model", "bg_column", "selected_epoch", "val_acc", "val_loss"}
METRICS = ["acc_original", "acc_color", "flip_rate", "delta_p_cat", "acc_aligned", "acc_reversed"]
GROUPS = {"all": "Cả hai lớp", "cat": "Mèo", "dog": "Chó"}
# Không dùng xanh/cam cho mô hình: hai màu đó đã chỉ màu nền ở figures/data.png.
COLORS = {"ResNet-A": "#6D4BC3", "ResNet-B": "#1A8F63"}
INK, MUTED = "#152F48", "#49647C"


def compare_configs(a, b):
    """Dừng nếu A và B khác nhau ở bất cứ mục nào ngoài màu nền và kết quả."""
    diff = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
    if diff - MAY_DIFFER:
        raise ValueError(f"A and B are not comparable, they differ in {sorted(diff - MAY_DIFFER)}")
    if (a["bg_column"], b["bg_column"]) != ("bg_A", "bg_B"):
        raise ValueError(f"Wrong background columns: {a['bg_column']}, {b['bg_column']}")
    return diff


def summary(df):
    """Sáu chỉ số của trang Bàn giao cho MỘT mô hình (hoặc một lớp của mô hình đó)."""
    complete = (df["variant"].isin(["original", "blue", "orange"]).all()
                and not df.duplicated(["image_id", "variant"]).any()
                and len(df) == 3 * df["image_id"].nunique() > 0)
    if not complete:
        raise ValueError("Each image needs exactly one original, blue and orange row")
    correct = df["y_true"] == df["y_pred"]
    color = df["variant"] != "original"
    aligned = (df["variant"] == "blue") == (df["y_true"] == 0)  # mèo xanh, chó cam
    pred = df[color].pivot(index="image_id", columns="variant", values="y_pred")
    p_cat = df[color].pivot(index="image_id", columns="variant", values="p_cat")
    return {
        "acc_original": correct[~color].mean(),
        "acc_color": correct[color].mean(),
        "flip_rate": (pred["blue"] != pred["orange"]).mean(),
        "delta_p_cat": (p_cat["blue"] - p_cat["orange"]).abs().mean(),
        "acc_aligned": correct[color & aligned].mean(),
        "acc_reversed": correct[color & ~aligned].mean(),
    }


def by_class(predictions, classes):
    """Bảng chỉ số, chỉ mục (model, group) với group là all / cat / dog."""
    rows = {}
    for model in MODELS:
        df = predictions[predictions["model"] == model]
        rows[model, "all"] = summary(df)
        for label, name in enumerate(classes):
            rows[model, name] = summary(df[df["y_true"] == label])
    table = pd.DataFrame.from_dict(rows, orient="index", columns=METRICS)
    table.index = pd.MultiIndex.from_tuples(table.index, names=["model", "group"])
    return table


def check_metrics(table, metrics, tol=1e-4):
    """Hai cách tính độc lập (TV3, TV4) phải ra cùng số; tol đủ cho CSV làm tròn 4 chữ số."""
    ours = table.xs("all", level="group")
    theirs = metrics.set_index("model").loc[list(MODELS), METRICS]
    gap = (ours - theirs).abs()
    if not (gap <= tol).all().all():
        raise ValueError(f"metrics.csv does not match predictions.csv\n{gap}")


def draw(table, path):
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 5), sharey=True)
    fig.subplots_adjust(left=.1, right=.965, top=.7, bottom=.17, wspace=.12)
    fig.text(.035, .885, "ResNet-A và ResNet-B khi đổi màu nền", size=21, weight="bold", color=INK)
    fig.text(.035, .815, "Hai mạng cùng khởi tạo, cùng thứ tự ảnh. Chỉ khác màu nền của 800 ảnh train.",
             size=12.5, color=MUTED)
    panels = [("flip_rate", "Tỷ lệ đổi nhãn (%)"), ("acc_aligned", "Độ chính xác, thuận màu (%)"),
              ("acc_reversed", "Độ chính xác, đảo màu (%)")]
    for ax, (metric, title) in zip(axes, panels):
        for model, shift in zip(MODELS, (.19, -.19)):
            values = [100 * table.loc[(model, g), metric] for g in GROUPS]
            y = [2 - i + shift for i in range(3)]
            ax.barh(y, values, height=.34, color=COLORS[model], label=model)
            for v, pos in zip(values, y):
                ax.text(v + 1.5, pos, f"{v:.1f}".replace(".", ","), va="center", color=INK, size=11)
        ax.set_title(title, loc="left", weight="bold", color=INK, pad=10, size=12)
        ax.set_xlim(0, 116)  # chừa chỗ cho nhãn khi thanh chạm 100
        ax.set_xticks([0, 50, 100])
        ax.set_yticks([2, 1, 0], list(GROUPS.values()))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=11, colors=INK, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DFE7EF")
    fig.text(.035, .045, "Tập test 2.000 ảnh gốc   /   Thuận màu: mèo xanh, chó cam. Đảo màu: mèo cam, chó xanh.",
             color=MUTED, size=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.97, .94),
               frameon=False, ncol=2)
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    configs = [json.loads((ROOT / "runs" / m / "config.json").read_text(encoding="utf-8")) for m in MODELS]
    print(f"PASS configs: A and B differ only in {sorted(compare_configs(*configs))}")

    path = ROOT / "results" / "predictions.csv"
    if not path.exists():
        print("results/predictions.csv from TV4 (N5-4) not found, stopping after the config check")
        return
    table = by_class(pd.read_csv(path), load_config()["classes"])
    check_metrics(table, pd.read_csv(ROOT / "results" / "metrics.csv"))
    print("PASS metrics.csv matches predictions.csv")
    table.to_csv(ROOT / "results" / "resnet_by_class.csv")
    draw(table, ROOT / "figures" / "resnet.png")
    print((100 * table).round(2).to_string())
    print("A - B (percentage points)")
    print((100 * (table.loc["ResNet-A"] - table.loc["ResNet-B"])).round(2).to_string())


if __name__ == "__main__":
    main()

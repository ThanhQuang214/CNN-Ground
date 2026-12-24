"""Vẽ hai hình cho báo cáo và slide 1–2 từ CSV và ảnh train thật."""
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from src.common import ROOT
from src.data import DATA, read_manifest, read_pair, tint

INK = "#152F48"
MUTED = "#49647C"
BLUE = DATA["colors"]["blue"]
ORANGE = DATA["colors"]["orange"]
FIG = ROOT / "figures"


def distribution(rows):
    train = [r for r in rows if r["split"] == "train"]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.3), gridspec_kw={"width_ratios": (1, 1.35)})
    fig.subplots_adjust(left=.095, right=.968, top=.71, bottom=.19, wspace=.38)
    fig.text(.035, .875, "4.300 ảnh gốc được chia theo mã ảnh", size=21, weight="bold", color=INK)
    fig.text(.035, .802, "Mỗi tập có số chó và mèo bằng nhau. A và B dùng cùng 2.000 ảnh huấn luyện.",
             size=12.5, color=MUTED)
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=11, colors=INK, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DFE7EF")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
    ax = axes[0]
    ax.set_title("Số ảnh gốc", loc="left", weight="bold", color=INK, pad=10)
    counts = Counter(r["split"] for r in rows)
    values = [counts[k] for k in ["train", "val", "test"]]
    bars = ax.barh([2, 1, 0], values, height=.54, color="#25537A")
    for b, n in zip(bars, values):
        ax.text(n - 60 if n > 500 else n + 50, b.get_y() + .27, f"{n:,}".replace(",", "."),
                va="center", ha="right" if n > 500 else "left", weight="bold",
                color="white" if n > 500 else INK, fontsize=11)
    ax.set_yticks([2, 1, 0], ["Train", "Val", "Test"])
    ax.set_xticks([0, 1000, 2000])
    ax.set_xlim(0, 2000)
    ax = axes[1]
    ax.set_title("Màu nền trong từng lớp", loc="left", weight="bold", color=INK, pad=10)
    for column, label, y in [("bg_A", "cat", 3.5), ("bg_A", "dog", 2.5),
                             ("bg_B", "cat", 1), ("bg_B", "dog", 0)]:
        counts = Counter(r[column] for r in train if r["label"] == label)
        start = 0
        for key, color, text in [("blue", BLUE, "white"), ("orange", ORANGE, "#321808")]:
            n = counts[key]
            ax.barh(y, n, left=start, height=.73, color=color, label=key)
            ax.text(start + n / 2, y, str(n), ha="center", va="center", color=text, weight="bold")
            start += n
    ax.set_yticks([3.5, 2.5, 1, 0], ["A · Mèo", "A · Chó", "B · Mèo", "B · Chó"])
    ax.set_xticks([0, 500, 1000])
    ax.set_xlim(0, 1000)
    fig.text(.035, .048, "Nguồn dữ liệu • Oxford-IIIT Pet   /   Oxford_Pet_4300.csv", color=MUTED, size=10)
    ax.legend(ax.containers[:2], ["Nền xanh", "Nền cam"], loc="lower right",
              bbox_to_anchor=(1, -.36), frameon=False, ncol=2)
    fig.savefig(FIG / "data.png", dpi=150)
    plt.close(fig)


def pairs(rows):
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 7.9))
    fig.subplots_adjust(left=.035, right=.965, bottom=.115, top=.82, wspace=.035, hspace=.13)
    fig.text(.035, .93, "Giữ nguyên con vật, thay màu nền", size=21, weight="bold", color=INK)
    fig.text(.035, .882, "Chỉ pha màu tại điểm ảnh có mã 2 trong mặt nạ Oxford.", color=MUTED, size=12.5)
    for i, key in enumerate(("Ragdoll_183", "boxer_16")):
        row = next(r for r in rows if r["image_id"] == key and r["split"] == "train")
        image, mask = read_pair(row)
        for ax, variant, title in zip(axes[i], ("original", "blue", "orange"),
                                      ("Ảnh gốc", "Nền xanh", "Nền cam")):
            ax.imshow(tint(image, mask, variant))
            ax.axis("off")
            if i == 0:
                ax.set_title(title, weight="bold", color=INK)
    fig.text(.035, .045, "Oxford-IIIT Pet • Ragdoll_183 và boxer_16   /   Pha màu nền 75%   /   CC BY-SA 4.0",
             color=MUTED, size=10)
    fig.savefig(FIG / "pairs.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    rows = read_manifest()
    distribution(rows)
    pairs(rows)
    print("Saved figures/data.png, figures/pairs.png")

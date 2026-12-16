"""生成 B24 讲义的 transpose_qkv 三步示意图。

在开发机上跑：
    python3 tools/figs/b24_transpose_qkv.py
输出：notes/figs/b24-transpose-qkv.png
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

EDGE = "#4a6b8a"
HEAD0 = "#dce8f7"
HEAD1 = "#fdecea"
OTHER = "#f0f0f0"

fig, ax = plt.subplots(figsize=(13.5, 5.6), dpi=150)
ax.set_xlim(0, 13.5)
ax.set_ylim(0, 5.6)
ax.axis("off")


def label(x, y, text, fs=11, color="#333", ha="left"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=fs, color=color)


def arrow(x1, y1, x2, y2, text=""):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=15, linewidth=1.4, color=EDGE))
    if text:
        ax.text((x1 + x2) / 2, max(y1, y2) + 0.18, text, ha="center",
                va="bottom", fontsize=9.5, color="#333")


# 标题
label(2.3, 5.3, "输入 X", fs=12, ha="center")
label(6.0, 5.3, "第 1 步 reshape", fs=12, ha="center")
label(9.2, 5.3, "第 2 步 permute", fs=12, ha="center")
label(12.0, 5.3, "第 3 步 reshape", fs=12, ha="center")

# 输入：两行向量
box_x, cell = 0.5, 0.62
for r in range(2):
    for c in range(8):
        fc = HEAD0 if c < 4 else HEAD1
        ax.add_patch(Rectangle((box_x + c * cell, 3.55 - r * cell), cell, cell,
                               facecolor=fc, edgecolor=EDGE, linewidth=1.0))
        label(box_x + c * (cell) + cell / 2, 3.55 - r * cell + cell / 2,
              f"{'a' if r == 0 else 'b'}{c}", fs=8, ha="center")
label(box_x + 4 * cell, 4.45, "head 0", fs=10, color="#356", ha="center")
label(box_x + 6 * cell, 4.45, "head 1", fs=10, color="#356", ha="center")
label(box_x, 2.05, "(batch, n, p) = (2, 3, 8)", fs=10, color="#555")

# 第 1 步：拆出头维
x1 = 4.7
for r in range(2):
    for c in range(8):
        fc = HEAD0 if c < 4 else HEAD1
        ax.add_patch(Rectangle((x1 + c * cell, 3.55 - r * cell), cell, cell,
                               facecolor=fc, edgecolor=EDGE, linewidth=1.0))
label(x1 + 2 * cell, 2.05, "(batch, n, h, p/h) = (2, 3, 2, 4)", fs=10, color="#555")
label(x1 + 2 * cell, 2.5, "第 2 维现在是头", fs=9.5, color="#356", ha="center")

# 第 2 步：permute 交换头维与序列维
x2 = 8.0
for r in range(4):
    for c in range(4):
        fc = HEAD0 if r < 2 else HEAD1
        ax.add_patch(Rectangle((x2 + c * cell, 4.2 - r * cell), cell, cell,
                               facecolor=fc, edgecolor=EDGE, linewidth=1.0))
label(x2 + 2 * cell, 1.45, "(batch, h, n, p/h) = (2, 2, 3, 4)", fs=10, color="#555", ha="center")
label(x2 + 2 * cell, 1.0, "头挪到批量旁边", fs=9.5, color="#356", ha="center")

# 第 3 步：拍平批量与头
x3 = 11.7
for r in range(4):
    for c in range(2):
        fc = HEAD0 if r % 2 == 0 else HEAD1
        ax.add_patch(Rectangle((x3 + c * cell, 4.2 - r * cell), cell, cell,
                               facecolor=fc, edgecolor=EDGE, linewidth=1.0))
label(x3 + cell, 1.45, "(batch*h, n, p/h) = (4, 3, 4)", fs=10, color="#555", ha="center")

arrow(4.3, 3.1, 4.6, 3.1)
arrow(7.6, 3.1, 7.9, 3.1)
arrow(10.7, 3.1, 11.5, 3.1)

# 图例
ax.add_patch(Rectangle((0.5, 0.45), 0.4, 0.4, facecolor=HEAD0, edgecolor=EDGE))
label(1.0, 0.65, "head 0 的元素", fs=9.5)
ax.add_patch(Rectangle((3.1, 0.45), 0.4, 0.4, facecolor=HEAD1, edgecolor=EDGE))
label(3.6, 0.65, "head 1 的元素", fs=9.5)
label(6.4, 0.65, "每步只移动或重新分组，元素本身不变", fs=10)

fig.savefig("notes/figs/b24-transpose-qkv.png", bbox_inches="tight", facecolor="white")
print("saved notes/figs/b24-transpose-qkv.png")

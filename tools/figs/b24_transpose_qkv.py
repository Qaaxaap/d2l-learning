"""生成 B24 讲义的 transpose_qkv 三步示意图。

示例与讲义 2.3 节一致：batch=2、n=3、p=8、h=2，每个头 4 维。
从仓库根目录运行：
    python3 tools/figs/b24_transpose_qkv.py
输出：notes/figs/b24-transpose-qkv.png
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

EDGE = "#4a6b8a"
HEAD0 = "#d3e2f4"
HEAD1 = "#e5a096"
CELL = 0.36
PITCH = 0.44
GAP = 0.14


def cell(ax, x, y, fc):
    ax.add_patch(Rectangle((x, y - CELL), CELL, CELL, facecolor=fc,
                           edgecolor=EDGE, linewidth=0.9))


def row(ax, x, y, groups, colors):
    """画一行：groups 是每组的格数列表，colors 与 groups 等长。"""
    cursor = x
    for count, fc in zip(groups, colors):
        for _ in range(count):
            cell(ax, cursor, y, fc)
            cursor += CELL
        cursor += GAP
    return cursor - GAP


fig, ax = plt.subplots(figsize=(13.5, 9.2), dpi=150)
ax.set_xlim(0, 13.5)
ax.set_ylim(0.3, 9.9)
ax.axis("off")

# ---- 左上：输入 X ----
ax.text(3.4, 9.55, "输入 X：(batch, n, p) = (2, 3, 8)", ha="center",
        fontsize=11.5)
ax.text(1.6 + 0.72, 9.15, "头 0（4 维）", ha="center", fontsize=9, color="#356")
ax.text(1.6 + 2.16 + 0.72, 9.15, "头 1（4 维）", ha="center", fontsize=9, color="#a33")
labels_a = ["样本 0 位置 0", "样本 0 位置 1", "样本 0 位置 2",
            "样本 1 位置 0", "样本 1 位置 1", "样本 1 位置 2"]
for r, lab in enumerate(labels_a):
    y = 8.9 - r * PITCH
    ax.text(1.5, y - CELL / 2, lab, ha="right", va="center", fontsize=8.5)
    row(ax, 1.6, y, [1] * 8, [HEAD0] * 4 + [HEAD1] * 4)
ax.text(3.4, 6.0, "每行 8 维，按头 0、头 1 连续存放", ha="center", fontsize=9,
        color="#555")

# ---- 右上：第 1 步 reshape ----
ax.text(10.0, 9.55, "第 1 步 reshape：(batch, n, h, p/h) = (2, 3, 2, 4)",
        ha="center", fontsize=11.5)
ax.text(7.9 + 0.72, 9.15, "头 0", ha="center", fontsize=9, color="#356")
ax.text(7.9 + 1.44 + GAP + 0.72, 9.15, "头 1", ha="center", fontsize=9, color="#a33")
for r, lab in enumerate(labels_a):
    y = 8.9 - r * PITCH
    ax.text(7.8, y - CELL / 2, lab, ha="right", va="center", fontsize=8.5)
    row(ax, 7.9, y, [4, 4], [HEAD0, HEAD1])
ax.text(10.0, 6.0, "每个位置拆成 2 个头，每头 4 维", ha="center", fontsize=9,
        color="#555")

# ---- 左下：第 2 步 permute ----
ax.text(4.3, 4.65, "第 2 步 permute：(batch, h, n, p/h) = (2, 2, 3, 4)",
        ha="center", fontsize=11.5)
labels_c = ["样本 0 头 0", "样本 0 头 1", "样本 1 头 0", "样本 1 头 1"]
for p in range(3):
    x = 2.1 + p * (4 * CELL + GAP) + 2 * CELL
    ax.text(x, 4.25, f"位置 {p}", ha="center", fontsize=8.5, color="#555")
for r, lab in enumerate(labels_c):
    y = 4.0 - r * PITCH
    ax.text(2.0, y - CELL / 2, lab, ha="right", va="center", fontsize=8.5)
    fc = HEAD0 if r % 2 == 0 else HEAD1
    row(ax, 2.1, y, [4, 4, 4], [fc, fc, fc])
ax.text(4.3, 1.95, "头挪到批量旁边，每个样本的头连续排在一起", ha="center",
        fontsize=9, color="#555")

# ---- 右下：第 3 步 reshape ----
ax.text(10.7, 4.65, "第 3 步 reshape：(batch*h, n, p/h) = (4, 3, 4)",
        ha="center", fontsize=11.5)
labels_d = ["批量 0", "批量 1", "批量 2", "批量 3"]
for p in range(3):
    x = 8.4 + p * (4 * CELL + GAP) + 2 * CELL
    ax.text(x, 4.25, f"位置 {p}", ha="center", fontsize=8.5, color="#555")
for r, lab in enumerate(labels_d):
    y = 4.0 - r * PITCH
    ax.text(8.3, y - CELL / 2, lab, ha="right", va="center", fontsize=8.5)
    fc = HEAD0 if r % 2 == 0 else HEAD1
    row(ax, 8.4, y, [4, 4, 4], [fc, fc, fc])
ax.text(10.7, 1.95, "4 个批量依次是：样本 0 头 0、样本 0 头 1、样本 1 头 0、样本 1 头 1",
        ha="center", fontsize=9, color="#555")

# ---- 图例 ----
ax.add_patch(Rectangle((0.8, 0.75), 0.32, 0.32, facecolor=HEAD0, edgecolor=EDGE))
ax.text(1.25, 0.91, "头 0 的元素", va="center", fontsize=9.5)
ax.add_patch(Rectangle((3.2, 0.75), 0.32, 0.32, facecolor=HEAD1, edgecolor=EDGE))
ax.text(3.65, 0.91, "头 1 的元素", va="center", fontsize=9.5)
ax.text(7.2, 0.91, "每步只重新分组，元素本身不变", va="center", fontsize=9.5,
        color="#333")

fig.savefig("notes/figs/b24-transpose-qkv.png", bbox_inches="tight",
            facecolor="white")
print("saved notes/figs/b24-transpose-qkv.png")

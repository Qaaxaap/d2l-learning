"""生成 B23 讲义的注意力三步数据流图。

在开发机上跑（那里有 matplotlib 与中文字体）：
    python3 tools/figs/b23_attention_flow.py
输出：notes/figs/b23-attention-flow.png

三个张量进来，三步运算，一个张量出去。每步标形状。
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

Q_COLOR = "#dce8f7"
K_COLOR = "#fdecea"
V_COLOR = "#fff4d6"
MID_COLOR = "#e8f5e9"
EDGE = "#4a6b8a"

fig, ax = plt.subplots(figsize=(11.5, 7.6), dpi=150)
ax.set_xlim(0, 11.5)
ax.set_ylim(0, 7.6)
ax.axis("off")


def box(x, y, w, h, text, fc, fontsize=11.5):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08",
            facecolor=fc, edgecolor=EDGE, linewidth=1.4,
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, linespacing=1.6)


def arrow(x1, y1, x2, y2, text="", tx=None, ty=None):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                 arrowstyle="-|>", mutation_scale=16,
                                 linewidth=1.4, color=EDGE))
    if text:
        ax.text(tx if tx is not None else (x1 + x2) / 2,
                ty if ty is not None else (y1 + y2) / 2,
                text, ha="center", va="center", fontsize=10, color="#333")


# 三个输入（左列）
box(0.2, 5.6, 2.3, 1.0, "查询 Q\n(batch, n_q, d)", Q_COLOR)
box(0.2, 3.9, 2.3, 1.0, "键 K\n(batch, n_k, d)", K_COLOR)
box(0.2, 0.9, 2.3, 1.0, "值 V\n(batch, n_k, v)", V_COLOR)

# 三步（右上两格 + 右下一格）
box(3.1, 4.9, 3.1, 1.3,
    "第一步：打分\n$QK^\\top / \\sqrt{d}$\n(batch, n_q, n_k)", MID_COLOR, 11)
box(7.0, 4.9, 3.0, 1.3,
    "第二步：softmax\n沿键那一维归一化\n(batch, n_q, n_k)", MID_COLOR, 11)
box(7.0, 2.0, 3.0, 1.3,
    "第三步：加权求和\n$AV$\n(batch, n_q, v)", MID_COLOR, 11)

# 箭头
arrow(2.55, 6.1, 3.02, 5.95, "Q", 2.78, 6.25)
arrow(2.55, 4.4, 3.02, 5.25, "K", 2.78, 4.62)
arrow(6.25, 5.55, 6.92, 5.55)
arrow(8.5, 4.82, 8.5, 3.38)
arrow(2.55, 1.4, 6.92, 2.35, "V", 4.6, 1.6)

# 分数矩阵示意（中下）
mx, my, cell = 3.15, 2.55, 0.42
ax.text(mx + 2 * cell, my + 3 * cell + 0.28, "分数矩阵 (n_q, n_k)",
        ha="center", va="bottom", fontsize=10.5, color="#333")
for r in range(3):
    for c in range(4):
        fc = "#dfe9f5" if r == 0 else "white"
        ax.add_patch(Rectangle((mx + c * cell, my + (2 - r) * cell),
                               cell, cell, facecolor=fc,
                               edgecolor=EDGE, linewidth=1.0))
ax.text(mx + 2 * cell, my - 0.28, "一行 = 一个查询对全部键的分数", ha="center", va="top",
        fontsize=9.5, color="#555")

# 底部说明
ax.text(0.2, 0.18,
        "softmax 沿最后那一维（键）做，所以矩阵每一行的和都是 1。\n"
        "第三步用这些权重对各位置的 V 加权求和，得到一个与查询数同长的输出。",
        ha="left", va="bottom", fontsize=10.5, color="#333", linespacing=1.7)

fig.savefig("notes/figs/b23-attention-flow.png",
            bbox_inches="tight", facecolor="white")
print("saved notes/figs/b23-attention-flow.png")

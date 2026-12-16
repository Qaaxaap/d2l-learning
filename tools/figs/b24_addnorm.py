"""生成 B24 讲义的 AddNorm 数据流图。

在仓库根目录跑：
    python3 tools/figs/b24_addnorm.py
输出：notes/figs/b24-addnorm.png
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

EDGE = "#333333"
FILL_X = "#e6e6e6"
FILL_Y = "#f4f4f4"
FILL_DROP = "#cfcfcf"
FILL_LN = "#b8b8b8"

fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=180)
ax.set_xlim(0, 10.5)
ax.set_ylim(0, 5.4)
ax.axis("off")


def box(x, y, w, h, text, fc, fontsize=12.5, lw=1.4):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06",
            facecolor=fc, edgecolor=EDGE, linewidth=lw,
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, linespacing=1.55)


def arrow(x1, y1, x2, y2, lw=1.6, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=15,
        linewidth=lw, color=EDGE, linestyle=ls,
    ))


# 主数据流
box(0.25, 3.35, 1.85, 0.85, "X\n(batch, n, p)", FILL_X)
box(0.25, 1.55, 1.85, 0.85, "Y\n子层输出", FILL_Y)
box(2.65, 1.55, 1.55, 0.85, "Dropout\n概率", FILL_DROP)
ax.add_patch(Circle((5.25, 2.75), 0.30, facecolor="white", edgecolor=EDGE, linewidth=1.6))
ax.text(5.25, 2.75, "+", ha="center", va="center", fontsize=19, weight="bold")
box(6.15, 2.32, 1.85, 0.85, "LayerNorm\n(p)", FILL_LN)
box(8.65, 2.32, 1.50, 0.85, "输出\n同形状", "white")

arrow(2.15, 3.78, 4.95, 2.98)
arrow(2.15, 1.98, 2.58, 1.98)
arrow(4.25, 1.98, 4.98, 2.52)
arrow(5.55, 2.75, 6.08, 2.75)
arrow(8.05, 2.75, 8.58, 2.75)

ax.text(0.25, 4.55, "AddNorm(X, Y) = LayerNorm(Dropout(Y) + X)",
        fontsize=14.5, weight="bold", ha="left", va="center")
ax.text(2.48, 2.55, "只碰 Y", fontsize=11, color="#333333", ha="center", va="center")
ax.text(2.30, 4.02, "残差支路（不经过 Dropout）", fontsize=11, color="#333333", ha="left", va="center")

# 下方对照：正确 / 错误 / eval
ax.plot([0.25, 10.25], [1.02, 1.02], color="#999999", linewidth=1.0)

rows = [
    ("正确", "Dropout(Y) + X", "train 且 dropout=1：Dropout(Y)=0，输出 LayerNorm(X)"),
    ("误写", "Dropout(X + Y)", "train 且 dropout=1：X 也被清零，输出 LayerNorm(0)=0"),
    ("eval", "两种写法相同", "Dropout 恒等，输出都是 LayerNorm(X + Y)"),
]
y0 = 0.72
for i, (tag, mid, note) in enumerate(rows):
    y = y0 - i * 0.29
    ax.text(0.25, y, tag, fontsize=11.5, weight="bold" if tag == "误写" else "normal",
            ha="left", va="center", color="#222222")
    ax.text(0.95, y, mid, fontsize=11.5, ha="left", va="center", color="#222222")
    ax.text(4.35, y, note, fontsize=11.0, ha="left", va="center", color="#333333")

fig.savefig("notes/figs/b24-addnorm.png", bbox_inches="tight", facecolor="white")
print("saved notes/figs/b24-addnorm.png")

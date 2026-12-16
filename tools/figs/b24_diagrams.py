"""生成 B24 讲义的因果掩码与 AddNorm 数据流图。

在开发机上跑：
    python3 tools/figs/b24_diagrams.py
输出：
    notes/figs/b24-causal-mask.png
    notes/figs/b24-addnorm-flow.png
    notes/figs/b24-transformer-structure.png
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

EDGE = "#4a6b8a"
ALLOW = "#dce8f7"
BLOCK = "#f0f0f0"
SUBLAYER = "#fdecea"
RESIDUAL = "#e8f5e9"


def draw_mask():
    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=150)
    ax.set_xlim(-0.9, 4.6)
    ax.set_ylim(-0.8, 4.5)
    ax.axis("off")
    ax.set_title("掩蔽自注意力的下三角掩码", fontsize=13, pad=12)

    for i in range(4):
        for j in range(4):
            allowed = j <= i
            fc = ALLOW if allowed else BLOCK
            ax.add_patch(Rectangle((j, 3 - i), 1, 1, facecolor=fc,
                                   edgecolor=EDGE, linewidth=1.2))
            ax.text(j + 0.5, 3.5 - i, "允许" if allowed else "遮住",
                    ha="center", va="center", fontsize=10)
        ax.text(-0.2, 3.5 - i, f"查询 {i}", ha="right", va="center", fontsize=10)
    for j in range(4):
        ax.text(j + 0.5, 4.18, f"键 {j}", ha="center", va="bottom", fontsize=10)

    ax.text(1.5, -0.55, "valid_lens = [1, 2, 3, 4]", ha="center",
            va="center", fontsize=11, color="#356")
    fig.savefig("notes/figs/b24-causal-mask.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved notes/figs/b24-causal-mask.png")


def draw_addnorm():
    fig, ax = plt.subplots(figsize=(9.5, 4.2), dpi=150)
    ax.set_xlim(0, 9.5)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    ax.set_title("AddNorm 数据流", fontsize=13, pad=12)

    def box(x, y, w, h, text, fc):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fc,
                               edgecolor=EDGE, linewidth=1.3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=11)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=15, linewidth=1.3, color=EDGE))

    box(0.3, 2.7, 1.5, 0.8, "子层输出 Y", SUBLAYER)
    box(0.3, 0.9, 1.5, 0.8, "残差输入 X", RESIDUAL)
    box(2.5, 2.7, 1.5, 0.8, "Dropout", SUBLAYER)
    box(4.7, 1.8, 1.2, 0.8, "+", OTHER := "#ffffff")
    box(6.5, 1.8, 1.6, 0.8, "LayerNorm", ALLOW)
    box(8.4, 1.8, 0.9, 0.8, "输出", RESIDUAL)

    arrow(1.8, 3.1, 2.5, 3.1)
    arrow(4.0, 3.1, 4.9, 2.5)
    arrow(1.8, 1.3, 4.9, 1.9)
    arrow(5.9, 2.2, 6.5, 2.2)
    arrow(8.1, 2.2, 8.4, 2.2)

    ax.text(3.2, 3.7, "只丢子层输出", fontsize=10, color="#a33", ha="center")
    ax.text(2.9, 0.5, "残差 X 不经过 Dropout", fontsize=10, color="#356", ha="center")
    fig.savefig("notes/figs/b24-addnorm-flow.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved notes/figs/b24-addnorm-flow.png")


def draw_structure():
    fig, ax = plt.subplots(figsize=(12.5, 5.2), dpi=150)
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    ax.set_title("Transformer 整体结构", fontsize=13, pad=12)

    def box(x, y, w, h, text, fc):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fc,
                               edgecolor=EDGE, linewidth=1.3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=10.5, linespacing=1.5)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=15, linewidth=1.3, color=EDGE))

    # 编码器路径（上）
    box(0.3, 3.4, 1.6, 1.0, "源序列\n嵌入+位置编码", ALLOW)
    box(2.5, 3.4, 2.3, 1.0, "编码器块 × N\n自注意力 → FFN", ALLOW)
    box(5.4, 3.4, 2.1, 1.0, "编码器输出\n键值 K、V", ALLOW)
    arrow(1.9, 3.9, 2.5, 3.9)
    arrow(4.8, 3.9, 5.4, 3.9)

    # 解码器路径（下）
    box(0.3, 1.2, 1.6, 1.0, "目标序列\n嵌入+位置编码", SUBLAYER)
    box(2.5, 1.2, 2.3, 1.0, "解码器块 × N\n掩蔽注意力→交叉→FFN", SUBLAYER)
    box(5.4, 1.2, 1.8, 1.0, "线性层", RESIDUAL)
    box(7.6, 1.2, 1.2, 1.0, "输出", RESIDUAL)
    arrow(1.9, 1.7, 2.5, 1.7)
    arrow(4.8, 1.7, 5.4, 1.7)
    arrow(7.2, 1.7, 7.6, 1.7)

    # 交叉注意力：编码器输出 → 解码器块
    arrow(6.4, 3.4, 3.7, 2.2)
    ax.text(6.0, 2.75, "交叉注意力的 K、V", fontsize=10, color="#356", ha="center")

    fig.savefig("notes/figs/b24-transformer-structure.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved notes/figs/b24-transformer-structure.png")


if __name__ == "__main__":
    draw_mask()
    draw_addnorm()
    draw_structure()

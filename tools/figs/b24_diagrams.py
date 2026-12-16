"""生成 B24 讲义的示意图片。

从仓库根目录运行：
    python3 tools/figs/b24_diagrams.py

输出：
    notes/figs/b24-causal-mask.png
    notes/figs/b24-addnorm-flow.png
    notes/figs/b24-transformer-structure.png
    notes/figs/b24-multihead-flow.png
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

EDGE = "#4a6b8a"
ALLOW = "#e6f0fb"
BLOCK = "#d9d9d9"
SUBLAYER = "#f7d6d1"
RESIDUAL = "#d9eedb"
WHITE = "#ffffff"


def box(ax, x, y, w, h, text, fc, fontsize=10.5):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=EDGE, linewidth=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, linespacing=1.5)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=15, linewidth=1.3, color=EDGE))


def draw_mask():
    fig, ax = plt.subplots(figsize=(5.6, 4.7), dpi=150)
    ax.set_xlim(-0.9, 4.6)
    ax.set_ylim(-0.9, 4.5)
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

    ax.text(1.5, -0.62, "每一行的 valid_lens = [1, 2, 3, 4]", ha="center",
            va="center", fontsize=10.5, color="#356")
    fig.savefig("notes/figs/b24-causal-mask.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved notes/figs/b24-causal-mask.png")


def draw_addnorm():
    fig, ax = plt.subplots(figsize=(9.8, 4.2), dpi=150)
    ax.set_xlim(0, 9.8)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    ax.set_title("AddNorm 数据流", fontsize=13, pad=12)

    box(ax, 0.3, 2.7, 1.5, 0.8, "子层输出 Y", SUBLAYER)
    box(ax, 0.3, 0.9, 1.5, 0.8, "残差输入 X", RESIDUAL)
    box(ax, 2.5, 2.7, 1.5, 0.8, "Dropout", SUBLAYER)
    box(ax, 4.7, 1.8, 1.2, 0.8, "+", WHITE)
    box(ax, 6.5, 1.8, 1.7, 0.8, "LayerNorm", ALLOW)
    box(ax, 8.7, 1.8, 0.9, 0.8, "输出", RESIDUAL)

    arrow(ax, 1.8, 3.1, 2.5, 3.1)
    arrow(ax, 4.0, 3.1, 4.9, 2.5)
    arrow(ax, 1.8, 1.3, 4.9, 1.9)
    arrow(ax, 5.9, 2.2, 6.5, 2.2)
    arrow(ax, 8.2, 2.2, 8.7, 2.2)

    ax.text(3.25, 3.75, "Dropout 只作用于子层输出", fontsize=10, color="#a33",
            ha="center")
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

    box(ax, 0.3, 3.4, 1.6, 1.0, "源序列\n嵌入+位置编码", ALLOW)
    box(ax, 2.5, 3.4, 2.3, 1.0, "编码器块 × N\n自注意力 → FFN", ALLOW)
    box(ax, 5.4, 3.4, 2.1, 1.0, "编码器输出\n键值 K、V", ALLOW)
    arrow(ax, 1.9, 3.9, 2.5, 3.9)
    arrow(ax, 4.8, 3.9, 5.4, 3.9)

    box(ax, 0.3, 1.2, 1.6, 1.0, "目标序列\n嵌入+位置编码", SUBLAYER)
    box(ax, 2.5, 1.2, 2.3, 1.0, "解码器块 × N\n掩蔽注意力→交叉→FFN", SUBLAYER)
    box(ax, 5.4, 1.2, 1.8, 1.0, "线性层", RESIDUAL)
    box(ax, 7.6, 1.2, 1.2, 1.0, "输出", RESIDUAL)
    arrow(ax, 1.9, 1.7, 2.5, 1.7)
    arrow(ax, 4.8, 1.7, 5.4, 1.7)
    arrow(ax, 7.2, 1.7, 7.6, 1.7)

    arrow(ax, 6.4, 3.4, 3.7, 2.2)
    ax.text(6.0, 2.75, "交叉注意力的 K、V", fontsize=10, color="#356", ha="center")

    fig.savefig("notes/figs/b24-transformer-structure.png", bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print("saved notes/figs/b24-transformer-structure.png")


def draw_multihead():
    fig, ax = plt.subplots(figsize=(13.5, 3.2), dpi=150)
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    ax.set_title("多头注意力的数据流", fontsize=13, pad=12)

    box(ax, 0.2, 1.05, 1.35, 1.1, "查询 q\n键 k\n值 v", ALLOW, fontsize=10)
    box(ax, 1.95, 1.05, 1.9, 1.1, "三个线性层\nW_q、W_k、W_v", ALLOW, fontsize=10)
    box(ax, 4.25, 1.05, 1.9, 1.1, "拆成 h 个头\ntranspose_qkv", ALLOW, fontsize=10)
    box(ax, 6.55, 1.05, 2.25, 1.1, "h 个头并行\n缩放点积注意力", SUBLAYER, fontsize=10)
    box(ax, 9.2, 1.05, 1.9, 1.1, "拼接\ntranspose_output", ALLOW, fontsize=10)
    box(ax, 11.5, 1.05, 1.0, 1.1, "W_o", RESIDUAL, fontsize=10)
    box(ax, 12.75, 1.05, 0.7, 1.1, "输出", RESIDUAL, fontsize=10)

    arrow(ax, 1.55, 1.6, 1.95, 1.6)
    arrow(ax, 3.85, 1.6, 4.25, 1.6)
    arrow(ax, 6.15, 1.6, 6.55, 1.6)
    arrow(ax, 8.8, 1.6, 9.2, 1.6)
    arrow(ax, 11.1, 1.6, 11.5, 1.6)
    arrow(ax, 12.5, 1.6, 12.75, 1.6)

    ax.text(0.85, 0.55, "形状\n(batch, n, p)", ha="center", va="center",
            fontsize=8.5, color="#555", linespacing=1.4)
    ax.text(5.2, 0.55, "(batch*h, n, p/h)", ha="center", va="center",
            fontsize=8.5, color="#555")
    ax.text(10.15, 0.55, "(batch, n, p)", ha="center", va="center",
            fontsize=8.5, color="#555")

    fig.savefig("notes/figs/b24-multihead-flow.png", bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print("saved notes/figs/b24-multihead-flow.png")


if __name__ == "__main__":
    draw_mask()
    draw_addnorm()
    draw_structure()
    draw_multihead()

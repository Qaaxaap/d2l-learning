"""生成 B23 讲义的两种注意力打分函数对照图。

在开发机上跑：
    python3 tools/figs/b23_additive_vs_dot.py
输出：notes/figs/b23-additive-vs-dot.png

左边是加性注意力，右边是缩放点积注意力。两边输入一样，中间运算不一样。
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ADD_COLOR = "#dce8f7"
DOT_COLOR = "#e8f5e9"
PARAM_COLOR = "#fdecea"
EDGE = "#4a6b8a"

fig, ax = plt.subplots(figsize=(12.6, 7.8), dpi=150)
ax.set_xlim(0, 12.6)
ax.set_ylim(0, 7.8)
ax.axis("off")


def box(x, y, w, h, text, fc, fs=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06",
                                facecolor=fc, edgecolor=EDGE, linewidth=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, linespacing=1.5)


def arrow(x1, y1, x2, y2, label="", lx=None, ly=None, fs=9):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=14, linewidth=1.2, color=EDGE))
    if label:
        ax.text(lx if lx is not None else (x1 + x2) / 2,
                ly if ly is not None else (y1 + y2) / 2,
                label, ha="center", va="center", fontsize=fs, color="#333")


# 标题
ax.text(2.9, 7.3, "加性注意力  (additive)", ha="center", fontsize=13.5, fontweight="bold")
ax.text(9.6, 7.3, "缩放点积注意力  (scaled dot-product)",
        ha="center", fontsize=13.5, fontweight="bold")

# 分隔线
ax.plot([6.2, 6.2], [0.5, 7.0], color="#bbb", linewidth=1.0, linestyle="--")

# ---------- 左：加性 ----------
box(0.3, 5.9, 2.3, 0.85, "q\n(n_q, q)", ADD_COLOR)
box(3.0, 5.9, 2.3, 0.85, "k\n(n_k, k)", ADD_COLOR)

box(0.3, 4.5, 2.3, 0.85, "$W_q$\n(h, q)", PARAM_COLOR)
box(3.0, 4.5, 2.3, 0.85, "$W_k$\n(h, k)", PARAM_COLOR)

box(0.9, 3.15, 3.7, 1.05,
    "先加维再相加\n$(n_q,1,h) + (1,n_k,h)$ 广播\n→ $(n_q, n_k, h)$", ADD_COLOR, 9.2)
box(0.9, 2.2, 3.7, 0.7, "tanh", ADD_COLOR, 10)
box(0.9, 1.2, 3.7, 0.8, "$w_v^\\top$\n(h → 1)", PARAM_COLOR, 10)
box(0.9, 0.2, 3.7, 0.75, "分数 (n_q, n_k)", DOT_COLOR, 10)

arrow(1.45, 5.9, 1.45, 5.37)
arrow(4.15, 5.9, 4.15, 5.37)
arrow(1.45, 4.5, 1.45, 4.23, "$(n_q,h)$", 1.90, 4.38, 8.5)
arrow(4.15, 4.5, 4.15, 4.23, "$(n_k,h)$", 4.60, 4.38, 8.5)
arrow(2.75, 3.15, 2.75, 3.02)
arrow(2.75, 2.2, 2.75, 2.02)
arrow(2.75, 1.2, 2.75, 0.97)

# ---------- 右：点积 ----------
box(7.0, 5.9, 2.3, 0.85, "Q\n(n_q, d)", DOT_COLOR, 10.5)
box(9.7, 5.9, 2.3, 0.85, "K\n(n_k, d)", DOT_COLOR, 10.5)

box(7.0, 4.3, 5.0, 0.85, "矩阵乘  $Q K^\\top$  →  (n_q, n_k)", DOT_COLOR, 10.5)
box(7.0, 3.0, 5.0, 0.8, "除以 $\\sqrt{d}$", DOT_COLOR, 10.5)
box(7.0, 1.7, 5.0, 0.8, "分数 (n_q, n_k)", DOT_COLOR, 10.5)

arrow(8.15, 5.9, 8.4, 5.17)
arrow(10.85, 5.9, 10.6, 5.17)
arrow(9.5, 4.3, 9.5, 3.82)
arrow(9.5, 3.0, 9.5, 2.52)

# 参数对比框
ax.text(7.0, 1.1,
        "无额外参数。分数直接由点积给出。\n要求 query 与 key 最后一维相同，都是 d。",
        ha="left", va="center", fontsize=10.5, linespacing=1.6, color="#333")

ax.text(0.3, 0.9,
        "", ha="left", va="center", fontsize=10.5)

# 底部说明
ax.text(0.3, -0.35,
        "左：两个投影把 q 与 k 映射到同一个隐藏维 h。相加前要先加维，把 $(n_q,h)$ 与 $(n_k,h)$\n"
        "变成 $(n_q,1,h)$ 与 $(1,n_k,h)$，靠广播得到每个查询与每个键的组合。\n"
        "右：每对查询与键算一个点积，用矩阵乘一次算完，再除以 $\\sqrt{d}$ 压住方差。\n"
        "Q 与 K 的最后一维必须相同。",
        ha="left", va="top", fontsize=10.5, linespacing=1.8, color="#333")

fig.savefig("notes/figs/b23-additive-vs-dot.png",
            bbox_inches="tight", facecolor="white")
print("saved notes/figs/b23-additive-vs-dot.png")

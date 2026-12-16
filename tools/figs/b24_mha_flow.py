"""生成 B24 讲义的多头注意力数据流图。

在仓库根目录跑：
    python3 tools/figs/b24_mha_flow.py
输出：notes/figs/b24-mha-flow.png
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(12.0, 7.8), dpi=180)
ax.set_xlim(0, 12.0)
ax.set_ylim(0, 7.8)
ax.axis("off")

EDGE = "#333333"


def box(x, y, w, h, text, fc="#f2f2f2", fontsize=11.5, lw=1.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                facecolor=fc, edgecolor=EDGE, linewidth=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, linespacing=1.5)


def arrow(x1, y1, x2, y2, lw=1.5):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=15, linewidth=lw, color=EDGE))


ax.text(0.2, 7.52,
        "b=2，n_q=3，n_k=5，p=8，h=2，d_head=4；query_size=4，key_size=6，value_size=7",
        fontsize=11.5, ha="left", va="center", color="#333333")

lanes = [
    ("queries\n(2, 3, 4)", "w_q\n(2, 3, 8)", "transpose_qkv\n(4, 3, 4)", "q (4,3,4)", 6.65),
    ("keys\n(2, 5, 6)", "w_k\n(2, 5, 8)", "transpose_qkv\n(4, 5, 4)", "k (4,5,4)", 5.55),
    ("values\n(2, 5, 7)", "w_v\n(2, 5, 8)", "transpose_qkv\n(4, 5, 4)", "v (4,5,4)", 4.45),
]
for inp, proj, trans, right_label, cy in lanes:
    box(0.2, cy - 0.30, 1.75, 0.60, inp, fc="#ededed")
    arrow(1.98, cy, 2.25, cy)
    box(2.25, cy - 0.30, 1.30, 0.60, proj, fc="#f8f8f8")
    arrow(3.57, cy, 3.86, cy)
    box(3.86, cy - 0.30, 1.48, 0.60, trans, fc="#e2e2e2")
    arrow(5.36, cy, 7.38, cy)
    ax.text(6.35, cy + 0.18, right_label, ha="center", va="center", fontsize=10.8,
            family="DejaVu Sans Mono", color="#333333")

box(7.40, 3.95, 3.72, 2.95,
    "F.scaled_dot_product_attention\n"
    "q (4,3,4) · k (4,5,4) · v (4,5,4)\n"
    "attn_mask (4,1,5) 或 (4,3,5)\n"
    "dropout_p：train 传 dropout，eval 传 0\n"
    "一次调用 → (4,3,4)",
    fc="#dcdcdc", fontsize=11.0)

# 输出路径
arrow(9.26, 3.93, 9.26, 3.47)
box(7.85, 2.80, 2.85, 0.65, "transpose_output\n(4,3,4) → (2,3,8)", fc="#f8f8f8", fontsize=10.8)
arrow(9.26, 2.78, 9.26, 2.40)
box(7.85, 1.72, 2.85, 0.65, "w_o\n(2,3,8) → (2,3,8)", fc="#e2e2e2", fontsize=10.8)
arrow(9.26, 1.70, 9.26, 1.32)
box(7.85, 0.62, 2.85, 0.65, "输出 (2,3,8)", fc="#cfcfcf", fontsize=11.2)

# valid_lens 与掩码
box(0.2, 2.55, 1.75, 0.72, "valid_lens (2,)\n[3, 4]", fc="#ededed", fontsize=10.8)
arrow(1.98, 2.91, 2.24, 2.91)
box(2.24, 2.55, 2.15, 0.72, "repeat_interleave(2)\n[3, 3, 4, 4]", fc="#f8f8f8", fontsize=10.6)
arrow(4.42, 2.91, 4.68, 2.91)
box(4.68, 2.48, 2.30, 0.86, "键下标 < 有效长度\nTrue = 允许\nmask (4, 1, 5)", fc="#e2e2e2", fontsize=10.4)
arrow(6.72, 3.34, 7.52, 3.95)

ax.text(0.2, 2.05,
        "一维 valid_lens (batch,) → 掩码 (batch*h, 1, n_k)；\n"
        "二维 (batch, n_q) → 掩码 (batch*h, n_q, n_k)。",
        fontsize=10.6, ha="left", va="center", linespacing=1.55, color="#333333")
ax.text(0.2, 1.42,
        "行顺序是 (b0h0, b0h1, b1h0, b1h1)；repeat_interleave 按样本连续重复，\n"
        "repeat 会把整块复制。",
        fontsize=10.6, ha="left", va="center", linespacing=1.55, color="#333333")
ax.text(0.2, 0.80,
        "每头维数 d_head = p/h = 4；SDPA 默认按 1/sqrt(d_head) 缩放。",
        fontsize=10.6, ha="left", va="center", color="#333333")

fig.savefig("notes/figs/b24-mha-flow.png", bbox_inches="tight", facecolor="white")
print("saved notes/figs/b24-mha-flow.png")

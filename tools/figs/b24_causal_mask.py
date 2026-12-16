"""生成 B24 讲义的因果掩码图。

在仓库根目录跑：
    python3 tools/figs/b24_causal_mask.py
输出：notes/figs/b24-causal-mask.png
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(11.6, 5.4), dpi=180)
ax.set_xlim(0, 11.6)
ax.set_ylim(0, 5.4)
ax.axis("off")

# 左：4×4 掩码
x0, y0, cell = 1.35, 0.95, 0.72
ax.text(0.35, y0 + 4 * cell + 0.55, "因果掩码：查询 t 只能看键 0..t",
        fontsize=13.2, weight="bold", ha="left", va="center")

for j in range(4):
    ax.text(x0 + j * cell + cell / 2, y0 + 4 * cell + 0.22, f"k{j}",
            ha="center", va="center", fontsize=11.5, color="#333333")
for i in range(4):
    cy = y0 + (3 - i) * cell + cell / 2
    ax.text(x0 - 0.15, cy, f"q{i}  长度 {i + 1}", ha="right", va="center", fontsize=11.5)
    for j in range(4):
        x = x0 + j * cell
        y = y0 + (3 - i) * cell
        if j <= i:
            ax.add_patch(Rectangle((x, y), cell, cell, facecolor="#f2f2f2",
                                   edgecolor="#333333", linewidth=1.0))
            ax.text(x + cell / 2, y + cell / 2, "允许", ha="center", va="center",
                    fontsize=9.5, color="#222222")
        else:
            ax.add_patch(Rectangle((x, y), cell, cell, facecolor="#555555",
                                   edgecolor="#333333", linewidth=1.0))
            ax.text(x + cell / 2, y + cell / 2, "禁", ha="center", va="center",
                    fontsize=13, color="white")

ax.text(x0, 0.36,
        "行 = 查询，列 = 键；对角线及其左下为 True，右上为 False。",
        ha="left", va="center", fontsize=10.8, color="#333333")

# 右：dec_valid_lens 与 1D 对照
bx, by, bw, bh = 5.0, 3.22, 6.3, 1.62
ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.08",
                            facecolor="#fafafa", edgecolor="#555555", linewidth=1.2))
ax.text(bx + 0.22, by + bh - 0.30, "dec_valid_lens：形状 (batch, n_q) = (2, 4)",
        fontsize=11.2, weight="bold", ha="left", va="center")
ax.text(bx + 0.22, by + bh - 0.82,
        "[[1, 2, 3, 4],\n [1, 2, 3, 4]]",
        fontsize=12.5, ha="left", va="center", linespacing=1.5,
        family="DejaVu Sans Mono")

ax.text(bx, 2.72,
        "二维：每一行对应一个查询的有效长度；查询 t 看到键 0..t。",
        fontsize=11.5, ha="left", va="center", color="#222222")
ax.text(bx, 2.22,
        "若只写一维 torch.arange(1, 5)：",
        fontsize=11.5, weight="bold", ha="left", va="center", color="#222222")
ax.text(bx + 0.15, 1.75,
        "batch=2：按头展开后的长度行数与查询对不上，SDPA 广播报错。",
        fontsize=11.0, ha="left", va="center", color="#333333")
ax.text(bx + 0.15, 1.27,
        "batch=4：样本 i 的所有查询共用长度 i+1；样本 3 的查询 0 看到键 0..3，",
        fontsize=11.0, ha="left", va="center", color="#333333")
ax.text(bx + 0.15, 0.85,
        "未来泄漏；前面的样本又只能看固定的短前缀。",
        fontsize=11.0, ha="left", va="center", color="#333333")

fig.savefig("notes/figs/b24-causal-mask.png", bbox_inches="tight", facecolor="white")
print("saved notes/figs/b24-causal-mask.png")

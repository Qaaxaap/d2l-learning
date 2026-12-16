"""生成 B24 讲义的位置编码图。

在仓库根目录跑：
    python3 tools/figs/b24_positional.py
输出：notes/figs/b24-positional.png
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def make_P(d, max_len):
    position = torch.arange(max_len, dtype=torch.float32).reshape(-1, 1)
    div = torch.pow(10000.0, torch.arange(0, d, 2, dtype=torch.float32) / d)
    grid = position / div
    P = torch.zeros((max_len, d))
    P[:, 0::2] = torch.sin(grid)
    P[:, 1::2] = torch.cos(grid)
    return P


fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(11.5, 4.7), dpi=180,
    gridspec_kw={"width_ratios": [1.05, 1.0]},
)

# 左：d=8 时部分列随位置的变化
P8 = make_P(8, 16)
styles = {
    0: ("#000000", "-", "列 0：sin，ω=1"),
    1: ("#000000", "--", "列 1：cos，ω=1"),
    2: ("#555555", "-", "列 2：sin，ω=0.1"),
    3: ("#555555", "--", "列 3：cos，ω=0.1"),
    6: ("#999999", ":", "列 6：sin，ω=0.001"),
    7: ("#999999", "-.", "列 7：cos，ω=0.001"),
}
x = list(range(16))
for col, (color, ls, label) in styles.items():
    ax1.plot(x, P8[:, col].numpy(), color=color, linestyle=ls, linewidth=2.0,
             marker="o" if col in (0, 2, 6) else None, markersize=3, label=label)
ax1.axhline(0, color="#bbbbbb", linewidth=0.8)
ax1.set_xlim(-0.3, 15.3)
ax1.set_ylim(-1.1, 1.1)
ax1.set_xlabel("位置 i", fontsize=12)
ax1.set_ylabel("编码值", fontsize=12)
ax1.set_title("d=8：被选中列随位置的变化", fontsize=13.5, pad=8)
ax1.legend(fontsize=9.6, loc="lower left", ncol=2, frameon=True, framealpha=0.95, labelspacing=0.4)
ax1.tick_params(labelsize=10)
ax1.grid(axis="y", color="#e8e8e8", linewidth=0.7)

# 右：d=16 前 32 个位置的编码表
P16 = make_P(16, 32).numpy()
im = ax2.imshow(P16, aspect="auto", origin="lower", cmap="Greys", vmin=-1, vmax=1,
                interpolation="nearest")
ax2.set_xlabel("列（维度 0..15）", fontsize=12)
ax2.set_ylabel("行（位置 i = 0..31）", fontsize=12)
ax2.set_title("d=16：P 的前 32 行", fontsize=13.5, pad=8)
ax2.set_xticks(range(0, 16, 2))
ax2.set_yticks(range(0, 32, 8))
ax2.tick_params(labelsize=10)
cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
cbar.set_label("编码值", fontsize=11)
cbar.ax.tick_params(labelsize=9)

fig.text(0.5, 0.015,
         "低列（高频率）变化快，高列（低频率）变化慢；每一对 (2j, 2j+1) 是同一频率的 sin 与 cos。",
         ha="center", va="bottom", fontsize=11.5, color="#333333")

fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig("notes/figs/b24-positional.png", bbox_inches="tight", facecolor="white")
print("saved notes/figs/b24-positional.png")

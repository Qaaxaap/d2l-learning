"""生成 B23 讲义的掩蔽过程图。

在开发机上跑：
    python3 tools/figs/b23_mask_matrix.py
输出：notes/figs/b23-mask-matrix.png

四个矩阵从左到右：原始分数、掩码、填了 -1e6、softmax 之后。
数字是真实算出来的，不是示意。
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

EDGE = "#4a6b8a"
MASK_COLOR = "#f6d6d6"
ZERO_COLOR = "#e8f5e9"

scores = torch.tensor([
    [2.0, 1.0, 3.0, 0.5],
    [1.0, 2.0, 1.0, 1.0],
    [3.0, 3.0, 2.0, 1.0],
])
valid_len = torch.tensor([3, 4, 4])           # 第 0 行只有前 3 个键有效
mask = torch.arange(4)[None, :] >= valid_len[:, None]
masked = scores.masked_fill(mask, -1e6)
probs = torch.softmax(masked, dim=-1)

fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.4), dpi=150)
axes = axes.flatten()
titles = ["原始分数", "掩码 (True = 要盖掉)", "填 -1e6", "softmax 之后"]
matrices = [scores, mask, masked, probs]
fmt = ["{:.1f}", "{}", "{:.0f}", "{:.2f}"]

for ax, title, m, f in zip(axes, titles, matrices, fmt):
    ax.set_title(title, fontsize=13, pad=14)
    ax.set_xlim(-0.6, 4.6)
    ax.set_ylim(-0.6, 3.6)
    ax.axis("off")
    arr = m.numpy() if hasattr(m, "numpy") else np.array(m)
    for r in range(3):
        for c in range(4):
            v = arr[r, c]
            fc = "white"
            if title.startswith("掩码") and v:
                fc = MASK_COLOR
            elif title.startswith("填") and v <= -1e5:
                fc = MASK_COLOR
            elif title.startswith("softmax") and abs(v) < 1e-6:
                fc = ZERO_COLOR
            ax.add_patch(Rectangle((c, 2 - r), 1, 1, facecolor=fc,
                                   edgecolor=EDGE, linewidth=1.2))
            text = f.format(v)
            if title.startswith("填") and v <= -1e5:
                text = "-1e6"
            ax.text(c + 0.5, 2 - r + 0.5, text, ha="center", va="center",
                    fontsize=11.5)

# 行标签
for ax in axes:
    for r, name in enumerate(["q0", "q1", "q2"]):
        ax.text(-0.12, 2 - r + 0.5, name, ha="right", va="center",
                fontsize=11, color="#555")

# 列标签只在第一个图上方
for c, name in enumerate(["k0", "k1", "k2", "k3"]):
    axes[0].text(c + 0.5, 3.18, name, ha="center", va="bottom",
                 fontsize=11, color="#555")

# 底部说明
fig.text(0.5, 0.03,
         "valid_lens = [3, 4, 4]，所以第 0 个查询的第 4 个键是 padding。\n"
         "softmax 之后它的权重是 0，每行加起来仍然是 1。",
         ha="center", va="bottom", fontsize=12, linespacing=1.7)

fig.tight_layout(rect=[0, 0.07, 1, 1], h_pad=2.2)
fig.savefig("notes/figs/b23-mask-matrix.png",
            bbox_inches="tight", facecolor="white")
print("saved notes/figs/b23-mask-matrix.png")
print("probs =")
print(probs)

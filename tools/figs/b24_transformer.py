"""生成 B24 讲义的 Transformer 结构图。

在仓库根目录跑：
    python3 tools/figs/b24_transformer.py
输出：notes/figs/b24-transformer.png
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(12.0, 9.3), dpi=180)
ax.set_xlim(0, 12.0)
ax.set_ylim(0, 9.3)
ax.axis("off")

EDGE = "#333333"
ENC_L = 0.45
ENC_W = 4.35
DEC_L = 6.55
DEC_W = 5.0


def box(x, y, w, h, text, fc="#f2f2f2", fontsize=11.0, lw=1.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                facecolor=fc, edgecolor=EDGE, linewidth=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, linespacing=1.45,
            weight="bold" if bold else "normal")


def arrow(x1, y1, x2, y2, lw=1.4):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=14, linewidth=lw, color=EDGE))


ax.text(ENC_L, 9.02, "编码器", fontsize=14, weight="bold", ha="left", va="center")
ax.text(DEC_L, 9.02, "解码器", fontsize=14, weight="bold", ha="left", va="center")

# ---------------- 编码器 ----------------
box(ENC_L, 8.35, ENC_W, 0.52, "源词元索引  (batch, n_src)", fc="#ededed")
arrow(ENC_L + ENC_W / 2, 8.33, ENC_L + ENC_W / 2, 8.03)
box(ENC_L, 7.45, ENC_W, 0.56, "嵌入 × √p  +  位置编码", fc="#e2e2e2")
arrow(ENC_L + ENC_W / 2, 7.43, ENC_L + ENC_W / 2, 6.97)

# 编码器块外框
ax.add_patch(FancyBboxPatch((ENC_L - 0.12, 3.55), ENC_W + 0.24, 3.40,
                            boxstyle="round,pad=0.06", facecolor="#fafafa",
                            edgecolor="#555555", linewidth=1.5))
ax.text(ENC_L - 0.02, 6.72, "编码器块 × N", fontsize=11.5, weight="bold",
        ha="left", va="center")
box(ENC_L, 5.95, ENC_W, 0.56, "多头自注意力\nQ = K = V = X，valid_lens", fc="#e8e8e8")
arrow(ENC_L + ENC_W / 2, 5.93, ENC_L + ENC_W / 2, 5.77)
box(ENC_L, 5.27, ENC_W, 0.44, "AddNorm", fc="#d6d6d6")
arrow(ENC_L + ENC_W / 2, 5.25, ENC_L + ENC_W / 2, 5.08)
box(ENC_L, 4.42, ENC_W, 0.62, "基于位置的前馈网络\n两层 Linear + ReLU", fc="#e8e8e8")
arrow(ENC_L + ENC_W / 2, 4.40, ENC_L + ENC_W / 2, 4.24)
box(ENC_L, 3.78, ENC_W, 0.44, "AddNorm", fc="#d6d6d6")

arrow(ENC_L + ENC_W / 2, 3.53, ENC_L + ENC_W / 2, 3.48)
box(ENC_L, 2.92, ENC_W, 0.54, "enc_outputs  (batch, n_src, p)", fc="#d0d0d0", bold=True)
ax.text(ENC_L, 2.55, "每个块保持形状 (batch, n_src, p) 不变", fontsize=10.5,
        ha="left", va="center", color="#333333")

# ---------------- 解码器 ----------------
box(DEC_L, 8.35, DEC_W, 0.52, "目标输入 labels[:, :-1]  (batch, n_tgt)", fc="#ededed")
arrow(DEC_L + DEC_W / 2, 8.33, DEC_L + DEC_W / 2, 8.03)
box(DEC_L, 7.45, DEC_W, 0.56, "嵌入 × √p  +  位置编码", fc="#e2e2e2")
arrow(DEC_L + DEC_W / 2, 7.43, DEC_L + DEC_W / 2, 6.97)

# 解码器块外框
ax.add_patch(FancyBboxPatch((DEC_L - 0.12, 1.82), DEC_W + 0.24, 5.12,
                            boxstyle="round,pad=0.06", facecolor="#fafafa",
                            edgecolor="#555555", linewidth=1.5))
ax.text(DEC_L - 0.02, 6.72, "解码器块 × N", fontsize=11.5, weight="bold",
        ha="left", va="center")
box(DEC_L, 5.95, DEC_W, 0.56, "掩蔽多头自注意力\nQ = K = V = X，dec_valid_lens（因果）", fc="#e8e8e8")
arrow(DEC_L + DEC_W / 2, 5.93, DEC_L + DEC_W / 2, 5.77)
box(DEC_L, 5.27, DEC_W, 0.44, "AddNorm", fc="#d6d6d6")
arrow(DEC_L + DEC_W / 2, 5.25, DEC_L + DEC_W / 2, 4.97)
ax.text(DEC_L + DEC_W / 2 + 0.32, 5.10, "Y", fontsize=12, weight="bold",
        ha="left", va="center", color="#222222")

box(DEC_L, 4.26, DEC_W, 0.68,
    "交叉注意力\n查询 Q = Y；键、值 K = V = enc_outputs\nenc_valid_lens", fc="#e8e8e8")
arrow(DEC_L + DEC_W / 2, 4.24, DEC_L + DEC_W / 2, 4.01)
box(DEC_L, 3.53, DEC_W, 0.44, "AddNorm", fc="#d6d6d6")
arrow(DEC_L + DEC_W / 2, 3.51, DEC_L + DEC_W / 2, 3.34)
box(DEC_L, 2.70, DEC_W, 0.60, "基于位置的前馈网络\n两层 Linear + ReLU", fc="#e8e8e8")
arrow(DEC_L + DEC_W / 2, 2.68, DEC_L + DEC_W / 2, 2.52)
box(DEC_L, 2.05, DEC_W, 0.44, "AddNorm", fc="#d6d6d6")

arrow(DEC_L + DEC_W / 2, 1.80, DEC_L + DEC_W / 2, 1.63)
box(DEC_L, 1.10, DEC_W, 0.54, "nn.Linear(p, vocab_size)", fc="#e2e2e2")
arrow(DEC_L + DEC_W / 2, 1.08, DEC_L + DEC_W / 2, 0.95)
box(DEC_L, 0.40, DEC_W, 0.54, "logits  (batch, n_tgt, vocab_size)", fc="#d0d0d0", bold=True)
ax.text(DEC_L, 0.06, "训练目标 labels[:, 1:] 与 logits 算损失", fontsize=10.2,
        ha="left", va="bottom", color="#333333")

# 编码器输出 -> 交叉注意力（折线，避开两列之间的文字）
arrow(ENC_L + ENC_W, 3.18, 6.25, 3.18, lw=1.6)
arrow(6.25, 3.18, 6.25, 4.48, lw=1.6)
arrow(6.25, 4.55, DEC_L + 0.02, 4.55, lw=1.6)
ax.text(5.42, 3.80, "enc_outputs\n+ enc_valid_lens", fontsize=9.4,
        ha="center", va="center", color="#222222", linespacing=1.4)

# 说明
ax.text(ENC_L, 1.42,
        "训练时整段目标一次输入，因果掩码挡住未来；\n"
        "Y 是第一子层经 AddNorm 后的输出。",
        fontsize=10.3, ha="left", va="top", linespacing=1.6, color="#333333")

fig.savefig("notes/figs/b24-transformer.png", bbox_inches="tight", facecolor="white")
print("saved notes/figs/b24-transformer.png")

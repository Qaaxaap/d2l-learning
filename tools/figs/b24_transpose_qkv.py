"""生成 B24 讲义的 transpose_qkv 三步与直接 reshape 对照图。

在仓库根目录跑：
    python3 tools/figs/b24_transpose_qkv.py
输出：notes/figs/b24-transpose-qkv.png
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(12.0, 9.2), dpi=180)
ax.set_xlim(0, 12.0)
ax.set_ylim(0, 9.2)
ax.axis("off")

EDGE = "#333333"


def pair(x, y, text, w=0.86, h=0.36, fc="#efefef"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03",
                                facecolor=fc, edgecolor=EDGE, linewidth=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=11.5, family="DejaVu Sans Mono")


def down_arrow(x, y1, y2):
    ax.add_patch(FancyArrowPatch((x, y1), (x, y2), arrowstyle="-|>",
                                 mutation_scale=16, linewidth=1.7, color=EDGE))


def left_table(rows, ys, headers, header_y):
    for (b, t), y in zip(rows, ys):
        ax.text(0.35, y + 0.18, f"({b},{t})", ha="left", va="center", fontsize=11.3)
    for hx, htext in zip((1.78, 2.75), headers):
        ax.text(hx, header_y, htext, ha="center", va="center", fontsize=11.3)


# ---------------- 左：正确三步 ----------------
ax.text(0.35, 8.85, "正确：reshape → permute → reshape", fontsize=14.0,
        weight="bold", ha="left", va="center")

step1 = [
    ("b0", "t0", "[0, 1]", "[2, 3]"),
    ("b0", "t1", "[4, 5]", "[6, 7]"),
    ("b1", "t0", "[8, 9]", "[10, 11]"),
    ("b1", "t1", "[12, 13]", "[14, 15]"),
]
ax.text(0.35, 8.38, "① reshape → (2, 2, 2, 2)：按 (b, t) 拆出两个头",
        fontsize=11.8, ha="left", va="center")
ys1 = [7.55, 7.07, 6.59, 6.11]
left_table([(r[0], r[1]) for r in step1], ys1, ["头 0", "头 1"], 8.02)
for r, y in zip(step1, ys1):
    pair(1.35, y, r[2])
    pair(2.32, y, r[3])

down_arrow(2.35, 5.89, 5.61)

step2 = [
    ("b0", "h0", "[0, 1]", "[4, 5]"),
    ("b0", "h1", "[2, 3]", "[6, 7]"),
    ("b1", "h0", "[8, 9]", "[12, 13]"),
    ("b1", "h1", "[10, 11]", "[14, 15]"),
]
ax.text(0.35, 5.35, "② permute(0, 2, 1, 3) → (2, 2, 2, 2)：按 (b, h) 排",
        fontsize=11.8, ha="left", va="center")
ys2 = [4.52, 4.04, 3.56, 3.08]
left_table([(r[0], r[1]) for r in step2], ys2, ["t0", "t1"], 4.99)
for r, y in zip(step2, ys2):
    pair(1.35, y, r[2])
    pair(2.32, y, r[3])

down_arrow(2.35, 2.86, 2.58)

step3 = [
    ("行 0", "(b0,h0)", "[0, 1]", "[4, 5]"),
    ("行 1", "(b0,h1)", "[2, 3]", "[6, 7]"),
    ("行 2", "(b1,h0)", "[8, 9]", "[12, 13]"),
    ("行 3", "(b1,h1)", "[10, 11]", "[14, 15]"),
]
ax.text(0.35, 2.45, "③ reshape → (4, 2, 2)：先 batch 后 head",
        fontsize=11.8, ha="left", va="center")
ys3 = [1.87, 1.42, 0.97, 0.52]
for r, y in zip(step3, ys3):
    ax.text(0.35, y + 0.18, r[0], ha="left", va="center", fontsize=11.3)
    ax.text(1.02, y + 0.18, r[1], ha="left", va="center", fontsize=10.6, color="#444444")
    pair(1.92, y, r[2])
    pair(2.89, y, r[3])

ax.text(0.35, 0.18, "行顺序 (b0h0, b0h1, b1h0, b1h1)；transpose_output 依赖这个顺序。",
        fontsize=10.8, ha="left", va="center", color="#333333")

# 分隔线
ax.plot([5.95, 5.95], [0.20, 9.02], color="#bbbbbb", linewidth=1.0)

# ---------------- 右：错误做法 ----------------
ax.text(6.25, 8.85, "错误：只 reshape，不 permute", fontsize=14.0,
        weight="bold", ha="left", va="center", color="#222222")
ax.text(6.25, 8.50, "输入 X = arange(16).reshape(2, 2, 4)",
        fontsize=11.8, ha="left", va="center")
ax.text(6.25, 8.00,
        "b0t0=[0,1,2,3]   b0t1=[4,5,6,7]\n"
        "b1t0=[8,9,10,11] b1t1=[12,13,14,15]",
        fontsize=10.8, ha="left", va="center", linespacing=1.55)
ax.text(6.25, 7.12, "直接从 (2,2,2,2) 并成 (4,2,2)：",
        fontsize=11.8, ha="left", va="center")
wrong = [
    ("行 0", "[[0, 1], [2, 3]]", "b0 t0 的两个头"),
    ("行 1", "[[4, 5], [6, 7]]", "b0 t1 的两个头"),
    ("行 2", "[[8, 9], [10, 11]]", "b1 t0 的两个头"),
    ("行 3", "[[12, 13], [14, 15]]", "b1 t1 的两个头"),
]
for k, (rname, content, note) in enumerate(wrong):
    y = 6.68 - k * 0.48
    ax.text(6.25, y, rname, fontsize=11.3, ha="left", va="center")
    ax.text(6.98, y, content, fontsize=10.8, ha="left", va="center",
            family="DejaVu Sans Mono")
    ax.text(9.72, y, note, fontsize=10.4, ha="left", va="center", color="#444444")

# 对照框
ax.add_patch(FancyBboxPatch((6.25, 3.40), 5.5, 1.28, boxstyle="round,pad=0.06",
                            facecolor="#fafafa", edgecolor="#666666", linewidth=1.1))
ax.text(6.42, 4.62, "第 0 行对照", fontsize=11.6, weight="bold", ha="left", va="center")
ax.text(6.42, 4.24, "正确：", fontsize=11.0, ha="left", va="center")
pair(7.20, 4.06, "[0, 1]", w=0.80)
pair(8.20, 4.06, "[4, 5]", w=0.80)
ax.text(9.28, 4.24, "同一头 h0 的 t0、t1", fontsize=10.5, ha="left", va="center", color="#333333")
ax.text(6.42, 3.76, "错误：", fontsize=11.0, ha="left", va="center")
pair(7.20, 3.58, "[0, 1]", w=0.80)
pair(8.20, 3.58, "[2, 3]", w=0.80)
ax.text(9.28, 3.76, "同一时刻 t0 的 h0、h1", fontsize=10.5, ha="left", va="center", color="#333333")

ax.text(6.25, 2.98,
        "permute 前 n 在 h 前面，一行装的是同一时刻的两个头（本图 n=h=2）；\n"
        "permute 后 h 在 n 前面，一行装的才是同一头的不同时刻。",
        fontsize=10.8, ha="left", va="top", linespacing=1.6, color="#333333")
ax.text(6.25, 2.03,
        "两种结果形状都是 (4,2,2)，都能进注意力；",
        fontsize=10.8, ha="left", va="center", color="#333333")
ax.text(6.25, 1.61,
        "只有逐头对数值或检查还原后是否等于 X，才会发现。",
        fontsize=10.8, ha="left", va="center", color="#333333")

fig.savefig("notes/figs/b24-transpose-qkv.png", bbox_inches="tight", facecolor="white")
print("saved notes/figs/b24-transpose-qkv.png")

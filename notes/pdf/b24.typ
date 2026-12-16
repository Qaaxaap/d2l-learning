// ---- 版面 ----
// 彩色只作辅助；黑白打印靠明度差、边框、标签与文字区分。
#set document(title: "B24 自注意力与 Transformer", author: "d2l 私教")
#set page(paper: "a4", margin: (left: 32mm, right: 32mm, top: 18mm, bottom: 20mm))
#set page(footer: context {
  set text(size: 8pt, fill: rgb("#555"))
  grid(columns: (1fr, auto),
    text[B24 · 自注意力与 Transformer],
    align(right, text[#counter(page).display("1")]),
  )
})
#set text(font: ("Noto Serif CJK SC",), lang: "zh", size: 10pt)
#set par(leading: 0.85em, justify: false, first-line-indent: 0em, spacing: 1.1em)

// 标题
#show heading.where(level: 1): it => block(sticky: true, above: 1.6em, below: 0.9em, width: 100%,
  [#it #v(2pt) #line(length: 100%, stroke: 1.2pt + rgb("#1F4E79"))])
#show heading.where(level: 2): it => block(sticky: true, above: 1.25em, below: 0.55em, it)
#show heading.where(level: 3): it => block(sticky: true, above: 0.9em, below: 0.35em, it)

// 行内代码与代码块
#show raw.where(block: false): it => box(
  fill: rgb("#F6F8FA"), inset: (x: 2.5pt, y: 0.5pt), radius: 1.5pt,
  text(font: ("DejaVu Sans Mono", "Noto Sans CJK SC"), size: 8.8pt, fill: rgb("#8B2252"), it.text),
)
#show raw.where(block: true): it => block(
  breakable: false, width: 100%, outset: (x: 18mm), fill: rgb("#F7F7F7"),
  stroke: (left: 2pt + rgb("#1F4E79")), inset: (x: 8pt, y: 6pt), radius: 0pt,
  text(font: ("DejaVu Sans Mono", "Noto Sans CJK SC"), size: 8.4pt, it),
)

// 表格：短表不跨页，行内不挤
#let tab(columns: auto, align: left + horizon, ..cells) = block(breakable: false, table(
  columns: columns,
  align: align,
  stroke: (x, y) => (top: 0.5pt + rgb("#777")),
  inset: (x: 5pt, y: 3.5pt),
  ..cells,
))
#show table: set text(size: 9pt)
#show table: set par(justify: false)

// 图：图与题注一起；图可超出正文宽
#let fig(path, cap) = figure(
  block(breakable: false, width: 100%, outset: (x: 18mm), image(path, width: 100%)),
  caption: cap,
  gap: 6pt,
)

// ---- 封面 ----
#page(footer: none)[
#align(center)[
  #v(36mm)
  #text(size: 11pt, fill: rgb("#777"))[动手学深度学习 · 第二版 10.5–10.7]
  #v(8mm)
  #text(size: 25pt, weight: "bold", fill: rgb("#16324F"))[自注意力与 Transformer]
  #v(7mm)
  #text(size: 12pt, fill: rgb("#555"))[多头注意力、位置编码与编码器－解码器]
  #v(7mm)
  #text(size: 10pt, fill: rgb("#666"))[对应教材第二版 10.5–10.7；第一版没有这一章。]
  #v(18mm)
  #block(width: 60%, stroke: (top: 0.8pt + rgb("#777")))
  #v(6mm)
  #text(size: 9.5pt, fill: rgb("#666"))[讲义与代码题 · B24]
]
#v(1fr)
#align(center, text(size: 8.5pt, fill: rgb("#777"))[
  2026-12 · 源文件 notes/pdf/b24.typ
])
]

#pagebreak()

// ---- 目录 ----
#heading(level: 1, outlined: false)[目录]
#show outline.entry: set text(size: 9pt)
#show outline.entry: it => if it.level == 1 {
  block(above: 0.95em, below: 0.42em, it)
} else {
  block(above: 0.36em, below: 0.36em, it)
}
#outline(title: none, depth: 2)

#pagebreak()

对应教材第二版 10.5–10.7；第一版没有这一章。

一句 “The animal didn't cross the street because it was too tired.” 里，it 指 animal；换成 “because it was too wide”，it 指 street。同一个 it 在这两句里指 animal 和 street；固定词向量会把两个 it 编成同一个向量，这两句就分不开。

把查询、键、值都取自同一个序列，每个位置既是查询，也提供键和值，就得到自注意力（self-attention）：每个位置的输出是所有位置值向量的加权和。这一章处理多头注意力（multihead attention）、位置编码（positional encoding）与 Transformer，以及它们的形状和掩码。

这一章的代码由你写：`transpose_qkv`、`transpose_output`、`MultiHeadAttention`、`PositionalEncoding`、`AddNorm`、`PositionWiseFFN`、`EncoderBlock`。教材在 10.5–10.7 给这些类和函数标了 `#@save`，在本课程里它们都要自己实现。

`F.scaled_dot_product_attention`（下文简称 SDPA）是课程补充的现成接口，可以直接调用；B23 里写过的 `DotProductAttention` 与 `masked_softmax` 在多头注意力里不再调用，注意力计算换成了 SDPA。

`DecoderBlock` 与完整的 `TransformerEncoder`、`TransformerDecoder` 只要读懂（9.3、9.5 节）；这一章不训练模型，只把前向的形状、掩码与数据流走通。

= 1 记号与尺寸

这一章用 $p$ 表示隐藏维，代码里是 `num_hiddens`；用 $h$ 表示头数，代码里是 `num_heads`。B23 的公式里 $h$ 表示隐藏维；本章 $h$ 表示头数，两处公式的字母含义不同。每个头的维数记作 $d_"head" = p/h$。

#tab(
  columns: (auto, 1fr, auto),
  align: (left, left, center),
  [符号], [含义], [一个取值],
  [$b$], [批量大小], [2],
  [$n_q$], [查询个数], [3],
  [$n_k$], [键的个数，也是值的个数], [5],
  [$p$], [隐藏维；每个位置的向量长度], [64],
  [$h$], [头数], [4],
  [$d_"head"$], [每个头的维数 $p\/h$], [16],
  [$d_"ff"$], [前馈网络的隐藏维], [256],
  [$q_"in", k_"in", v_"in"$], [投影前查询、键、值的特征维], [64],
)

`num_hiddens` 要能被 `num_heads` 整除，否则 $p\/h$ 不是整数，头没法平均切。$n_q$ 与 $n_k$ 可以不同：自注意力里查询和键来自同一个序列，两者都是 $n$；解码器的交叉注意力（cross-attention）里查询来自目标序列、键来自源序列，$n_q$ 与 $n_k$ 分别是两个长度。$q_"in"$、$k_"in"$、$v_"in"$ 也可以互不相同；三组投影把它们都映射到 $p$。

教材 `MultiHeadAttention` 的代码用 `self.W_q`、`self.W_k`、`self.W_v`、`self.W_o`；本课程题面按 PEP 8（Python 命名约定）统一用小写 `w_q`、`w_k`、`w_v`、`w_o`，断言按小写读。两者是同一组投影，照书读时不要抄成大写。位置编码和层规范化是两个例外：`PositionalEncoding` 的 buffer 固定叫 `P`，`AddNorm` 的层规范化固定叫 `ln`。

= 2 多头注意力

取一个查询 $bold(q)$、一组键 $bold(k)_i$ 与值 $bold(v)_i$。B23 的缩放点积注意力（scaled dot-product attention）直接用 $bold(q)$ 与 $bold(k)_i$ 的点积打分，再用得到的权重对各 $bold(v)_i$ 加权。

把查询、键、值先各乘一个线性投影 $W_q$、$W_k$、$W_v$，分数改由投影后的向量算，投影本身就能由数据学出来。

#block(breakable: false)[
== 2.1 一个头

设查询 $bold(q) in RR^(q_"in")$、键 $bold(k) in RR^(k_"in")$、值 $bold(v) in RR^(v_"in")$。第 $i$ 个头的三组投影是

$ W_i^((q)) in RR^(d_"head" times q_"in"), quad W_i^((k)) in RR^(d_"head" times k_"in"), quad W_i^((v)) in RR^(d_"head" times v_"in"). $
]

投影后的查询、键、值维数都是 $d_"head"$，于是缩放点积注意力的打分、softmax 与加权求和可以直接作用在它们上面。一个头输出

$ bold(h)_i = f(W_i^((q)) bold(q), W_i^((k)) bold(k), W_i^((v)) bold(v)) in RR^(d_"head"), $

其中 $f$ 是 B23 的缩放点积注意力。

== 2.2 多个头与输出投影

把 $h$ 个头的结果首尾相接，得到一个 $h d_"head" = p$ 维向量；再乘一个可学习的 $W_o in RR^(p times p)$，得到 $p$ 维输出：

$ W_o mat(delim: "[", bold(h)_1; dots.v; bold(h)_h) in RR^p. $

对一批查询，张量形式是：查询 $Q in RR^(n_q times q_"in")$、键 $K in RR^(n_k times k_"in")$、值 $V in RR^(n_k times v_"in")$；每个头各自做投影与注意力，输出 $h$ 个 $n_q times d_"head"$ 矩阵；沿最后一维拼成 $n_q times p$，再乘 $W_o$。这种设计叫多头注意力（multihead attention），其中的 $h$ 个注意力汇聚各叫一个头（head）。

不同的头使用不同的投影，可能让模型从不同的子空间表示（representation subspace）里看同一组查询、键和值，也可能让不同的头关注输入的不同部分。子空间不同并不保证每个头会学到某一种特定关系，实际分工取决于初始化、数据与训练。

头数为 1 时，$d_"head" = p$，退化成单头注意力；头数等于 $p$ 时，每个头只有 1 维，分数由一维点积给出。常见设置是 $p = 64$、$h = 4$ 或 $h = 8$。

== 2.3 参数量与每头维数

先看输入维都等于 $p$ 的情形。一个头的查询投影有 $d_"head" p = (p\/h)p$ 个权重，$h$ 个头合起来是 $h dot (p\/h)p = p^2$ 个；键投影、值投影各 $p^2$ 个。输出投影 $W_o$ 是 $p times p$，也是 $p^2$ 个。四部分加起来 $4p^2$。四个线性层默认都不带偏置；如果带偏置，每个线性层多 $p$ 个，四个共多 $4p$ 个。

取 $p = 64$、$h = 4$：$d_"head" = 16$，一个头的查询投影是 $16 times 64 = 1024$ 个权重，四个头合起来 $4 times 1024 = 4096 = 64^2$；四组投影与 $W_o$ 合计 $4 times 64^2 = 16384$ 个权重。

把 $h$ 改成 8，$d_"head" = 8$，一个头是 $8 times 64 = 512$ 个，八个头合起来仍是 $4096$ 个。参数总量没有变；头数改变的是同一组参数怎样切分、注意力算几次。$h = 1$ 时，$W_o$ 仍然存在，总共还是 $4p^2$。

如果 $q_"in", k_"in", v_"in"$ 不等于 $p$，总权重是

$ p dot q_"in" + p dot k_"in" + p dot v_"in" + p^2, $

再加偏置（若开启）$4p$。核对时用 `parameters()` 取出每个张量，再用 `numel()` 求元素个数，相加。

= 3 形状变换：拆头与合并

多头要并行算，常见的做法是把头并进批量维：一次矩阵乘处理 `batch*h` 组查询与键。这样注意力函数只需要接受三维的 `(batch*h, n, d_head)`，不必为每个头写 Python 循环。d2l 书上把这一步写成 `transpose_qkv` 和 `transpose_output` 两个函数；书名里的“转置”指把 head 维挪到 batch 旁，与矩阵转置无关。

== 3.1 三步变换

设输入 `X` 形状是 `(batch, n, p)`，头数 $h$，$d_"head" = p\/h$。`transpose_qkv` 依次做三件事：

+ `reshape` 成 `(batch, n, h, d_head)`，把最后一维拆成“头”和“头内维”两维。
+ `permute(0, 2, 1, 3)` 成 `(batch, h, n, d_head)`，把 head 维挪到 batch 维旁边、n 维前面。
+ `reshape` 成 `(batch * h, n, d_head)`，把 batch 与 head 并成一维。

`transpose_output` 是把这三步倒过来：从 `(batch * h, n, d_head)` 先 `reshape` 成 `(batch, h, n, d_head)`，再 `permute(0, 2, 1, 3)` 成 `(batch, n, h, d_head)`，最后 `reshape` 成 `(batch, n, p)`。

用 `batch=2`、`n=2`、`p=4`、`h=2`、$d_"head" = 2$ 的编号张量走一遍。令 `X = torch.arange(16).reshape(2, 2, 4)`：

```python
X[0,0] = [0,1,2,3]    X[0,1] = [4,5,6,7]
X[1,0] = [8,9,10,11]  X[1,1] = [12,13,14,15]
```

第一步，`reshape(2, 2, 2, 2)`，把每个位置的 4 个数分成两个头：

#tab(
  columns: (auto, auto, auto),
  align: (left, center, center),
  [`(batch, t)`], [头 0], [头 1],
  [`(0, 0)`], [`[0, 1]`], [`[2, 3]`],
  [`(0, 1)`], [`[4, 5]`], [`[6, 7]`],
  [`(1, 0)`], [`[8, 9]`], [`[10, 11]`],
  [`(1, 1)`], [`[12, 13]`], [`[14, 15]`],
)

第二步，`permute(0, 2, 1, 3)`，把行改成 `(batch, 头)`、列改成时间步：

#tab(
  columns: (auto, auto, auto),
  align: (left, center, center),
  [`(batch, 头)`], [$t = 0$], [$t = 1$],
  [`(0, 0)`], [`[0, 1]`], [`[4, 5]`],
  [`(0, 1)`], [`[2, 3]`], [`[6, 7]`],
  [`(1, 0)`], [`[8, 9]`], [`[12, 13]`],
  [`(1, 1)`], [`[10, 11]`], [`[14, 15]`],
)

第三步，并成 `(4, 2, 2)`，四行按 `(0,0)`、`(0,1)`、`(1,0)`、`(1,1)` 排列：

```python
行 0（b0 h0）: [[0,1], [4,5]]
行 1（b0 h1）: [[2,3], [6,7]]
行 2（b1 h0）: [[8,9], [12,13]]
行 3（b1 h1）: [[10,11], [14,15]]
```

这一排的行顺序是“先 batch 后 head”：第 `b*num_heads + i` 行是样本 `b` 的第 `i` 个头。后面的 `repeat_interleave` 和 `transpose_output` 都依赖这个顺序。

== 3.2 直接 reshape 的错位

如果省掉 `permute`，直接从第一步的 `(batch, n, h, d_head)` 并成 `(batch*h, n, d_head)`，形状同样是 `(4, 2, 2)`，四行却变成

```python
行 0: [[0,1], [2,3]]     # b0 t0 的头 0 和头 1
行 1: [[4,5], [6,7]]     # b0 t1 的头 0 和头 1
行 2: [[8,9], [10,11]]   # b1 t0 的头 0 和头 1
行 3: [[12,13], [14,15]] # b1 t1 的头 0 和头 1
```

直接 `reshape` 保留的是元素的行优先顺序：`(batch, n, h)` 里 n 维在 h 维前面。在 `n=h=2` 的例子里，一行是同一时间步的两个头；一般地，直接 `reshape` 后一行按行优先顺序连续取 n 个 `(时间步, 头)` 对，`n≠h` 时一行会混着不同时间步的头。

`permute` 之后 `(batch, h, n)` 里 n 维在最后，一行装的是同一个头在不同时间步上的向量。注意力会把每一行当成“一个头处理的一段序列”；同一行里混进不同时间步或不同的头，算出来的分数和加权和就对不上逐头的结果。

形状检查看不出来：两个结果都是 `(4, 2, 2)`，后面的注意力也能跑完。只有和逐头手算的结果对照，或者看 `transpose_output` 还原后与输入不等，才会发现。

`transpose_output` 侧的错误同理：它把第 0 维按 `num_heads` 分成 `(batch, h)`，所以输入的行顺序必须是“每个 batch 连续 `h` 行”。如果前面的行是按 `(h, batch)` 排的，还原后样本与头的对应关系会错位。

#fig("../figs/b24-transpose-qkv.png", [拆头三步与直接 `reshape` 的对照。左侧三步是 `reshape → permute → reshape` 的正确结果；右侧只做 `reshape`，每行混进了同一时刻的两个头（本图 n=h=2）。])

== 3.3 reshape、permute 与 transpose

三个函数常被混用，区别在它们改的是“元素顺序”还是“轴顺序”。

`reshape` 不改变元素的行优先顺序，只把同一串元素重新分组到新形状里；形状乘积必须等于元素总数，写 `-1` 的那一维由其余维自动算。`X.reshape(2, 2, 2, 2)` 是把 16 个元素分成 4 组、每组再分成 2 组，并没有移动轴。

`permute` 按给定的轴顺序重排所有轴，不复制数据，只改步长。`X.permute(0, 2, 1, 3)` 把原来的第 2 轴放到第 1 轴的位置，第 1 轴放到第 2 轴的位置；返回的是视图，修改视图会影响原张量。`X.permute(...)` 之后张量通常不连续，直接 `view` 会报 `RuntimeError: view size is not compatible with input tensor's size and stride`；`reshape` 会按需要复制一份，避免这个报错。

`transpose(dim0, dim1)` 只交换两个指定的轴，例如把 `(batch, n, d)` 的 `n` 与 `d` 交换写成 `X.transpose(1, 2)`。PyTorch 的 `Tensor.transpose` 只接受两个轴；MXNet 的 `transpose` 接受一串轴，所以书上 MXNet 代码里的 `X.transpose(0, 2, 1, 3)` 在 PyTorch 里要写成 `X.permute(0, 2, 1, 3)`。两者名字一样，接受的参数不同。

== 3.4 边界

`transpose_qkv` 要求 $p$ 能被 $h$ 整除；`p % num_heads != 0` 时直接抛 `ValueError`。`transpose_output` 要求第 0 维能被 `num_heads` 整除，否则 `batch` 不是整数，同样抛 `ValueError`。`num_heads` 要为正整数。`n` 可以是任意长度：放在 `n_q` 时是查询数，放在 `n_k` 时是键值对数，两个函数不关心它的含义。

`batch` 为 1 时行数就是 `num_heads`；`p = h` 时每个头 1 维，每行长度也是 1。这两种情况下函数仍然按同一套形状公式走。

= 4 缩放点积注意力的现成接口

B23 的 `DotProductAttention` 用 `torch.bmm`、`torch.softmax` 与 dropout 手写了缩放点积注意力。

PyTorch 2.0 起提供 `F.scaled_dot_product_attention`，把同样的计算封装成一次函数调用。用 `import torch.nn.functional as F` 导入后，调用 `F.scaled_dot_product_attention`；这一章的 `MultiHeadAttention` 用它计算每个头的注意力。

== 4.1 签名与形状

```python
F.scaled_dot_product_attention(
    query, key, value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    enable_gqa=False,
) -> torch.Tensor
```

前面的三个张量是查询、键、值。三维输入时：

#tab(
  columns: (auto, auto, 1fr),
  align: (left, left, left),
  [张量], [形状], [含义],
  [`query`], [`(batch, n_q, d_q)`], [每个样本 `n_q` 个查询，每个查询 `d_q` 维],
  [`key`], [`(batch, n_k, d_q)`], [每个样本 `n_k` 个键；最后一维必须与 `query` 相同],
  [`value`], [`(batch, n_k, d_v)`], [每个样本 `n_k` 个值；最后一维 `d_v` 可以与 `d_q` 不同],
  [输出], [`(batch, n_q, d_v)`], [每个查询对全部键加权后得到的一个 `d_v` 维向量],
)

它计算的是

$ op("softmax")((Q K^T) / sqrt(d_q)) V. $

`n_q` 与 `n_k` 可以不同；`d_v` 可以不同于 `d_q`。四维输入把每个张量写成 `(batch, heads, n, d)`，输出 `(batch, heads, n_q, d_v)`，在每个 `(batch, head)` 上独立算一遍注意力；SDPA 不关心前两维是什么含义，只把它们当作要并行的组。

一个调用就处理张量里的所有查询：`query` 形状 `(2, 3, 4)`、`key` 形状 `(2, 5, 4)`、`value` 形状 `(2, 5, 6)` 时，一次调用得到 `(2, 3, 6)`，内部算了两组 `3×5` 的分数矩阵。若只想算一个查询（解码一步），传 `n_q=1` 的 `query`；若要把整段 5 个查询一次算完，传 `n_q=5`。它不会按查询逐个循环。

```python
q = torch.randn(2, 3, 4)
k = torch.randn(2, 5, 4)
v = torch.randn(2, 5, 6)
out = F.scaled_dot_product_attention(q, k, v)
print(out.shape)   # torch.Size([2, 3, 6])
```

默认的缩放因子是 $1\/sqrt(d_q)$，其中 $d_q$ 是 `query` 的最后一维。多头注意力拆头之后，每个头的 $d_q = d_"head" = p\/h$，所以缩放用的是每头维数 $d_"head" = p\/h$，$p$ 不参与这里的缩放。`scale` 参数可以覆盖默认值；本章不传它。

== 4.2 掩码的约定与形状

`attn_mask` 决定哪些键可以被查询看到。布尔掩码的形状要能广播到 `(batch 或 batch*heads, n_q, n_k)`；`True` 表示这个位置允许参与，`False` 表示被挡住。被挡住的位置在 softmax 之后权重为 0。

B23 讲义里示范的写法把 `True` 当要盖掉的掩码（`masked_fill` 填 `-1e6`）；SDPA 的布尔掩码 `True` 是允许。若在 B23 里写成“允许”掩码（`<` 加 `~mask`），方向已经和 SDPA 一致，照搬时不要再取反。

把 B23 那套“下标大于等于有效长度”的掩码直接传给 SDPA，会把有效位置挡住、把填充（padding）位置留下，输出与预期相反。构造 SDPA 的布尔掩码时，让键下标小于有效长度的位置为 `True`，其余为 `False`。

`valid_lens` 是一维 `(batch,)` 时，每个样本的全部查询共用同一个长度；掩码可以写成 `(batch, 1, n_k)`，沿查询维广播。`valid_lens` 是二维 `(batch, n_q)` 时，每个查询各有长度，掩码形状是 `(batch, n_q, n_k)`。取 `n_k = 4`，两组小例子如下（`T` 表示 `True`，`F` 表示 `False`）：

#tab(
  columns: (44mm, 24mm, 1fr),
  align: (left, left, left),
  [`valid_lens`], [形状], [掩码行],
  [`[3, 2]`], [一维 `(2,)`], [样本 0：`[T,T,T,F]`；样本 1：`[T,T,F,F]`],
  [`[[1,3,4],[2,4,4]]`], [二维 `(2,3)`], [样本 0：`[T,F,F,F]`、`[T,T,T,F]`、`[T,T,T,T]`],
  [], [], [样本 1：`[T,T,F,F]`、`[T,T,T,T]`、`[T,T,T,T]`],
)

配多维头时，先把长度按头重复，掩码的第一维变成 `batch*heads`，形状分别是 `(batch*heads, 1, n_k)` 与 `(batch*heads, n_q, n_k)`。这部分在 5.2 节展开。

形状要匹配输入维数。三维 `q/k/v` 配三维掩码；如果把逐样本的掩码再插一维成 `(batch, 1, n_q, n_k)` 传给三维输入，SDPA 会在广播时报 `RuntimeError`（本机 torch 2.15 上的信息是 `output with shape [...] doesn't match the broadcast shape [...]`）。

所有样本共用同一张二维掩码时，三维输入也接受 `(n_q, n_k)`；但 `valid_lens` 逐样本不同，得到的掩码带样本维，是三维。四维输入 `(batch, heads, n_q, d)` 对应四维掩码 `(batch, 1 或 heads, n_q, n_k)`。

浮点掩码是加性的：`0.0` 表示允许，`-inf` 表示挡住；它会被加到注意力分数上。整数掩码不被接受，会报 dtype 错误。用布尔掩码能把“允许/禁止”写得更直接，本章用布尔掩码。

`is_causal=True` 会自动生成一张因果掩码，等价于禁止看未来的键。本章用显式的 `dec_valid_lens` 构造布尔掩码，因为同一个 `valid_lens` 机制还要处理 padding 和每个查询不同的长度；两种写法在只看因果时结果一致。

== 4.3 dropout 与返回值

`dropout_p` 是丢弃注意力权重的概率，默认 `0.0`。它作用在 softmax 之后的权重上，再乘 `value`；`dropout_p=1.0` 时权重全部被丢弃，输出为 0。

`dropout_p` 是函数参数，SDPA 不知道调用它的模块处于 `train()` 还是 `eval()`；只要传了 `0.5`，推理时也会随机丢弃。`MultiHeadAttention` 要自己判断 `self.training`：训练时把构造时存入的 dropout 概率传给 `dropout_p`，`eval()` 时传 `0.0`。

SDPA 只返回输出张量，不返回注意力权重。B23 的 `DotProductAttention` 把权重存进 `self.attention_weights`；用了 SDPA 以后就没有这个属性，想要权重得自己算 `QK^T / sqrt(d)` 再过 softmax。

`enable_gqa` 与分组查询注意力有关，本章不用，保持默认 `False`。`scale` 保持默认。`is_causal` 也保持默认 `False`，因果掩码由 6.3 节的显式掩码完成。

= 5 多头注意力的实现

`MultiHeadAttention` 继承 `nn.Module`，构造时接收 `key_size`、`query_size`、`value_size`、`num_hiddens`、`num_heads`、`dropout` 与 `bias`。四个线性层分别叫 `w_q`、`w_k`、`w_v`、`w_o`；前三个把三种输入映射到 $p$ 维，最后一个把拼接后的 $p$ 维混合成输出。

`w_q` 的权重形状是 `(num_hiddens, query_size)`，偏置形状是 `(num_hiddens,)`；`w_k`、`w_v` 同理；`w_o` 的权重是 `(num_hiddens, num_hiddens)`。`nn.Linear` 只作用在最后一维，所以输入 `(batch, n, q_in)` 可以直接过，不必先把 `n` 展平。

== 5.1 前向的六步

取 `batch=2`、`n_q=3`、`n_k=5`、`query_size=4`、`key_size=6`、`value_size=7`、`p=8`、`h=2`、$d_"head" = 4$。各步的形状是：

#tab(
  columns: (auto, 1.15fr, 1fr),
  align: (left, left, left),
  [步骤], [操作], [形状],
  [1], [`queries` 过 `w_q`], [`(2, 3, 4)` → `(2, 3, 8)`],
  [1], [`keys` 过 `w_k`], [`(2, 5, 6)` → `(2, 5, 8)`],
  [1], [`values` 过 `w_v`], [`(2, 5, 7)` → `(2, 5, 8)`],
  [2], [`transpose_qkv` 拆头], [`(2, 3, 8)` → `(4, 3, 4)`；`(2, 5, 8)` → `(4, 5, 4)`],
  [3], [长度按头重复并造掩码], [见 5.2 节；一维时 `(4, 1, 5)`，二维时 `(4, 3, 5)`],
  [4], [一次 SDPA], [查询 `(4, 3, 4)`、键值 `(4, 5, 4)` → `(4, 3, 4)`],
  [5], [`transpose_output` 合并], [`(4, 3, 4)` → `(2, 3, 8)`],
  [6], [`w_o` 混合各头], [`(2, 3, 8)` → `(2, 3, 8)`],
)

把上表写成顺序：

+ 三个投影把最后一维统一成 $p$。
+ `transpose_qkv` 把 `(batch, n, p)` 变成 `(batch*h, n, p/h)`，行顺序先 batch 后 head。
+ 若 `valid_lens` 不是 `None`，先按头重复，再与位置下标比较，得到布尔掩码；`True` 表示允许。
+ 一次 `F.scaled_dot_product_attention(q, k, v, attn_mask=..., dropout_p=...)`，其中 `dropout_p` 在训练模式取 `dropout`，在 `eval()` 模式取 `0.0`。
+ `transpose_output` 把 `(batch*h, n_q, p/h)` 合回 `(batch, n_q, p)`。
+ 过 `w_o`，返回 `(batch, n_q, p)`。

第 2 步和第 5 步依赖同一个行顺序；第 3 步把长度按头重复时也按这个顺序。三处只要有一处把顺序当成“先 head 后 batch”或“整块复制”，对应关系就会错位。

#fig("../figs/b24-mha-flow.png", [多头注意力的数据流。`queries`、`keys`、`values` 分别经过 `w_q`、`w_k`、`w_v` 与 `transpose_qkv`，`valid_lens` 经 `repeat_interleave` 后与键下标比较变成掩码，一次 SDPA 后经 `transpose_output` 与 `w_o` 得到 `(2,3,8)`。])

== 5.2 valid_lens 的展开与掩码

`valid_lens` 有三种取值：`None`、形状 `(batch,)`、形状 `(batch, n_q)`。一维时，同一个样本的所有查询共用该样本的一个长度；二维时，每个查询各自一个长度。长度表示“前多少个键有效”，位置下标从 0 开始；若长度为 $L$，下标 $0,dots,L-1$ 的键有效，$L$ 之后的键被挡住。本章的有效长度取 $1 <= L <= n_k$。

长度为 `(batch,)` 时，先按头重复。用 `repeat_interleave`：

```python
lens = torch.tensor([2, 3])
lens.repeat_interleave(2)          # tensor([2, 2, 3, 3])
lens.repeat(2)                     # tensor([2, 3, 2, 3])
```

二维时带 `dim=0`：`[[1, 2], [3, 4]]` 经 `repeat_interleave(2, dim=0)` 变成 `[[1,2],[1,2],[3,4],[3,4]]`，经 `repeat(2, 1)` 变成 `[[1,2],[3,4],[1,2],[3,4]]`。

`repeat` 把整块张量复制若干遍；`repeat_interleave` 把每个元素（二维时是每一行）连续重复若干遍。行顺序是 `(b0h0, b0h1, ..., b1h0, b1h1, ...)`，所以样本 0 的长度要在前 $h$ 行都出现一次，样本 1 的长度跟在后面；`repeat_interleave` 正好给出这个顺序。用 `repeat` 会让样本 0 的第二个头拿到样本 1 的长度，掩码张冠李戴。

展开之后，一维长度的形状是 `(batch*h,)`，二维长度的形状是 `(batch*h, n_q)`。按 4.2 的规则造掩码：一维长度得到 `(batch*h, 1, n_k)`，中间维是 1，SDPA 沿查询维广播；二维长度得到 `(batch*h, n_q, n_k)`，每个查询各一行。两者的第一维都是 `batch*h`，与拆头后的查询、键、值的第一维一致。`True` 是允许的位置，`False` 是被挡住的位置；SDPA 会在 softmax 之前把 `False` 位置的分数排除掉。

#pagebreak()

== 5.3 dropout、偏置与返回值

`F.scaled_dot_product_attention` 是函数，不会读取 `self.training`。`MultiHeadAttention` 在构造时把 dropout 概率存成浮点属性（例如 `self.dropout = dropout`），训练时把这个浮点数传给 `dropout_p`，`eval()` 时传 `0.0`；不要存 `nn.Dropout` 模块，`dropout_p` 只接受浮点数。

调用 `mha.eval()` 会把模块及其子模块的 `training` 置为 `False`，`mha.train()` 置为 `True`；`nn.Module` 自动维护这个布尔值。若漏掉 `self.training` 判断，`eval()` 下仍会随机丢注意力权重，同一输入的两次前向结果不同。若根本不传 `dropout_p`，训练时注意力不会丢权重，`dropout` 参数没有生效。

`dropout=1.0` 时 SDPA 的注意力权重全为 0；若 `bias=True`，输出等于 `w_o` 的偏置。`eval()` 下传 `0.0`，输出恢复正常。

四个线性层的 `bias` 默认 `False`。开启后每个线性层多 $p$ 个偏置，四个共多 $4p$ 个。`bias=False` 时 `w_q.bias`、`w_k.bias`、`w_v.bias`、`w_o.bias` 都是 `None`；这组属性可以用来核对默认值。

这个类只返回输出张量，不保存注意力权重。B23 的 `DotProductAttention` 有 `self.attention_weights`，SDPA 版本没有对应的属性；若要看某个头的权重，可以把 `w_q`、`w_k` 的输出按头拆开后自己算 `QK^T / sqrt(d_head)` 再 softmax。若要保存权重，就得在 SDPA 之外另算一份权重；本章的类不做这件事。

`queries`、`keys`、`values` 的批量维必须相同，`keys` 与 `values` 的 $n_k$ 必须相同；$n_q$ 可以与 $n_k$ 不同，三个输入特征维可以互不相同。`num_hiddens` 不能被 `num_heads` 整除时，构造阶段抛 `ValueError`。输出形状始终是 `(batch, n_q, num_hiddens)`。

= 6 自注意力

== 6.1 查询、键、值同源

给定 $n$ 个词元（token）的表示 $bold(x)_1, dots, bold(x)_n$，每个 $bold(x)_i in RR^p$。把查询、键、值都取成同一组 $bold(x)_i$，每个查询 $bold(x)_i$ 对所有键 $bold(x)_1, dots, bold(x)_n$ 打分，再对值 $bold(x)_1, dots, bold(x)_n$ 加权求和：

$ bold(y)_i = f(bold(x)_i, (bold(x)_1, bold(x)_1), dots, (bold(x)_n, bold(x)_n)) in RR^p. $

这就是自注意力（self-attention），也叫内部注意力（intra-attention）。查询、键、值来自同一个序列，所以输入和输出的长度相同；对整个批量，输入 `(batch, n, p)`，输出也是 `(batch, n, p)`。

用本章的 `MultiHeadAttention` 时，把 `X` 同时传给三个位置：`attention(X, X, X, valid_lens)`。在进注意力之前，`X` 分别经过 `w_q`、`w_k`、`w_v` 得到三组不同的投影；投影之后，每个头再各自做一遍“查询对键打分、对值加权”。每个头得到的权重矩阵是 $n times n$，整个多头有 $h$ 张这样的矩阵；拼接与 `w_o` 之后，输出回到 $p$ 维。

先不算投影，直接取 $Q = K = V = X$，看自注意力本身怎么算。$n = 3$、$d = 2$ 时，令

$ X = mat(delim: "[", 1, 0; 0, 1; 1, 1). $

每个位置是一个二维向量：第 1 个位置是 $[1,0]$，第 2 个是 $[0,1]$，第 3 个是 $[1,1]$。第 3 个向量正好是前两个之和。

== 6.2 一个 3×2 的手算

先算分数 $S = X X^T \/ sqrt(2)$。$X X^T$ 的第 $(i,j)$ 格是第 $i$ 个查询与第 $j$ 个键的点积：

$ X X^T = mat(delim: "[", 1, 0, 1; 0, 1, 1; 1, 1, 2), quad S = 1/sqrt(2) X X^T approx mat(delim: "[", 0.7071, 0.0000, 0.7071; 0.0000, 0.7071, 0.7071; 0.7071, 0.7071, 1.4142). $

例如第 3 行第 3 列是 $[1,1] dot [1,1] = 2$，除以 $1.4142$ 得 $1.4142$。

每一行沿键那一维过 softmax：

$ A = op("softmax")(S) approx mat(delim: "[", 0.4011, 0.1978, 0.4011; 0.1978, 0.4011, 0.4011; 0.2483, 0.2483, 0.5035). $

第 1 行的分数是 $[0.7071, 0, 0.7071]$，三个指数是 $[2.028, 1.000, 2.028]$，除以总和 $5.056$ 得 $[0.4011, 0.1978, 0.4011]$。第 2 行对称；第 3 行的分数是 $[0.7071, 0.7071, 1.4142]$，权重为 $[0.2483, 0.2483, 0.5035]$。每行加起来都是 1。用 `torch.softmax(S, dim=-1)` 算的就是这三行。

最后用权重对 $X$ 的三行加权求和，得到输出 $Y = A X$：

$ Y approx mat(delim: "[", 0.8022, 0.5989; 0.5989, 0.8022; 0.7517, 0.7517). $

第 1 行是 $0.4011[1,0] + 0.1978[0,1] + 0.4011[1,1] = [0.8022, 0.5989]$；第 2 行对称；第 3 行是 $0.2483[1,0] + 0.2483[0,1] + 0.5035[1,1] = [0.7517, 0.7517]$。每个输出都是三个输入向量的混合：第 1 个查询给自己和第 3 个位置各约 0.4 的权重，给第 2 个位置约 0.2；第 3 个查询给与自己相近的第 3 个位置 0.5035，给前两个位置各约 0.2483。输出仍是 $3 times 2$，长度和每个位置的维数都没有变。

这个例子没有投影，相当于 $Q = K = V = X$ 的单头自注意力。加上多头时，$X$ 先过 $W_q$、$W_k$、$W_v$，再按 5.1 节拆头、算注意力、合并；这里的加权求和与 3.1 节的拆头是同一套运算，只是多了 $h$ 组投影和 $W_o$。

== 6.3 因果掩码

解码器在训练时一次看到整段目标序列，但第 $t$ 个位置的预测只能依赖它之前的词元；如果查询 $t$ 能看到键 $t+1$ 及之后，模型会直接抄到答案。为了让每个位置只看到自己及之前的位置，解码器自注意力需要因果掩码（causal mask）；这种只依赖已生成前缀的性质叫自回归（auto-regressive）。

把每个查询的有效长度写成二维张量：查询下标 $t$ 只能看到键 $0,1,dots,t$，也就是有效长度为 $t+1$。训练时每个样本的这一行都相同：

```python
dec_valid_lens = torch.arange(1, n + 1, device=X.device).repeat(batch, 1)
```

形状是 `(batch, n_q)`，每一行是 `[1, 2, ..., n]`。例如 `batch=2`、`n=4` 时：

```python
[[1, 2, 3, 4],
 [1, 2, 3, 4]]
```

把它传给解码器块的自注意力（9.3 节的 `attention1`）：`attention1(X, X, X, dec_valid_lens)`。多头展开后长度形状是 `(batch*h, n_q)`，掩码形状是 `(batch*h, n_q, n_k)`。对查询 $t$，有效长度是 $t+1$；位置下标 $< t+1$ 的键为 `True`，其余为 `False`。第 0 行只能看键 0；第 1 行能看键 0、1；第 2 行能看键 0、1、2；第 3 行能看键 0 到 3。

#fig("../figs/b24-causal-mask.png", [4×4 因果掩码。行是查询 0..3，列是键 0..3；对角线及其左下为允许，右上为禁止；每行有效长度依次为 1、2、3、4。右侧给出 `dec_valid_lens` 的两行与一维写法的对照。])

用 `valid_lens` 接口做因果掩码时，长度要写成二维 `(batch, n_q)`，每行是 `[1, 2, ..., n]`。只写一维 `torch.arange(1, n + 1)` 时，一维 `valid_lens` 的含义是“每个样本一个长度”，并不表示“每个查询一个长度”。

若 `batch` 恰好等于 $n$，这个一维长度会被当成每个样本一个固定长度：样本 0 的所有查询看键 0，样本 1 的所有查询看键 0 到 1，……，样本 $n-1$ 的所有查询看全部键。样本 $n-1$ 的查询 0 也看到键 1 到 $n-1$，未来泄漏；前面的样本只能看固定短前缀。

若 `batch` 不等于 $n$，按头展开后长度张量的长度是 $n h$，与查询批大小 `batch*h` 对不上，SDPA 广播时报错。取 $n=4$、$h=2$、一维 `[1,2,3,4]`：`batch=2` 时长度展开成 8 行、查询只有 4 行；`batch=4` 时样本 3 的查询 0 看到键 0 到 3。

正确做法是先 `repeat(batch, 1)` 变成二维，再交给多头注意力。直接传 `attn_mask` 或用 `is_causal=True`，是 4.2 说的另两种写法。

编码器一侧的 padding 掩码是一维 `(batch,)`：每个样本的所有查询共用源序列的真实长度。解码器交叉注意力用的 `enc_valid_lens` 也是一维，按源序列长度挡住 padding 位置。解码器自注意力用二维因果长度；它不负责目标序列的 padding，目标 padding 由训练时的损失函数处理，见 6.4 节。

掩码的形状因此有两种：一维长度得到 `(batch*h, 1, n_k)` 的掩码，二维长度得到 `(batch*h, n_q, n_k)` 的掩码。

== 6.4 训练时的错位与掩码

按 B22 的约定，解码器输入与标签错开一位：输入是 `labels[:, :-1]`，标签是 `labels[:, 1:]`。若目标序列是 `[<bos>, 我, 爱, 学, 习, <eos>]`，则

#tab(
  columns: (auto, 1fr),
  align: (left, left),
  [], [内容],
  [目标序列 `labels`], [`<bos>` 我 爱 学 习 `<eos>`],
  [解码器输入 `labels[:, :-1]`], [`<bos>` 我 爱 学 习],
  [训练目标 `labels[:, 1:]`], [我 爱 学 习 `<eos>`],
)

位置 3 的输入是 `学`，目标标签是 `习`；位置 3 的查询只能看输入位置 0 到 3，也就是 `<bos>`、我、爱、学，看不到位置 4 的输入 `习`——位置 4 的输入正是位置 3 的目标。因果掩码把键 4 挡住，所以位置 3 在预测 `习` 时看不到它。位置 0 的输入是 `<bos>`，目标是 `我`，输入位置 1 是 `我`，同样被因果掩码挡住。整段目标一次送进解码器，每个位置都满足这个约束。

训练里还有两处长度：源序列的 padding 用一维 `valid_lens` 传给编码器自注意力，以及传给解码器交叉注意力的 `enc_valid_lens`；目标序列里的 padding 位置是否参与损失，由损失函数决定。d2l 的训练用带掩码的交叉熵，把目标 padding 位置的预测排除在损失之外。自己写训练循环时，要确认目标 padding 没有进入损失，否则模型会在 padding 上被要求预测一个特殊符号。

== 6.5 与 RNN、CNN 的比较

把长度为 $n$、每步 $d$ 维的序列映射到同样长度的序列，CNN、RNN 与自注意力都能做，代价不同。教材比三项：计算复杂度、顺序操作数、最大路径长度。顺序操作会妨碍并行；两个位置之间的路径越短，远距离依赖越容易学。

#tab(
  columns: (auto, auto, auto, auto),
  align: (left, center, center, center),
  [架构], [计算复杂度], [顺序操作], [最大路径长度],
  [CNN（核大小 $k$）], [$cal(O)(k n d^2)$], [$cal(O)(1)$], [$cal(O)(n\/k)$],
  [RNN], [$cal(O)(n d^2)$], [$cal(O)(n)$], [$cal(O)(n)$],
  [自注意力], [$cal(O)(n^2 d)$], [$cal(O)(1)$], [$cal(O)(1)$],
)

教材与 Transformer 论文的表把卷积层内部视为沿序列方向可并行，顺序操作记 $cal(O)(1)$。层与层之间仍要依次执行；覆盖 $n$ 个位置要叠 $cal(O)(n\/k)$ 层，按层数算的顺序步是 $cal(O)(n\/k)$，最大路径长度 $cal(O)(n\/k)$ 也按层数算。

表中的 $cal(O)(1)$ 与 $cal(O)(n\/k)$ 假设的层数口径不同：前者只按层内并行计，后者按叠层数计。一层核大小为 $k$ 的卷积把感受野的总宽度增加 $k-1$（两侧合计）。$k = 3$ 的两层卷积每层把宽度增加 2，第二层感受野宽度是 5，位置 1 与位置 5 距离 4，落在同一个感受野里。层数增加一层，感受野只线性增加，不会每层翻倍。

RNN 每读一步更新一次隐藏状态，序列有 $n$ 步就有 $n$ 次顺序计算；任意两个位置之间要沿时间步走，最大路径长度也是 $cal(O)(n)$。它的计算复杂度是 $cal(O)(n d^2)$，因为每步主要是一个 $d times d$ 矩阵乘一个 $d$ 维状态。

自注意力的分数矩阵是 $n times n$：$n times d$ 的查询乘 $d times n$ 的键是 $cal(O)(n^2 d)$，再乘 $n times d$ 的值也是 $cal(O)(n^2 d)$，合起来 $cal(O)(n^2 d)$。任意两个位置直接相连，路径长度为 1，也没有随 $n$ 增长的顺序操作；代价是 $n^2$ 的分数矩阵，序列很长时计算与显存开销大。CNN 与自注意力都能并行，自注意力的最大路径长度更短，但复杂度对 $n$ 是二次方。

自注意力还有一个与顺序有关的问题：它不区分词元的先后。把输入的两个位置对调，输出也只是对调，每个位置看到的加权和仍由内容决定；计算里没有表示先后位置的量。RNN 与 CNN 的结构里带着顺序，自注意力要靠额外加的位置编码来补。

= 7 位置编码

== 7.1 顺序信息的丢失

把输入序列的位置重排，自注意力的输出也随之重排；位置本身没有进入打分或加权。对“猫 追 老鼠”和“老鼠 追 猫”这两组词元，如果词元向量本身相同、只是顺序不同，自注意力看到的集合一样，每个词元的输出只跟着内容走。序列任务需要知道词元在句子里的位置，因此要在输入表示里加位置信息。

做法是给每个位置准备一个与词元向量同维的向量 $bold(p)_i$，把它加到第 $i$ 个词元的嵌入表示上：

$ bold(x)_i' = bold(x)_i + bold(p)_i. $

位置编码（positional encoding）可以直接固定，也可以学习。这一节用正弦与余弦函数直接算出的固定编码；它不占训练参数，任意位置都能按公式算出。位置编码矩阵 $P in RR^(n times d)$ 的第 $i$ 行、第 $2j$ 列与第 $2j+1$ 列是

$ p_(i,2j) = sin(i / 10000^((2j)\/d)), quad p_(i,2j+1) = cos(i / 10000^((2j)\/d)), $

其中 $j = 0, 1, dots, d\/2 - 1$。$d$ 取偶数；每一对列用同一个频率，偶数列放正弦，奇数列放余弦。代码里把 $d$ 记作 `num_hiddens`，把 $n$ 记作 `n`（或 `max_len`）。

== 7.2 d=4 时前三行

取 $d = 4$，$j$ 只有 0 与 1。$j = 0$ 时 $2j\/d = 0$，分母是 $10000^0 = 1$，频率是 1；$j = 1$ 时 $2j\/d = 2\/4 = 0.5$，分母是 $10000^(0.5) = 100$，频率是 $0.01$。对位置 $i$：

- 第 0、1 列：$sin(i)$、$cos(i)$；
- 第 2、3 列：$sin(0.01 i)$、$cos(0.01 i)$。

前三个位置算出来是：

#tab(
  columns: (auto, auto, auto, auto, auto),
  align: (center, center, center, center, center),
  [$i$], [第 0 列 $sin(i)$], [第 1 列 $cos(i)$], [第 2 列 $sin(0.01 i)$], [第 3 列 $cos(0.01 i)$],
  [0], [0.0000], [1.0000], [0.0000], [1.0000],
  [1], [0.8415], [0.5403], [0.0100], [0.99995],
  [2], [0.9093], [-0.4161], [0.0200], [0.99980],
)

位置 0 的行是 $[0,1,0,1]$；位置 1 的行是 $[0.8415,0.5403,0.0100,0.99995]$；位置 2 的行是 $[0.9093,-0.4161,0.0200,0.99980]$。第 0、1 列随位置变化快，第 2、3 列变化慢；沿列向后，频率依次降低。位置 0 与位置 2 的第 0、1 列差别明显，而第 2、3 列几乎相同；低维携带变化快的相对位置信息，高维携带变化慢的位置轮廓。

#fig("../figs/b24-positional.png", [位置编码的曲线与热图。左图是 $d=8$ 时选中的三对列（0/1、2/3、6/7）随位置的变化，低维振荡快、高维振荡慢；右图是 $d=16$、位置 0..31 的编码表热图，行是位置、列是维度。])

== 7.3 构造 P 与 buffer

频率分母的第 $j$ 列是 $10000^(2j\/d)$；$j=0,dots,d/2-1$ 对应下标 $0,2,dots,d-2$。`torch.arange` 默认是 int64；v2 显式写 `dtype=torch.float32`，让位置列和频率分母从一开始就是浮点，不依赖 `int / int` 的隐式提升。`torch.pow(10000.0, ...)` 按元素算幂，得到形状 `(d/2,)` 的分母；$d=4$ 时它是 $[1, 100]$。

位置列与分母分别取形状 `(max_len, 1)` 与 `(d/2,)`；位置列除以分母时广播成 `(max_len, d/2)`，第 $i$ 行第 $j$ 列是 $i \/ 10000^(2j\/d)$。

`P` 的形状是 `(1, max_len, d)`；`torch.zeros` 可用来建这个全零张量。`torch.sin` 与 `torch.cos` 逐元素作用；偶数列 `0::2` 放正弦，奇数列 `1::2` 放余弦。`0::2` 是“从 0 开始、步长 2”的切片，取第 0、2、4、… 列；`1::2` 取第 1、3、5、… 列。$d$ 为偶数时两半各 $d\/2$ 列，正好分别对应广播结果的 $d\/2$ 列；$d$ 为奇数时 `0::2` 比 `1::2` 多一列，赋值形状对不上，本章要求 $d$ 为偶数。

`P` 的最前面多一维 1，是为了让 $n$ 个位置与多个样本共用同一张表：$X$ 形状 `(batch, n, d)`，`P` 的前 $n$ 行形状 `(1, n, d)`，相加时沿批量维广播。位置编码与词元嵌入相加后，每个样本的第 $i$ 个位置加的是同一行 `P[0, i]`。

`P` 用 `register_buffer("P", P)` 存成 buffer；`nn.Parameter` 与普通的 `self.P = P` 都不符合这个要求。buffer 是模块里“要随模型一起保存和搬设备、但不参与训练”的张量：

- `P` 出现在 `state_dict()` 与 `named_buffers()`（返回 `(名字, 张量)` 对）里，保存再读回时能恢复；
- `P` 不出现在 `parameters()` 里，优化器不会更新它；
- `P.requires_grad` 是 `False`，不接收梯度；
- `model.to(device)` 会把 buffer 一起搬走，前向里不需要再写 `.to(X.device)`。

教材的代码写的是 `self.P = torch.zeros(...)`，是普通属性；它在 CPU 上能跑，但不进 `state_dict()`，`.to(device)` 也不会搬它，所以书上在前向里补了 `.to(X.device)`。普通属性与 buffer 都能让前向算对，差别在保存、搬设备和优化器。

`nn.Parameter(P)` 则把 `P` 变成可训练参数，优化器会改它，梯度、权重衰减都会作用到它，和“固定的正弦编码”是两回事。`named_buffers()` 与 `named_parameters()` 返回两组不同的名字；`P` 只出现在前一组的返回值里。

== 7.4 前向、dropout 与 max_len

位置编码的前向只做两件事：把 $X$ 与 `P` 的前 $n$ 行相加，再过 dropout。相加时 `P` 的前 $n$ 行形状 `(1, n, d)`，沿批量维广播到 `(batch, n, d)`；过 dropout 用 `self.dropout`。输入 $X$ 形状 `(batch, n, num_hiddens)`，要求 $n <= $ `max_len`。

`self.dropout = nn.Dropout(dropout)` 是一个模块，`train()` 时按概率丢弃并缩放保留项，`eval()` 时恒等。`dropout=1.0` 且 `train()` 时输出全 0；同一个 `dropout=1.0` 在 `eval()` 下输出仍是 $X$ 与 `P` 前 $n$ 行之和。既然 `P` 是 buffer，前向不需要把 `P` 搬到 `X` 的设备上；如果 `P` 是普通属性，前向里要么补 `.to(X.device)`，要么在 GPU 上遇到设备不一致。

$n >$ `max_len` 时，`P` 只有 `max_len` 行，取前 $n$ 行时仍是 `max_len` 行，与 $X$ 的 $n$ 行相加时形状不匹配，会报错（`RuntimeError`）。要用更长的序列，初始化时把 `max_len` 调大，或者按公式在需要时现算。位置编码的行是对齐位置 $i$ 的，第 $i$ 行只由 $i$ 决定，不依赖前面的行；所以按公式现算任意位置是可行的，限制来自预先存好的表，不是公式本身。

== 7.5 三角函数的两个性质

正弦与余弦的组合给出两种性质。任意位置可以直接算：$p_(i,2j)$ 与 $p_(i,2j+1)$ 的公式里只有 $i$ 与 $j$，不经过递推；给定任意 $i$，代进去就能得到这一行。RNN 的位置信息藏在按时间步传递的隐藏状态里，第 $i$ 步依赖第 $i-1$ 步；这里的编码不依赖前一个位置。

固定位移对应一个与位置无关的线性变换。令 $omega_j = 1 \/ 10000^((2j)\/d)$，把一对编码写成 $[sin(i omega_j), cos(i omega_j)]^T$。对固定的位移 $delta$：

$ mat(delim: "[", cos(delta omega_j), sin(delta omega_j); -sin(delta omega_j), cos(delta omega_j)) mat(delim: "[", sin(i omega_j); cos(i omega_j)) = mat(delim: "[", sin((i+delta) omega_j); cos((i+delta) omega_j)). $

左边乘以的 $2 times 2$ 矩阵只依赖 $delta$ 与 $omega_j$，不依赖 $i$。也就是说，把所有位置都平移 $delta$，每一对 $(2j, 2j+1)$ 列上的变化是同一个旋转；模型只要学到一个不随位置变化的线性变换，就能表示“向前/向后挪 $delta$ 个位置”。这给学习相对位置关系提供了途径。除此之外，频率沿列递减，低维的编码快速振荡、区分相邻位置，高维的编码缓慢变化、给出较粗的位置轮廓；这与二进制里低位翻转快、高位翻转慢的结构相似，但取值是连续的。

这些性质是固定正弦编码的一种解释，不意味着模型一定会学出某个特定的相对变换；它只是让相对位移在这个表示里有一个简单的线性形式。位置编码也可以换成可学习的表。

== 7.6 可学习的位置编码

把 `P` 换成 `nn.Parameter(torch.randn(1, max_len, num_hiddens))`，或者用 `nn.Embedding(max_len, num_hiddens)` 查表，位置编码就变成了参数。它进入 `parameters()`，优化器按数据更新每个位置的向量；保存时进 `state_dict()` 的参数部分。

可学习的表只覆盖训练过的位置，超过 `max_len` 没有对应的行；固定公式可以对更长位置按公式计算。两种做法都常见；本章的 `PositionalEncoding` 用固定的正弦编码与 buffer。

= 8 层规范化与残差相加

== 8.1 批量规范化与层规范化的维度

批量规范化（batch normalization, BN）在 B18 里用过：对一个小批量的样本，按特征维分别算均值与方差，再把每个特征标准化。层规范化（layer normalization, LN）的目标相同，统计量却在一个样本内部、按特征维算。以 $2 times 2$ 的输入为例：

```python
X = torch.tensor([[1.0, 2.0], [2.0, 3.0]])
nn.LayerNorm(2)(X)      # 每行各自标准化
nn.BatchNorm1d(2)(X)    # 训练模式下每列各自标准化
```

`nn.LayerNorm(2)` 对每一行的两个数算均值与方差。第 0 行 $[1,2]$ 的均值是 1.5、方差是 0.25，标准化后是 $[-1,1]$；第 1 行 $[2,3]$ 同样得到 $[-1,1]$。结果是

$ mat(delim: "[", -1, 1; -1, 1). $

`nn.BatchNorm1d(2)` 对每一列沿批量维算。第 0 列是 $[1,2]$，均值 1.5、方差 0.25；第 1 列是 $[2,3]$，同样；标准化后每一列都变成 $[-1,1]$，按行看是

$ mat(delim: "[", -1, -1; 1, 1). $

同样两个数，一个按行归一化、一个按列归一化。对图像这样的 4 维张量 `(batch, channel, height, width)`，BN 还会把空间维一起算进统计量；LN 只对每个样本中由 `normalized_shape` 指定的最后若干维归一化。

NLP 的输入是变长序列。同一个批量里的句子长度不同，短句要补 padding；BN 的统计量跨样本、跨位置算，会随这个批量的长度分布和 padding 位置变化。LN 对每个位置的特征向量单独归一化，不看同批的其它位置，也不看其它样本；同一个位置在不同批次、不同长度的句子里，归一化的方式一样。

BN 在训练时用批量统计量、推理时用滑动平均，LN 没有滑动平均、训练与推理的计算相同。教材说批量规范化在 NLP 里通常不如层规范化效果好，这是建立在变长序列与批量统计量之上的经验，不是绝对结论。

Transformer 里 $X$ 的形状是 `(batch, n, p)`，每个位置有一个 $p$ 维向量。`nn.LayerNorm(p)` 对最后一维做归一化，等价于对每个 `(batch, n)` 位置的向量独立算一遍；`normalized_shape` 也可以写成 `(p,)`。

教材 10.7 的形状测试里给 AddNorm 传过 `[100, 24]`，那是把 100 个位置与 24 维一起归一化；训练代码里传的是 `[32]`，只归一化每个位置的 32 维。本章按后一种：每个位置的特征向量各自归一化，`normalized_shape` 传 `num_hiddens` 或 `(num_hiddens,)`。`AddNorm` 本身把 `normalized_shape` 原样交给 `nn.LayerNorm`，所以传别的形状也能跑。

== 8.2 LayerNorm 的公式与手算

对一个位置的特征向量 $bold(x) in RR^p$，层规范化先算均值与方差：

$ mu = 1/p sum_(i=1)^p x_i, quad sigma^2 = 1/p sum_(i=1)^p (x_i - mu)^2, $

再标准化并按元素缩放、平移：

$ hat(x)_i = (x_i - mu) / sqrt(sigma^2 + epsilon), quad y_i = gamma_i hat(x)_i + beta_i. $

$gamma, beta in RR^p$ 是可学习参数，初始化 $gamma = bold(1)$、$beta = bold(0)$；$epsilon$ 是防止分母为 0 的小数，默认 $10^(-5)$。PyTorch 的层规范化用除以 $p$ 的方差（有偏方差），不减去 $1$。每个位置用自己的 $mu$、$sigma^2$；$gamma, beta$ 是整层共享的。

取 $bold(x) = [1,2,3,4]$，$gamma = 1$、$beta = 0$：

- 均值 $mu = (1+2+3+4)\/4 = 2.5$；
- 离均差是 $[-1.5,-0.5,0.5,1.5]$，平方和是 $2.25+0.25+0.25+2.25 = 5$，方差 $sigma^2 = 5\/4 = 1.25$；
- 分母 $sqrt(1.25 + 10^(-5)) approx 1.11804$；
- 结果约为 $[-1.3416,-0.4472,0.4472,1.3416]$。

加上 $gamma, beta$ 时，把结果逐项乘 $gamma_i$ 再加 $beta_i$。例如 $gamma = 2$、$beta = 1$ 时第一项变成 $2 times (-1.3416) + 1 = -1.6832$。

== 8.3 nn.LayerNorm

`nn.LayerNorm(normalized_shape)` 是 PyTorch 的层规范化模块。`normalized_shape` 可以是整数 $p$ 或元组 `(p,)`；它归一化输入的最后若干维，前面的维（批量维、位置维）保持独立。输入 `(batch, n, p)` 配 `nn.LayerNorm(p)`，输出同形状。

可学习参数是 `weight`（$gamma$）与 `bias`（$beta$），形状都是 `normalized_shape`。默认 `eps=1e-5`、`elementwise_affine=True`；`False` 时没有 `weight` 与 `bias`。它没有滑动平均，`train()` 与 `eval()` 下的前向相同；`state_dict()` 里是 `ln.weight` 与 `ln.bias` 两个键。

== 8.4 AddNorm 与 dropout 的位置

Transformer 的每个子层外面包一层“残差连接（residual connection）后再做层规范化”，书上叫 `AddNorm`：

$ op("AddNorm")(X, Y) = op("LayerNorm")(op("Dropout")(Y) + X). $

$X$ 是这一子层的输入，走残差支路直接进加法；$Y$ 是子层的输出，先过 dropout 再加到 $X$ 上；最后过 LayerNorm。`AddNorm` 的两个输入形状要相同，输出形状也相同。实现时 `dropout` 只作用在子层输出 $Y$ 上，残差 $X$ 不经过它：先对 $Y$ 过 dropout，再加 $X$，最后过 `ln`。训练时 dropout 按概率丢弃 $Y$ 的元素并缩放保留项，`eval()` 时 dropout 是恒等；LayerNorm 在两种模式下行为一致。

对比把 dropout 写到加法之后：对 $X+Y$ 过 dropout，再进 LayerNorm。这样残差 $X$ 与子层输出 $Y$ 一起被丢；训练时 `dropout=1` 会把两者都清零，输出变成 $op("LayerNorm")(0) = 0$，残差支路不保留任何东西。

按正确写法，训练时 `dropout=1` 只清掉 $Y$，输出是 $op("LayerNorm")(X)$；$X = [1,2,3,4]$ 时仍是 8.2 节的 $[-1.3416,-0.4472,0.4472,1.3416]$。`eval()` 下两种写法都等于 $op("LayerNorm")(X+Y)$，所以这个差别只在训练模式、尤其 `dropout` 较大时显现；取 `dropout=1` 能把差别放大成确定的结果。

#fig("../figs/b24-addnorm.png", [`AddNorm` 的数据流。$X$ 走残差支路直接进入加法，$Y$ 先经过 Dropout 再加到 $X$ 上，最后过 LayerNorm；下方并列显示 dropout 误放在 $X+Y$ 上时，训练且 dropout=1 会把 $X$ 一起清零。])

编码器块有两个 `AddNorm`，分别包住自注意力与前馈网络（FFN）；解码器块有三个，分别包住掩蔽自注意力、交叉注意力与 FFN。LayerNorm 放在残差相加之后，这种排布常叫 post-LN；有些实现把它放在子层之前（pre-LN）。本章与 d2l 的代码一致，用 post-LN：先相加，再 LayerNorm。

= 9 Transformer

== 9.1 整体结构

Transformer 是编码器－解码器结构，里面没有卷积层，也没有循环层；编码器与解码器各由若干个相同的块叠成。源序列的词元索引先变成嵌入向量，乘 $sqrt(p)$ 后加上位置编码，送进编码器；编码器输出每个源位置的 $p$ 维向量。目标序列做同样的嵌入与位置编码，送进解码器；解码器输出每个目标位置的 $p$ 维向量，最后过一个 `nn.Linear(p, vocab_size)` 得到每个位置上各词的分数（logits）。

编码器与解码器的特征维都取 $p$。交叉注意力里编码器输出的最后一维是 $p$，键与值投影到 $p$；残差相加要求子层输出与输入同维；LayerNorm 的 `normalized_shape` 也取 $p$。三处都要求同一个 $p$，否则形状对不上。

嵌入层用 B22 的 `nn.Embedding(vocab_size, p)`，把整数索引 `(batch, n)` 变成 `(batch, n, p)`；乘 $sqrt(p)$ 是因为位置编码的取值在 $[-1,1]$ 之间，缩放后嵌入与位置编码的量级相当。位置编码的输出仍是 `(batch, n, p)`。

#tab(
  columns: (auto, auto),
  align: (left, left),
  [阶段], [形状],
  [源词元索引], [`(batch, n_src)`],
  [源嵌入 + 位置编码], [`(batch, n_src, p)`],
  [编码器输出 `enc_outputs`], [`(batch, n_src, p)`],
  [目标词元输入 `labels[:, :-1]`], [`(batch, n_tgt)`],
  [目标嵌入 + 位置编码], [`(batch, n_tgt, p)`],
  [解码器输出], [`(batch, n_tgt, p)`],
  [线性层输出的 logits], [`(batch, n_tgt, vocab_size)`],
)

#fig("../figs/b24-transformer.png", [Transformer 结构。左侧源序列经嵌入与位置编码进入编码器块，块内是多头自注意力、AddNorm、基于位置的前馈网络、AddNorm，输出 `enc_outputs`；右侧目标输入 `labels[:, :-1]` 经嵌入与位置编码进入解码器块，块内依次是掩蔽自注意力、AddNorm（输出 $Y$）、交叉注意力（查询为 $Y$，键值来自 `enc_outputs`）、AddNorm、前馈网络、AddNorm，最后经线性层得到 logits。])

训练循环、BLEU 评估与优化器设置不展开；这里把编码器块、解码器块与位置编码拼起来，走通每层的输入输出形状、掩码与查询来源。

== 9.2 编码器块与基于位置的前馈网络

编码器块接收 `X` 形状 `(batch, n_src, p)` 与 `valid_lens`。块里有两个子层：

+ 多头自注意力：查询、键、值都取 `X`，`valid_lens` 挡住源序列的 padding；输出 `(batch, n_src, p)`。
+ 基于位置的前馈网络：对每个位置分别做一个两层 MLP（多层感知机），输出 `(batch, n_src, p)`。

每个子层外面包一次 `AddNorm`：先算自注意力，过 `addnorm1` 得到 $Y$；再算前馈网络，过 `addnorm2`。写成公式：

$ Y = op("AddNorm")(X, op("MultiHeadAttention")(X, X, X, "valid_lens")), $
$ Z = op("AddNorm")(Y, op("PositionWiseFFN")(Y)). $

实现时，`EncoderBlock` 的四个子模块属性名是 `attention`、`addnorm1`、`ffn`、`addnorm2`。本课程的 `EncoderBlock` 是简化签名：`key_size`、`query_size`、`value_size`、`ffn_num_input` 都取 `num_hiddens`，`norm_shape` 取 `num_hiddens`，`use_bias` 改成 `bias`。输出 $Z$ 与输入 $X$ 同形状 `(batch, n_src, p)`；把 $N$ 个块依次接起来，前一个块的输出直接作为后一个块的输入。

#block(breakable: false)[
基于位置的前馈网络（positionwise feed-forward network）对序列里的每个位置用同一个两层 MLP：

$ op("PositionWiseFFN")(bold(x)) = W_2 op("ReLU")(W_1 bold(x) + bold(b)_1) + bold(b)_2. $
]

实现时用三个属性：`dense1` 是 `nn.Linear(ffn_num_input, ffn_num_hiddens)`，`relu` 是 `nn.ReLU()`，`dense2` 是 `nn.Linear(ffn_num_hiddens, ffn_num_outputs)`。输入 `(batch, n, p)` 先过 `dense1` 变成 `(batch, n, d_ff)`，逐元素 ReLU 后形状不变，再过 `dense2` 回到 `(batch, n, p)`；`nn.Linear` 作用在最后一维，所以不需要把 $n$ 展平。

$op("ReLU")(z) = max(0, z)$ 逐元素作用，没有可训练参数；`nn.ReLU()` 只是把这个函数包成模块。“基于位置”指的是同一个 MLP 用在所有位置，位置之间不交换信息：同一个向量放在第 0 个位置或第 3 个位置，输出相同；不同样本的同一位置也各自计算、互不混合。

取 $p = 8$、`ffn_num_hiddens=16`、输入 `(2, 5, 8)`：`dense1` 后是 `(2, 5, 16)`，ReLU 后仍 `(2, 5, 16)`，`dense2` 后回到 `(2, 5, 8)`。

两层 `nn.Linear` 默认 `bias=True`，与多头注意力的四个线性层默认 `bias=False` 不同；`PositionWiseFFN` 的参数是 $p d_"ff" + d_"ff" + d_"ff" p + p = 2p d_"ff" + d_"ff" + p$。

$d_"ff"$ 常取 $4p$；d2l 的翻译小实验里 $p = 32$，取 `ffn_num_hiddens=64`（$2p$），说明它没有硬性规定。$p = 32$、$d_"ff" = 64$ 时，FFN 有 $2 times 32 times 64 + 64 + 32 = 4192$ 个参数；四个投影共 $4p^2 = 4096$ 个，FFN 比它们多 96 个。

== 9.3 解码器块与交叉注意力

解码器块比编码器块多一个子层，共三个：掩蔽多头自注意力（masked multi-head self-attention）、编码器－解码器注意力（encoder-decoder attention，也叫交叉注意力）、基于位置的前馈网络。每个子层各带一次 `AddNorm`。块接收 `X` 形状 `(batch, n_tgt, p)`、编码器输出 `enc_outputs` 形状 `(batch, n_src, p)`、`enc_valid_lens` 形状 `(batch,)`。前两个子层是：

```python
X2 = self.attention1(X, X, X, dec_valid_lens)
Y = self.addnorm1(X, X2)
Y2 = self.attention2(Y, enc_outputs, enc_outputs, enc_valid_lens)
Z = self.addnorm2(Y, Y2)
```

最后再过前馈网络：

```python
return self.addnorm3(Z, self.ffn(Z)), state
```

写成公式：

$ Y = op("AddNorm")(X, op("MultiHeadAttention")(X, X, X, "dec_valid_lens")), $
$ Z = op("AddNorm")(Y, op("MultiHeadAttention")(Y, "enc_outputs", "enc_outputs", "enc_valid_lens")), $
$ O = op("AddNorm")(Z, op("PositionWiseFFN")(Z)). $

交叉注意力的查询是 $Y$，键与值是 `enc_outputs`。因此交叉注意力的查询数 $n_q = n_"tgt"$，键值数 $n_k = n_"src"$；两个长度可以不同，多头注意力本来就允许 $n_q != n_k$。交叉注意力的分数形状是 `(batch*h, n_tgt, n_src)`，输出形状是 `(batch*h, n_tgt, p/h)`，合并后回到 `(batch, n_tgt, p)`。

`enc_valid_lens` 是一维的 `(batch,)`，挡住源序列的 padding；每个目标位置的查询都只能看前 `enc_valid_lens[i]` 个源位置。解码器自注意力的 `dec_valid_lens` 是二维的 `(batch, n_tgt)`，每一行 `[1, 2, ..., n_tgt]`，由 6.3 节构造；它挡住目标序列中当前查询之后的键。

教材正文说“在编码器－解码器注意力中，查询来自前一个解码器层的输出，而键和值来自整个编码器的输出”。教材那句说的是进块时的 $X$；代码里交叉注意力查询是 $Y$。第一层解码器时，$X$ 是目标嵌入加位置编码；之后每一层的 $X$ 是上一层解码器块的输出。

进入本块后，$X$ 先经过掩蔽自注意力与 `addnorm1`，得到更新后的 $Y$；交叉注意力用 $Y$ 作查询。若把 $X$ 当查询，交叉注意力就没有利用本块掩蔽自注意力的结果，等于丢掉了当前已生成前缀带来的更新；查询位置的表示还停在进块之前。

`DecoderBlock` 还有一个 `state` 参数，用于生成时的逐步解码。d2l 的 `DecoderBlock` 在每个块里维护一份 `key_values`：训练时整段目标一次输入，`state[2][i]` 是 `None`，`key_values = X`；生成时一次只输入当前词，`key_values` 是此前各步缓存与当前 `X` 的拼接，查询仍是当前这一个位置。

训练时 `dec_valid_lens` 用二维因果长度；生成时查询只有一个位置，看的是已生成的全部前缀，不需要因果掩码，`dec_valid_lens` 传 `None`。这一章的代码题不写生成循环；d2l 的 `DecoderBlock` 里这条分支用于逐步解码。

解码器的输出经过 `nn.Linear(p, vocab_size)` 得到 logits，形状 `(batch, n_tgt, vocab_size)`；再与 `labels[:, 1:]` 算损失。`labels[:, :-1]` 是解码器输入、`labels[:, 1:]` 是训练目标，错位与因果掩码的配合在 6.4 节已经走过。目标序列里的 padding 位置是否计入损失，取决于损失函数；d2l 的带掩码交叉熵会忽略它们。

== 9.4 训练与生成时的掩码

#block(breakable: false)[
把训练路径上的三处掩码放在一起看：

#tab(
  columns: (27mm, 29mm, 58mm, 32mm),
  align: (left, left, left, left),
  [位置], [掩码来源], [掩码形状], [挡住什么],
  [编码器自注意力], [源序列 `valid_lens`], [一维 `(batch,)` → `(batch*h, 1, n_src)`], [源序列的 padding],
  [解码器自注意力], [因果长度 `dec_valid_lens`], [二维 `(batch, n_tgt)` → `(batch*h, n_tgt, n_tgt)`], [当前目标位置之后的键（未来词元）],
  [交叉注意力], [`enc_valid_lens`], [一维 `(batch,)` → `(batch*h, 1, n_src)`], [源序列的 padding],
)
]

解码器自注意力的掩码只处理因果，不处理目标 padding；目标 padding 在损失里被忽略。训练时，解码器输入与目标错一位：位置 $t$ 的输入是 `labels[:, t]`，目标是 `labels[:, t+1]`；因果掩码让位置 $t$ 的查询只能看到输入位置 $0$ 到 $t$，看不到输入位置 $t+1$（也就是自己的目标）及更后的位置。

生成时，解码器一次只输入一个目标词，查询只有一个位置；它能看到的是此前已经生成的词元与当前输入。此时 `dec_valid_lens` 不需要因果掩码，传 `None`；`enc_valid_lens` 仍然用来挡住源 padding。训练路径与生成路径的差别在于查询个数与是否缓存前缀，掩码的语义相同：查询只能看到它应该看到的位置。

== 9.5 编码器与解码器的包装

`TransformerEncoder` 把 9.2 节的编码器块叠成完整编码器：`nn.Embedding(vocab_size, p)` 把源词元的整数索引 `(batch, n_src)` 变成 `(batch, n_src, p)`，乘 `sqrt(p)` 后加上 `PositionalEncoding` 的输出，再叠 N 个 `EncoderBlock`（`num_layers` 个）。

`forward(X, valid_lens, *args)` 接收源词元索引与 `valid_lens`，把嵌入、缩放、位置编码之后的张量依次送过每个块，返回 `enc_outputs`，形状 `(batch, n_src, p)`。`valid_lens` 是源序列的一维长度，挡住 padding 位置。d2l 的编码器把每块的注意力权重存进 `attention_weights`，是一个每块一份的列表；它不影响输出。

`TransformerDecoder` 的嵌入与堆叠方式相同：`nn.Embedding(vocab_size, p)` 把目标词元索引 `(batch, n_tgt)` 变成 `(batch, n_tgt, p)`，乘 `sqrt(p)` 加位置编码，再叠 N 个 `DecoderBlock`；输出层属性是 `dense`，即 `nn.Linear(p, vocab_size)`。

它比编码器多出 `state`。`init_state(enc_outputs, enc_valid_lens, *args)` 返回三样东西：编码输出、编码有效长度，以及一个长度等于层数的 `None` 列表；最后一个列表给每个解码器块留一个 `key_values` 缓存槽。`forward(X, state)` 接收状态列表。

第 $i$ 个块在构造时存下自己的下标 $i$，前向里通过 `state[2][i]` 读写这个槽。训练时槽里是 `None`，块把当前整段目标输入当作 `key_values`；生成时块把槽里此前各步的 `key_values` 与当前一个词拼起来，再写回槽里，这就是逐步解码的缓存。

最后的 `dense` 把块的输出 `(batch, n_tgt, p)` 变成 `(batch, n_tgt, vocab_size)` 的 logits，解码器返回 `(logits, state)`。

d2l 的解码器用 `_attention_weights`（2×层数）存每个块的两个注意力权重，通过 `@property attention_weights` 读取。`enc_outputs` 与 `enc_valid_lens` 随 `state` 进入每个 `DecoderBlock`，供交叉注意力使用；`dec_valid_lens` 由块在训练时自己构造，不由包装类传入。

`TransformerEncoder` 与 `TransformerDecoder` 的层数、头数、$p$、$d_"ff"$、dropout 都是构造时传入的超参数。编码器有 `use_bias`（本课程 `EncoderBlock` 里叫 `bias`）；解码器没有这个参数，解码器注意力用默认 `bias=False`。包装类只负责嵌入、缩放、位置编码、按顺序调用块、收集输出与缓存。

训练循环拿到 `(logits, state)` 后，用 `logits` 与 `labels[:, 1:]` 算损失；生成时从 `init_state` 得到初始状态，每个时间步把 `state` 传回前向。这一章不写这条训练与生成循环；d2l 的 `TransformerEncoder` 与 `TransformerDecoder` 对应 9.2/9.3 的块、上面的 `state` 与 `dense`，训练循环另外实现。

#block(breakable: false)[
== 9.6 形状小结

把各层放回同一个批量里，形状可以连成一张表：

#show table: set text(size: 8.2pt)
#table(
  columns: (auto, auto),
  align: (left, left),
  stroke: (x, y) => (top: 0.5pt + rgb("#777")),
  inset: (x: 5pt, y: 1.2pt),
  [张量], [形状],
  [源索引], [`(batch, n_src)`],
  [源嵌入], [`(batch, n_src, p)`],
  [源嵌入 + 位置编码], [`(batch, n_src, p)`],
  [编码器输出], [`(batch, n_src, p)`],
  [目标输入 `labels[:, :-1]`], [`(batch, n_tgt)`],
  [目标嵌入 + 位置编码], [`(batch, n_tgt, p)`],
  [解码器第一子层输出 `Y`], [`(batch, n_tgt, p)`],
  [交叉注意力分数], [`(batch*h, n_tgt, n_src)`],
  [交叉注意力输出 `Y2`], [`(batch, n_tgt, p)`],
  [解码器块输出], [`(batch, n_tgt, p)`],
  [logits], [`(batch, n_tgt, vocab_size)`],
)
]

从源索引到 logits，编码器输出在交叉注意力里被当作键和值，目标表示则在每个解码器块里被更新；编码器与解码器各叠若干块，形状始终不变。

= 10 命令速查

#table(
  columns: (68mm, 1fr, 18mm),
  align: (left, left, center),
  stroke: (x, y) => (top: 0.5pt + rgb("#777")),
  inset: (x: 5pt, y: 3.5pt),
  table.header([接口或属性], [作用], [节]),
  [`Tensor.reshape`], [按元素顺序重新分组；`-1` 自动算一维], [3.1],
  [`Tensor.permute`], [重排所有轴；把 head 挪到 batch 旁], [3.1],
  [`Tensor.transpose`], [交换两个轴], [3.3],
  [`Tensor.view`], [只在连续内存时可用；`permute` 后通常报错], [3.3],
  [`torch.arange`], [造位置下标或键下标；默认 int64，浮点写 `dtype`], [3.1、6.3、7.3],
  [`torch.pow`], [算频率分母 $10000^(2j\/d)$], [7.3],
  [`torch.sin` / `torch.cos`], [逐元素算正弦、余弦], [7.3],
  [切片 `0::2` / `1::2`], [取偶数列、奇数列], [7.3],
  [`torch.zeros`], [建位置编码表], [7.3],
  [`torch.repeat_interleave`], [每个样本的长度按头连续重复], [5.2],
  [`Tensor.repeat`], [整块复制；也用于造二维 `dec_valid_lens`], [5.2、6.3],
  [`register_buffer`], [把 `P` 注册成 buffer], [7.3],
  [`state_dict` / `parameters` / `named_buffers` / `named_parameters`], [查保存、参数与 buffer；`named_buffers()` 返回 `(名字, 张量)` 对], [7.3],
  [`Module.to`], [把参数与 buffer 一起搬到设备], [7.3],
  [`F.scaled_dot_product_attention`], [一次算完所有查询与键的注意力], [4.1],
  [`nn.Linear`], [对最后一维做线性变换；多头默认无偏置], [2.3],
  [`nn.Dropout`], [训练时丢弃，eval 恒等], [7.4、8.4],
  [`nn.LayerNorm`], [对最后若干维做层规范化], [8.1、8.3、8.4],
  [`nn.BatchNorm1d`], [按批量维做规范化，用于 8.1 的对照], [8.1],
  [`nn.ReLU`], [逐元素 ReLU], [9.2],
  [`nn.Embedding`], [词索引查表成 $p$ 维向量], [9.1],
  [`nn.Parameter`], [把位置编码或别的张量变成可训练参数], [7.6],
  [`Module.train` / `Module.eval` 与 `self.training`], [切换并判断训练/推理模式], [5.3],
  [`torch.softmax`], [手算自注意力权重时沿最后一维归一化], [6.2],
  [`Tensor.numel` / `Module.parameters`], [数模型参数量], [2.3],
  [`torch.tensor`], [造手算、长度重复与 LayerNorm 示例的小张量], [5.2、8.1],
  [`w_q`、`w_k`、`w_v`、`w_o`、`num_heads`], [多头注意力的四个投影与头数], [5.1],
  [`P`], [位置编码 buffer，形状 `(1, max_len, d)`], [7.3],
  [`dropout`、`ln`], [各模块的 Dropout 与 AddNorm 的 LayerNorm], [7.4、8.4],
  [`dense1`、`relu`、`dense2`], [前馈网络的两个线性层与 ReLU], [9.2],
  [`attention`、`addnorm1`、`ffn`、`addnorm2`], [编码器块的四个子模块], [9.2],
  [`TransformerEncoder` / `TransformerDecoder`], [嵌入、缩放、位置编码、叠 N 块；返回编码输出或 `(logits, state)`], [9.5],
  [`init_state`], [造解码器初始状态：编码输出、编码有效长度、按层初始化的缓存列表], [9.5],
  [`state`], [解码器缓存列表；第三个元素按层存 `key_values`], [9.5],
)

= 11 自测题

+ 取 $X = mat(delim: "[", 1, 0; 1, 1; 0, 1)$，$Q = K = V = X$，$d = 2$。算第 1 个查询的分数、softmax 权重与输出。
+ 一个 `MultiHeadAttention` 取 `p=12`、`h=3`、`batch=2`、`n_q=5`、`n_k=7`，三个输入的特征维都是 12，`valid_lens` 是一维 `[4, 7]`。写出投影并拆头后 `q`、`k`、`v` 的形状，掩码的形状，SDPA 输出与最终输出形状；`bias=False` 时参数量是多少；`d_head` 是多少。
+ 取 `batch=2`、`h=2`、`n_k=5`，`valid_lens` 是一维 `[2, 5]`。写出 `repeat_interleave(2, dim=0)` 后的四行；如果误写成 `repeat(2)`，四行变成什么？哪些头拿到了错的长度？
+ 设 `batch=2`、`n=5`。写出训练用的 `dec_valid_lens`，并写出查询下标 3 的掩码行。若只写 `torch.arange(1, 6)` 一维，`batch=2` 时会怎样？若 `batch=5` 呢，哪些查询会看到未来？
+ 位置编码取 $d = 6$。写出位置 0 与位置 1 的六个编码值；说明为什么用正弦/余弦，以及 `P` 用 buffer 与用普通属性或 `nn.Parameter` 的差别；若输入长度超过 `max_len` 会怎样？
+ 取 $X = [1, 2, 3, 10]$，算 `LayerNorm(X)`（$gamma = 1$、$beta = 0$、$epsilon = 10^(-5)$）。`AddNorm(X, Y)` 在 `train()` 且 `dropout=1` 时等于什么？若误写成 `LayerNorm(Dropout(X + Y))` 呢？`eval()` 时正确写法又等于什么？
+ 取 `batch=2`，编码器输入 `n_src=6`、解码器目标 `n_tgt=4`、`p=16`、`h=4`、`ffn_num_hiddens=64`。写出编码器前馈网络的三步形状；解码器交叉注意力的查询、键、值分别来自哪里，形状各是什么；交叉注意力的分数与输出形状；`enc_valid_lens` 的形状与作用。若把块输入 `X` 当作交叉注意力的查询，会有什么问题？
+ 取 `q` 形状 `(2, 3, 4)`、`k` 与 `v` 形状 `(2, 5, 4)`、`valid_lens=[3, 2]`。写出等价的布尔掩码与形状；若把比较方向写成 `>=` 会怎样；若传入 `(2, 1, 3, 5)` 的掩码会怎样；SDPA 返回什么；`eval()` 时 `dropout_p` 应传多少？
+ 比较 CNN（核大小 $k$）、RNN 与自注意力的计算复杂度、顺序操作数与最大路径长度。为什么 CNN 的最大路径长度是 $cal(O)(n\/k)$？取 $k = 3$、两层卷积，指出 $x_1$ 与 $x_5$ 为什么在同一感受野里。自注意力的 $cal(O)(n^2 d)$ 代价在长序列上意味着什么？

= 12 答案

#set text(size: 9.2pt)
#set par(leading: 0.82em, spacing: 0.95em)

#par(hanging-indent: 1.5em)[#text(weight: "bold")[1.] 第 1 个查询是 $[1,0]$，三个键是 $[1,0]$、$[1,1]$、$[0,1]$。点积是 $1,1,0$，除以 $sqrt(2)$ 得分数 $[0.7071,0.7071,0]$；指数是 $[2.028,2.028,1]$，归一化后权重是 $[0.4011,0.4011,0.1978]$。输出为 $0.4011[1,0] + 0.4011[1,1] + 0.1978[0,1] = [0.8022,0.5989]$。]

#par(hanging-indent: 1.5em)[#text(weight: "bold")[2.] 投影后 `q` 是 `(2,5,12)`，`k`、`v` 是 `(2,7,12)`；拆头后是 `(6,5,4)` 与 `(6,7,4)`（`batch*h=6`，`d_head=12/3=4`）。一维长度 `[4,7]` 重复后是 `[4,4,4,7,7,7]`，掩码是 `(6,1,7)`（或广播成 `(6,5,7)`）。SDPA 输出 `(6,5,4)`，合并后 `(2,5,12)`，最终 `(2,5,12)`。参数量 $4 times 12 times 12 = 576$，`bias=False` 不计偏置；`d_head=4`。]

#par(hanging-indent: 1.5em)[#text(weight: "bold")[3.] `repeat_interleave(2, dim=0)` 后是 `[2, 2, 5, 5]`，依次对应 `(b0h0, b0h1, b1h0, b1h1)`。误写 `repeat(2)` 得到 `[2, 5, 2, 5]`：`b0h1` 拿到样本 1 的长度 5，`b1h0` 拿到样本 0 的长度 2，这两个头错位；`b0h0` 与 `b1h1` 碰巧对。掩码形状是一维长度的 `(4, 1, 5)`，或广播展开成 `(4, n_q, 5)`。]

#par(hanging-indent: 1.5em)[#text(weight: "bold")[4.] `dec_valid_lens = torch.arange(1, 6).repeat(2, 1)`，形状 `(2,5)`，两行都是 `[1, 2, 3, 4, 5]`。查询下标 3 的有效长度是 4，掩码行是 `[True, True, True, True, False]`。若只写一维 `torch.arange(1, 6)`，`batch=2` 时按头展开后长度是 `5*h`，与查询批大小 `2*h` 对不上，SDPA 广播报错。若 `batch=5`，一维长度被当成每个样本一个固定长度：样本 $i$ 的所有查询都只能看前 $i+1$ 个键；样本 1 到 4 的靠前查询会看到未来（样本 4 的查询 0 看到键 0 到 4，样本 3 的查询 0 看到键 0 到 3），样本 0 的查询又只能看键 0。]

#par(hanging-indent: 1.5em)[#text(weight: "bold")[5.] $d = 6$ 时 $j = 0,1,2$，频率分别是 $1$、$10000^(-1\/3) approx 0.0464$、$10000^(-2\/3) approx 0.00215$。位置 0 是 $[0,1,0,1,0,1]$；位置 1 约为 $[0.8415,0.5403,0.0464,0.9989,0.0022,1.0000]$。正弦与余弦让任意位置可由公式直接算出，且固定位移 $delta$ 对应一个只依赖 $delta$、不依赖 $i$ 的 $2 times 2$ 旋转，给相对位置的学习提供线性形式；不同维度对的频率沿列递减。`P` 用 buffer 时进 `state_dict()`、随 `.to(device)` 搬、不进 `parameters()`、不需要梯度；普通属性不进 `state_dict()` 也不会搬设备；`nn.Parameter` 会变成可训练参数、被优化器更新。输入长度超过 `max_len` 时，`P` 只有 `max_len` 行，取前 $n$ 行仍是 `max_len` 行，与 `X` 的 $n$ 行形状不匹配，会报错。]

#par(hanging-indent: 1.5em)[#text(weight: "bold")[6.] 均值 4，方差 $(9+4+1+36)\/4 = 12.5$，分母 $sqrt(12.5 + 10^(-5)) approx 3.5355$，结果约为 $[-0.8485,-0.5657,-0.2828,1.6971]$。`AddNorm` 的 dropout 只作用在 $Y$ 上；`train()` 且 `dropout=1` 时 $Y$ 被清零，输出是 `LayerNorm(X)`，即约 $[-0.8485,-0.5657,-0.2828,1.6971]$。若写成 `LayerNorm(Dropout(X+Y))`，$X$ 也被清零，输出是 `LayerNorm(0)=0`。`eval()` 时 dropout 恒等，正确写法输出 `LayerNorm(X+Y)`。]

#par(hanging-indent: 1.5em)[#text(weight: "bold")[7.] `batch=2` 时，编码器前馈网络：`(2,6,16)` 过 `dense1` 得 `(2,6,64)`，ReLU 后仍 `(2,6,64)`，过 `dense2` 得 `(2,6,16)`。交叉注意力的查询来自 $Y$（当前解码器块第一子层经 `addnorm1` 的输出），形状 `(2,4,16)`；键与值来自 `enc_outputs`，形状 `(2,6,16)`。投影并拆头后查询是 `(8,4,4)`，键与值是 `(8,6,4)`；分数 `(8,4,6)`，SDPA 输出 `(8,4,4)`，合并后 `(2,4,16)`。`enc_valid_lens` 形状 `(2,)`，挡住源序列每个样本的 padding 位置。块输入 `X` 是前一个解码器层的输出；进入本块后先经过掩蔽自注意力与 `addnorm1` 才得到 $Y$。若把 `X` 当交叉注意力的查询，就没有利用本块掩蔽自注意力的更新，等于忽略当前已生成前缀带来的信息。]

#par(hanging-indent: 1.5em)[#text(weight: "bold")[8.] 对每个键下标 $j$，$j$ 小于有效长度的位置为 `True`，其余为 `False`；等价的掩码形状是 `(2, 1, 5)`，第 0 行是 `[True, True, True, False, False]`，第 1 行是 `[True, True, False, False, False]`。每个查询各用自己那一行时展开成 `(2, 3, 5)`。写成“大于等于”会把有效位置挡住、把 padding 位置留下，方向反了。三维 `q/k/v` 配 `(2, 1, 3, 5)` 的四维掩码时，广播会报 `RuntimeError`。SDPA 只返回输出，形状 `(2, 3, 4)`，不返回注意力权重。`dropout_p` 不自动看 `eval()`，推理时必须传 `0.0`。]

#block(breakable: false)[
#par(hanging-indent: 1.5em)[#text(weight: "bold")[9.] 三种架构的对比：]

#tab(
  columns: (auto, auto, auto, auto),
  align: (left, center, center, center),
  [架构], [计算复杂度], [顺序操作], [最大路径长度],
  [CNN（核 $k$）], [$cal(O)(k n d^2)$], [$cal(O)(1)$], [$cal(O)(n\/k)$],
  [RNN], [$cal(O)(n d^2)$], [$cal(O)(n)$], [$cal(O)(n)$],
  [自注意力], [$cal(O)(n^2 d)$], [$cal(O)(1)$], [$cal(O)(1)$],
)

教材与 Transformer 论文的表把卷积层内部视为沿序列方向可并行，顺序操作记 $cal(O)(1)$。层与层之间仍要依次执行；覆盖 $n$ 个位置要叠 $cal(O)(n\/k)$ 层，按层数算的顺序步是 $cal(O)(n\/k)$，最大路径长度 $cal(O)(n\/k)$ 也按层数算。表中的 $cal(O)(1)$ 与 $cal(O)(n\/k)$ 假设的层数口径不同：前者只按层内并行计，后者按叠层数计。

$k = 3$ 时每层宽度增加 2，两层之后感受野宽度是 5；$x_1$ 与 $x_5$ 的距离是 4，落在宽度 5 的感受野里。自注意力的分数矩阵是 $n times n$，计算复杂度 $cal(O)(n^2 d)$；序列变长时计算与显存按平方增长，这是它在长序列上的主要代价，而且它本身不区分顺序，需要位置编码。
]

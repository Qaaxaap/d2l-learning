// ---- 版面 ----
// 配色约定与 B22 相同：颜色只作辅助，转灰度后信息不能丢
#set document(title: "B24 多头注意力、自注意力与 Transformer", author: "d2l 私教")
#set page(paper: "a4", margin: (left: 32mm, right: 32mm, top: 18mm, bottom: 20mm))
#set page(footer: context {
  set text(size: 8pt, fill: rgb("#555"))
  grid(columns: (1fr, auto),
    text[B24 · 多头注意力、自注意力与 Transformer],
    align(right, text[#counter(page).display("1")]),
  )
})
#set text(font: ("Noto Serif CJK SC",), lang: "zh", size: 10pt)
#set par(leading: 0.85em, justify: true, first-line-indent: 0em, spacing: 1.1em)

// 标题
#show heading.where(level: 1): it => {
  set text(size: 17pt, weight: "bold", fill: rgb("#16324F"))
  block(above: 1.6em, below: 0.9em, width: 100%,
    [#it
     #v(2pt)
     #line(length: 100%, stroke: 1.2pt + rgb("#1F4E79"))])
}
#show heading.where(level: 2): it => {
  set text(size: 12.5pt, weight: "bold", fill: rgb("#1F4E79"))
  block(above: 1.3em, below: 0.6em, it)
}
#show heading.where(level: 3): it => {
  set text(size: 10.5pt, weight: "bold", fill: rgb("#444"))
  block(above: 0.9em, below: 0.4em, it)
}

// 行内代码
#show raw.where(block: false): it => box(
  fill: rgb("#F6F8FA"), inset: (x: 2.5pt, y: 0.5pt), radius: 1.5pt,
  text(font: ("DejaVu Sans Mono", "Noto Sans CJK SC"), size: 8.8pt, fill: rgb("#8B2252"), it.text),
)
// 代码块
#show raw.where(block: true): it => block(
  width: 100%, outset: (x: 18mm), fill: rgb("#F7F7F7"),
  stroke: (left: 2pt + rgb("#1F4E79")), inset: (x: 8pt, y: 6pt), radius: 0pt,
  text(font: ("DejaVu Sans Mono", "Noto Sans CJK SC"), size: 8.4pt, it),
)

// ---- 组件 ----
#let note(body, title: "要点", color: rgb("#1F4E79"), bg: rgb("#EDF3FA")) = block(
  width: 100%, fill: bg, stroke: (left: 2.5pt + color), radius: (right: 2pt),
  inset: (x: 9pt, y: 7pt), above: 0.9em, below: 0.9em,
  [#text(size: 9pt, weight: "bold", fill: color)[#title] #h(0.4em)
   #text(size: 9.5pt)[#body]],
)
#let warn(body) = note(body, title: "坑", color: rgb("#A33A2E"), bg: rgb("#FBEFEC"))
#let box-node(body, fill: rgb("#EDF3FA"), stroke: rgb("#1F4E79"), inset: 8pt) = box(
  inset: (x: inset, y: 5pt), radius: 3pt, stroke: 0.7pt + stroke, fill: fill,
  align(center, text(size: 9.5pt)[#body]),
)
#let arrow(body) = text(size: 13pt, fill: rgb("#666"))[#body]

#let flow(..items) = block(
  breakable: false, width: 100%, outset: (x: 18mm), above: 1em, below: 1em,
  grid(columns: (1fr,) * items.pos().len(), align: center + horizon,
    ..items.pos().map(x => x),
  ),
)
#let caption(body) = block(
  width: 100%, above: 0.3em, below: 1.2em,
  align(center, text(size: 8.8pt, fill: rgb("#666"))[#body]),
)
#let cell(v, fill: white) = box(
  width: 17pt, height: 15pt, fill: fill, stroke: 0.5pt + rgb("#999"),
  align(center + horizon, text(size: 7.2pt)[#v]),
)

// ---- 封面 ----
#page(footer: none)[
#align(center)[
  #v(36mm)
  #text(size: 11pt, fill: rgb("#777"))[动手学深度学习 · 第二版 · 第 10 章]
  #v(8mm)
  #text(size: 26pt, weight: "bold", fill: rgb("#16324F"))[多头注意力、自注意力]
  #text(size: 26pt, weight: "bold", fill: rgb("#16324F"))[与 Transformer]
  #v(6mm)
  #text(size: 12pt, fill: rgb("#555"))[从一次注意力到一个能堆深的块]
  #v(20mm)
  #block(width: 60%, stroke: (top: 0.8pt + rgb("#777")))
  #v(6mm)
  #text(size: 9.5pt, fill: rgb("#666"))[
    讲义 § B24 · 读完能自己写出多头注意力与编码器块
  ]
]
#v(1fr)
#align(center, text(size: 8.5pt, fill: rgb("#777"))[
  2026-12 · 第二版 · 源文件 notes/pdf/b24.typ
])
]

#pagebreak()

// ---- 目录 ----
#outline()
#v(8pt)
#text(size: 8.5pt, fill: rgb("#777"))[
  框标「要点」的是该记住的，标「坑」的是常错的。每节末尾的「自检」先自己写。
]

#pagebreak()

// ---- 这章学什么 ----
#heading(level: 1, outlined: false)[这章要解决的问题]

B23 造了一个注意力模块：给一组查询、键、值，算出一个加权平均。那一章里这个模块没有可学习的参数，查询、键、值怎么来由调用者决定。

这一章把它改造成能堆成深网络的基本部件。整章沿着一条问题链：

#block(width: 100%, [
  #let step(n, title, detail, color: rgb("#1F4E79")) = block(
    width: 100%, fill: rgb("#FAFAFA"), stroke: (left: 2.5pt + color),
    inset: (x: 9pt, y: 6pt), radius: (right: 2pt), below: 4pt,
    grid(columns: (auto, auto, 1fr), column-gutter: 8pt, align: horizon,
      text(size: 9pt, weight: "bold", fill: color)[§#n],
      text(size: 9.5pt, weight: "bold")[#title],
      text(size: 8.5pt, fill: rgb("#666"))[#detail],
    )
  )
  #step([1], [多头], [一个注意力只有一种相似度，同时学几种])
  #step([2], [形状变换], [怎样把头塞进一次矩阵运算])
  #step([3], [自注意力与掩蔽], [序列自己看自己，顺序问题和因果掩码])
  #step([4], [位置编码], [给没有顺序的注意力注入位置])
  #step([5], [Transformer], [编码器块、解码器块、LayerNorm 与 AddNorm])
  #step([6], [接口], [torch 的 SDPA 与 B23 的差异])
])

#v(6pt)
#note[
  读完这一章，你应该能做到五件事：手算 `transpose_qkv` 的每个头；算多头参数量；
  算位置编码；判断掩码；画出编码器块的数据流。第 8 节有自测题与判定标准。
]

#v(8pt)
#grid(columns: (1fr, 1fr), column-gutter: 18pt,
  block([
    #text(size: 9pt, weight: "bold", fill: rgb("#1F4E79"))[读之前需要的东西]
    #v(3pt)
    #set text(size: 8.5pt)
    #set par(leading: 0.75em)
    - B23 的缩放点积注意力与 `masked_softmax`
    - B23 的 `valid_lens` 两种形状
    - B18 的 BatchNorm（对比用）
  ]),
  block([
    #text(size: 9pt, weight: "bold", fill: rgb("#1F4E79"))[本章关键词]
    #v(3pt)
    #text(size: 8.5pt)[
      多头、拆头、`valid_lens`、因果掩码、
      位置编码、AddNorm、LayerNorm、SDPA
    ]
  ]),
)

// ============ 第 0 章 ============
#heading(level: 1)[0 符号约定]

这一章出现六个量，名字容易混。先把代码参数与数学符号对齐。

#table(columns: (auto, auto, auto, 1fr), stroke: (x, y) => (top: 0.5pt + rgb("#777")),
  align: (left, left, left, left),
  [代码参数], [数学符号], [是什么], [例子],
  [`num_hiddens`], [$p$], [一个位置的隐藏向量有多长], [8],
  [`num_heads`], [$h$], [隐藏向量切成几份], [2],
  [无], [$p slash h$], [每个头的向量有多长], [4],
  [`n_q` / `n_k`], [无], [查询个数 / 键值个数], [3 / 5],
  [`batch`], [无], [一次处理几个样本], [2],
  [`ffn_num_hiddens`], [$d_(f f)$], [前馈网络中间层有多宽], [32],
)

#warn[
  B23 里的 `h` 表示隐藏维，这一章的 `h` 表示头数。B23 的隐藏维在这一章写作 $p$ 或 `num_hiddens`。
  读 B23 的笔记时留意这个改名。
]

`num_hiddens` 必须能被 `num_heads` 整除。8 维切 2 个头，每头 4 维。切 3 个头得到非整数维，代码返回错误。

一句话记住关系：`num_heads × 每头维数 = num_hiddens`。

`n_q` 与 `n_k` 可以不同。编码器自注意力里两者相同；交叉注意力里查询来自解码器、键值来自编码器，两者可以不同（5.4 节）。

// ============ 第 1 章 ============
#heading(level: 1)[1 多头注意力]

#heading(level: 2)[1.1 先看 B23 的注意力少了什么]

B23 的 `DotProductAttention` 做三件事：算 $bold(Q) bold(K)^T slash sqrt(d)$、过 softmax 得权重、用权重对 $bold(V)$ 加权求和。

#note[整个过程没有一个可训练参数。给定同样的 $bold(Q)$、$bold(K)$、$bold(V)$，输出永远相同。]

要让注意力能学，得在进入注意力之前加可训练层：把查询、键、值各做一次线性变换。

$ bold(q)' = bold(W)_q bold(q), quad bold(k)' = bold(W)_k bold(k), quad bold(v)' = bold(W)_v bold(v) $

这样一组变换加一次注意力，叫一个头。变换矩阵就是这一头学到的知识：它决定用什么角度去看查询与键的相似性。

#heading(level: 2)[1.2 一组投影只定义一种相似度]

一个头里，$bold(W)_q$ 与 $bold(W)_k$ 把查询和键映射到一个子空间，相似度在这个子空间里算。

一个子空间只能量一种关系。看这个句子：他 喜欢 她 的 书。

#table(columns: (auto, 1fr), stroke: (x, y) => (top: 0.5pt + rgb("#777")),
  align: (left, left),
  [位置对], [可能的关系],
  [「喜欢」与「书」], [动宾],
  [「他」与「她」], [分别指代],
  [相邻的两个词], [位置邻近],
)

如果只有一组投影，模型得用同一个相似度同时照顾这三种关系，互相干扰。多加几组投影，每组在自己的子空间里算，就可能学到不同的关系。

#note[
  「每个头学一种关系」是解释，不是保证。头之间怎么分工，训练后才知道。
  多头的确定好处是：同样的参数，多了几个子空间和几次独立的注意力计算。
]

#heading(level: 2)[1.3 多头注意力的结构]

设头数为 $h$。每个头 $i$ 有三组自己的投影：$bold(W)_i^((q))$、$bold(W)_i^((k))$、$bold(W)_i^((v))$。

$ bold(h)_i = f(bold(W)_i^((q)) bold(q), bold(W)_i^((k)) bold(k), bold(W)_i^((v)) bold(v)) $

$f$ 是 B23 的缩放点积注意力。$h$ 个头的输出是 $h$ 个向量，拼起来再过一次线性变换 $bold(W)_o$：

$ "输出" = bold(W)_o [bold(h)_1; dots; bold(h)_h] $

每个头的维度是总维度除以头数：$p = 512$、$h = 8$ 时，每头 64 维。

#flow(
  box-node[查询 $bold(q)$], arrow[→], box-node[投影 $W_q$], arrow[→],
  box-node[拆成 $h$ 个头], arrow[→], box-node[各头注意力], arrow[→],
  box-node[拼接], arrow[→], box-node[输出投影 $W_o$],
)
#caption[多头的数据流：查询、键、值各过投影，拆成多个头并行算，拼回来后过输出投影。键和值走同样的路。]

#heading(level: 2)[1.4 参数量为什么不增加]

这是多头注意力最反直觉的一点：头数从 1 加到 8，参数量不变。

以 $p = 12$ 为例，算 $bold(W)_q$ 的参数数。

单头：$bold(W)_q$ 的形状是 `(12, d_q)`，共 $12 times d_q$ 个参数。

三头，每头 4 维：每个头自己的 $bold(W)_i^((q))$ 形状是 `(4, d_q)`，$4 times d_q$ 个参数。三个头共 $3 times 4 times d_q = 12 times d_q$ 个。

$h times (p slash h) = p$，头数约掉了。三个头的三块投影拼起来，恰好是一个 `(12, d_q)` 的大矩阵。所以实现里只需要一个 `nn.Linear(query_size, num_hiddens)`，用形状变换把它拆给各个头。

输出投影 $bold(W)_o$ 两种情形都要有，形状也都是 `(p, p)`。

#note[多头不是加参数，是把同样的参数切成几块，各自算一次注意力。]

#heading(level: 2)[1.5 自检 1]

#block(fill: rgb("#FAFAFA"), stroke: 0.6pt + rgb("#999"), inset: 9pt, radius: 2pt)[
  *题目*：`num_hiddens = 12`、`num_heads = 3`。写出三个数：每个头的维数、多头时 $bold(W)_q$ 的参数总数、改成单头 12 维时 $bold(W)_q$ 的参数数。
  #v(3pt)
  #text(size: 8.5pt, fill: rgb("#666"))[先自己写。答案与判定标准在 8.1 节。]
]

// ============ 第 2 章 ============
#heading(level: 1)[2 形状变换 `transpose_qkv`]

#heading(level: 2)[2.1 要把头变成批量]

torch 的注意力函数按三维张量写：`(batch, n, d)`，第 0 维是批量。

$h$ 个头要并行算，最直接的写法是写一个 $h$ 次的循环。实际实现不用循环：把头的维度挪进批量维里，一次算完：

$ ("batch", n, p) arrow ("batch" times h, n, p slash h) $

这一章的第 1 道代码题就做这件事。

#heading(level: 2)[2.2 直接 reshape 会怎样]

输入 `(batch, n, p)`。想把最后一维切成 $h$ 块，很多人先想到的是 `X.reshape(batch * h, n, p // h)`。

#warn[这个写法把头和位置弄混了。]

用具体数字走一遍。设 `batch = 1`、`n = 2`、`p = 6`、`h = 3`，每头 2 维：

$ X[0, 0] = [1,2,3,4,5,6], quad X[0, 1] = [7,8,9,10,11,12] $

位置 0 的三个头依次是 `[1,2]`、`[3,4]`、`[5,6]`。位置 1 的三个头依次是 `[7,8]`、`[9,10]`、`[11,12]`。

正确的切法（按头）应该给 3 个批量：

#align(center, table(columns: (auto, auto, auto), stroke: (x, y) => (top: 0.4pt + rgb("#999")), align: center,
  [批量], [位置 0], [位置 1],
  [0（头 0）], [`[1, 2]`], [`[7, 8]`],
  [1（头 1）], [`[3, 4]`], [`[9, 10]`],
  [2（头 2）], [`[5, 6]`], [`[11, 12]`],
))
#caption[正确：每个头拿同一个通道段，跨所有位置。]

直接 `reshape(3, 2, 2)` 得到的是：

#align(center, table(columns: (auto, auto, auto), stroke: (x, y) => (top: 0.4pt + rgb("#999")), align: center,
  [批量], [位置 0], [位置 1],
  [0], [`[1, 2]`], [`[3, 4]`],
  [1], [`[5, 6]`], [`[7, 8]`],
  [2], [`[9, 10]`], [`[11, 12]`],
))
#caption[错误：批量 0 的位置 1 是位置 0 的头 1。]

批量 0 的位置 1 拿到 `[3,4]`，那是位置 0 的头 1，不是位置 1 的头 0。形状 `(3,2,2)` 完全正确，内容全错。

原因：reshape 按内存顺序每 2 个分一组。内存里元素按位置 0、位置 1 排，连续 6 个数是位置 0 的三个头。它不知道「头」这个维在哪。

#heading(level: 2)[2.3 正确的三步]

必须先把「头」明确成一维，再把这一维挪到批量旁边。

输入形状 `(batch, n, p)`，设 `batch = 2`、`n = 3`、`p = 8`、`h = 2`，每头 4 维。用字母代替具体数值：
位置 0 的 8 个数写成 `a0..a3`（头 0）与 `b0..b3`（头 1）：

$ X[0, 0] = [a_0, a_1, a_2, a_3, b_0, b_1, b_2, b_3] $

#grid(columns: (1fr, auto, 1fr, auto, 1fr), column-gutter: 8pt, align: horizon,
  block(stroke: 0.6pt + rgb("#999"), inset: 6pt, radius: 2pt)[
    #text(size: 8pt, fill: rgb("#666"))[第 1 步 reshape 拆头]
    #v(2pt)
    $("batch", n, p) arrow ("batch", n, h, p slash h)$
  ],
  arrow[→],
  block(stroke: 0.6pt + rgb("#999"), inset: 6pt, radius: 2pt)[
    #text(size: 8pt, fill: rgb("#666"))[第 2 步 permute 挪头]
    #v(2pt)
    $("batch", h, n, p slash h)$
  ],
  arrow[→],
  block(stroke: 0.6pt + rgb("#999"), inset: 6pt, radius: 2pt)[
    #text(size: 8pt, fill: rgb("#666"))[第 3 步 reshape 拍平]
    #v(2pt)
    $("batch" times h, n, p slash h)$
  ],
)
#caption[顺序：先 reshape，再 permute，再 reshape。]

#let hcell(v, fc) = box(width: 22pt, height: 17pt, fill: fc, stroke: 0.5pt + rgb("#999"), align(center + horizon, text(size: 7.5pt)[#v]))

#align(center, block(breakable: false, above: 0.8em, below: 0.3em, [
  #text(size: 8.5pt, fill: rgb("#666"))[同一个位置的两组数，颜色按头分]
  #v(5pt)
  #grid(columns: (auto,) + (auto,) * 8, column-gutter: 2pt, row-gutter: 2pt,
    text(size: 7.5pt)[样本 0 位置 0],
    hcell("a0", rgb("#DCE8F7")), hcell("a1", rgb("#DCE8F7")), hcell("a2", rgb("#DCE8F7")), hcell("a3", rgb("#DCE8F7")),
    hcell("b0", rgb("#FDECEA")), hcell("b1", rgb("#FDECEA")), hcell("b2", rgb("#FDECEA")), hcell("b3", rgb("#FDECEA")),
  )
]))
#caption[浅蓝是头 0 的 4 个数，浅红是头 1 的 4 个数。reshape 后头 0 与头 1 分开成两行。]

拆完后 `(batch, n, h, p/h)`：第 2 维（下标从 0 起）是头。再 `permute` 交换第 1、2 维，得到 `(batch, h, n, p/h)`，样本 0 的头 0 成为独立的 `(n, p/h)` 矩阵。最后 `reshape` 把前两维合并成 `batch*h`，输出 4 个批量：样本 0 头 0、样本 0 头 1、样本 1 头 0、样本 1 头 1。

#note[记法：`reshape` 负责把连续的一段分给一个头，`permute` 负责把头挪到批量维。顺序不能换。]

#heading(level: 2)[2.4 逆变换 `transpose_output`]

注意力算完形状是 `(batch*h, n, p/h)`，要拼回 `(batch, n, p)`。把三步倒过来：

#table(columns: (auto, 1fr, auto), stroke: (x, y) => (top: 0.5pt + rgb("#777")),
  align: (left, left, left),
  [步], [做什么], [得到],
  [1], [把前两维看成 `(batch, h)`], [`(batch, h, n, p/h)`],
  [2], [交换第 1、2 维], [`(batch, n, h, p/h)`],
  [3], [把后两维合并], [`(batch, n, p)`],
)

两个函数互为逆操作，转一圈必须回到原值。

#heading(level: 2)[2.5 `permute` 与 `transpose`]

#table(columns: (auto, 1fr), stroke: (x, y) => (top: 0.5pt + rgb("#777")),
  align: (left, left),
  [函数], [作用],
  [`Tensor.transpose(dim0, dim1)`], [只交换两维，接收 2 个参数],
  [`Tensor.permute(d0, d1, d2, d3)`], [重新排列全部维，参数个数等于维数],
)

这里要交换第 1、2 维，`X.transpose(1, 2)` 与 `X.permute(0, 2, 1, 3)` 结果相同。写 `X.transpose(0, 2, 1, 3)` 会返回错误，因为参数个数超过 2。

#heading(level: 2)[2.6 自检 2]

#block(fill: rgb("#FAFAFA"), stroke: 0.6pt + rgb("#999"), inset: 9pt, radius: 2pt)[
  *题目*：`batch = 1`、`n = 2`、`p = 6`、`h = 3`，`X` 与 2.2 节相同。写出 `transpose_qkv(X, 3)` 三个批量在每个位置上的值，再写出直接 `reshape(3, 2, 2)` 的结果。
  #v(3pt)
  #text(size: 8.5pt, fill: rgb("#666"))[先自己写。答案与判定标准在 8.2 节。]
]

// ============ 第 3 章 ============
#heading(level: 1)[3 自注意力]

#heading(level: 2)[3.1 查询、键、值同源]

查询、键、值都来自同一个输入：

$ "输出" = "Attention"(X, X, X) $

每个位置对序列里所有位置算注意力，包括自己。

B23 的 seq2seq 里，查询来自解码器、键值来自编码器，是两个不同来源。自注意力里三者同源，让序列内部互相看。

#heading(level: 2)[3.2 手算一个位置的输出]

设序列 3 个位置，每个 2 维：

$ X = mat(1, 0; 0, 1; 1, 1) $

取第 0 个位置当查询，算它的输出。缩放点积要除以 $sqrt(2)$。

第 1 步，算分数。查询 `[1,0]` 与三个键做点积：$1, 0, 1$。除以 $sqrt(2) = 1.414$，得 `[0.707, 0, 0.707]`。

第 2 步，softmax：

$ e^0.707 = 2.028, quad e^0 = 1, quad e^0.707 = 2.028, quad "分母" = 5.056 $

权重 $= [0.401, 0.198, 0.401]$。

第 3 步，加权求和：

$ 0.401 times [1,0] + 0.198 times [0,1] + 0.401 times [1,1] = [0.802, 0.599] $

第 0 个位置的输出是 `[0.802, 0.599]`。其余两个位置同法计算。

#note[这里查询、键、值都是原始的 $X$，没有投影。代码题 T1 之后，多头注意力会先投影再算。]

#heading(level: 2)[3.3 与 RNN、CNN 比较]

#table(columns: (auto, auto, auto, auto), stroke: (x, y) => (top: 0.5pt + rgb("#777")),
  align: (left, left, left, left),
  [], [RNN], [CNN], [自注意力],
  [并行度], [差，必须逐步算], [好], [好],
  [任意两位置的最大路径长度], [$O(n)$], [$O(log_k n)$], [$O(1)$],
  [每层计算量], [$O(n d^2)$], [$O(k n d^2)$], [$O(n^2 d)$],
)

路径长度是梯度从输出传到一个远处输入要经过的边数。路径越长，远处依赖越难学。自注意力里任意两个位置直接相连，路径长度 1。

代价是 $O(n^2)$：$n$ 个位置两两都要算分数。序列越长，这部分开销增长越快。

#heading(level: 2)[3.4 掩蔽自注意力：`valid_lens` 的两种形状]

解码器生成第 $t$ 个词时，不能看到第 $t$ 个位置之后的词。做法是把不该看的位置遮住。

B23 的 `masked_softmax` 接收 `valid_lens`，有两种形状：

#table(columns: (auto, 1fr), stroke: (x, y) => (top: 0.5pt + rgb("#777")),
  align: (left, left),
  [`valid_lens` 形状], [含义],
  [`(batch,)`], [每个样本一个有效长度，该样本的所有查询共用],
  [`(batch, n_q)`], [每个查询各有一个有效长度],
)

因果掩码要用第二种。对 4 个位置的序列：

- 查询 0 只能看键 0，有效长度 1
- 查询 1 只能看键 0、1，有效长度 2
- 查询 2 只能看键 0、1、2，有效长度 3
- 查询 3 能看全部 4 个，有效长度 4

每个查询的长度不同，所以 `valid_lens` 必须是二维的：`(batch, n_q)`，每一行都是 `[1, 2, 3, 4]`。书上的写法是：

#raw(block: true, lang: "python", "dec_valid_lens = torch.arange(1, n + 1).repeat(batch, 1)")

#warn[
  如果按 B23 的一维约定传 `[1, 2, 3, 4]`：那会被解释成「样本 0 长度 1、样本 1 长度 2……」。
  样本 0 的所有查询只看第 0 个键，样本 1 的只看前 2 个键。语义完全不同。
]

#align(center, block(breakable: false, above: 0.8em, below: 0.3em, [
  #text(size: 8.5pt, fill: rgb("#666"))[因果掩码：每个查询只能看自己和左边的键]
  #v(5pt)
  #grid(columns: (auto,) + (auto,) * 4, column-gutter: 3pt, row-gutter: 3pt,
    [], text(size: 8pt)[键 0], text(size: 8pt)[键 1], text(size: 8pt)[键 2], text(size: 8pt)[键 3],
    text(size: 8pt)[查询 0], hcell("T", rgb("#DCE8F7")), hcell("F", rgb("#F0F0F0")), hcell("F", rgb("#F0F0F0")), hcell("F", rgb("#F0F0F0")),
    text(size: 8pt)[查询 1], hcell("T", rgb("#DCE8F7")), hcell("T", rgb("#DCE8F7")), hcell("F", rgb("#F0F0F0")), hcell("F", rgb("#F0F0F0")),
    text(size: 8pt)[查询 2], hcell("T", rgb("#DCE8F7")), hcell("T", rgb("#DCE8F7")), hcell("T", rgb("#DCE8F7")), hcell("F", rgb("#F0F0F0")),
    text(size: 8pt)[查询 3], hcell("T", rgb("#DCE8F7")), hcell("T", rgb("#DCE8F7")), hcell("T", rgb("#DCE8F7")), hcell("T", rgb("#DCE8F7")),
  )
]))
#caption[`T` 表示允许，`F` 表示遮住。]

#note[
  多头之后长度怎么扩：张量进了多头，批量维是 `batch*h`。用 `repeat_interleave(valid_lens, h, dim=0)`：
  样本 0 的长度复制给样本 0 的 $h$ 个头，样本 1 的复制给样本 1 的 $h$ 个头。
]

一维与二维的区别最终落在掩码张量上：一维时每个样本所有查询用同一个掩码行，掩码形状可广播成 `(batch*h, 1, n_k)`；二维时每个查询一行，掩码形状是 `(batch*h, n_q, n_k)`。

#heading(level: 2)[3.5 自检 3]

#block(fill: rgb("#FAFAFA"), stroke: 0.6pt + rgb("#999"), inset: 9pt, radius: 2pt)[
  *题目*：解码器自注意力，`batch = 2`、`n = 4`、`h = 2`。写出 `dec_valid_lens` 的形状与内容（两行）。如果错误地传一维 `[1, 2, 3, 4]`，模型会怎么掩蔽。
  #v(3pt)
  #text(size: 8.5pt, fill: rgb("#666"))[先自己写。答案与判定标准在 8.3 节。]
]

// ============ 第 4 章 ============
#heading(level: 1)[4 位置编码]

#heading(level: 2)[4.1 自注意力没有顺序]

交换序列里两个位置，输出只是跟着交换。模型本身分不出谁在前。

例子：把 3.2 节 $X$ 的两行对调，第 0 个位置的输出会变成原来第 2 个位置的输出。注意力权重根据内容算，不包含「第几」。

RNN 靠逐步递推天然带顺序，CNN 靠卷积核的位置。自注意力两者都没有。

做法：把位置信息加成向量，再加到输入上。

$ X' = X + P $

$P$ 与 $X$ 同形状 `(n, d)`。

#heading(level: 2)[4.2 正弦余弦编码]

$ p_(i, 2 j) = sin(i / 10000^(2 j / d)), quad p_(i, 2 j + 1) = cos(i / 10000^(2 j / d)) $

$i$ 是位置，$j$ 是维度编号的一半。偶数维用 sin，奇数维用 cos。

手算：设 $d = 4$，算前 3 个位置。

#table(columns: (auto, auto, auto), stroke: (x, y) => (top: 0.5pt + rgb("#777")),
  align: (left, left, left),
  [位置], [第 0、1 维（$j = 0$）], [第 2、3 维（$j = 1$）],
  [$i = 0$], [`sin(0)=0`、`cos(0)=1`], [`sin(0)=0`、`cos(0)=1`],
  [$i = 1$], [`sin(1)=0.8415`、`cos(1)=0.5403`], [`sin(0.01)=0.0100`、`cos(0.01)=0.99995`],
  [$i = 2$], [`sin(2)=0.9093`、`cos(2)=-0.4161`], [`sin(0.02)=0.0200`、`cos(0.02)=0.9998`],
)

第 2、3 维的分母是 $10000^(2/4) = 100$，所以 $i = 1$ 时角度是 $1/100 = 0.01$。

规律：靠前的维度变化快，编码细节；靠后的维度变化慢，编码大尺度位置。

#heading(level: 2)[4.3 实现要点]

`P` 由公式算出，不参与训练。用 `register_buffer` 存，不用 `nn.Parameter`。

#table(columns: (auto, 1fr), stroke: (x, y) => (top: 0.5pt + rgb("#777")),
  align: (left, left),
  [项], [说明],
  [`register_buffer("P", P)`], [在 `state_dict` 里，不在 `parameters()` 里，优化器不更新],
  [形状], [`(1, max_len, d)`，第一维 1 让它能广播到任意 batch],
  [前向], [`X + P[:, :n, :]`],
  [切片], [`0::2` 取偶数下标，`1::2` 取奇数下标],
)

#heading(level: 2)[4.4 为什么用三角函数]

1. *任意位置都能算出*。$P$ 不依赖序列长度，第 10000 个位置的编码可以直接算出来。
2. *相对位置可以线性表示*。$sin(i + delta)$ 能写成 $sin i$ 与 $cos i$ 的线性组合。模型学得到「相隔 $delta$ 个位置」这种关系。

第 2 条是可学习位置编码没有的性质。

#heading(level: 2)[4.5 自检 4]

#block(fill: rgb("#FAFAFA"), stroke: 0.6pt + rgb("#999"), inset: 9pt, radius: 2pt)[
  *题目*：`d = 4`，算出位置 $i = 3$ 的编码向量（四个数），保留 4 位小数。说明 `P` 该用什么存、为什么。
  #v(3pt)
  #text(size: 8.5pt, fill: rgb("#666"))[先自己写。答案与判定标准在 8.4 节。]
]

// ============ 第 5 章 ============
#heading(level: 1)[5 Transformer 结构]

#heading(level: 2)[5.1 整体结构]

Transformer 用注意力堆替换 B22 的两个 RNN：编码器由 $N$ 个编码器块堆叠，解码器由 $N$ 个解码器块堆叠。

#flow(
  box-node[源序列], arrow[→], box-node[嵌入 + 位置编码], arrow[→], box-node[编码器 $N$ 块], arrow[→],
  box-node(fill: rgb("#FDF4E3"), stroke: rgb("#C0872A"))[编码器输出],
)
#caption[编码器路径。编码器输出作为键和值，进入解码器的交叉注意力。]
#flow(
  box-node[目标序列], arrow[→], box-node[嵌入 + 位置编码], arrow[→], box-node[解码器 $N$ 块], arrow[→],
  box-node[线性层], arrow[→], box-node[输出],
)
#caption[解码器路径。每个解码器块的第二个子层读取编码器输出。]

#heading(level: 2)[5.2 编码器块]

每个块两个子层：

1. *多头自注意力*：查询、键、值都来自前一个块的输出。
2. *基于位置的前馈网络*：对每个位置独立做一次两层全连接。

每个子层包在 `AddNorm` 里。残差连接要求输入输出同维，所以 Transformer 里所有子层的输入输出都是 $p$ 维。

$ X arrow "LayerNorm"(X + "sublayer"(X)) $

#heading(level: 2)[5.3 基于位置的前馈网络]

对序列里每个位置单独过一个两层 MLP：

$ "FFN"(x) = max(0, x W_1 + b_1) W_2 + b_2 $

$W_1$ 把 $p$ 维升到 $d_(f f)$（一般 $d_(f f) = 4 p$），$W_2$ 降回来。

基于位置的意思是：同一个 MLP 作用在每个位置上，位置之间不交流。交流的事交给注意力层。

实现要点：`nn.Linear` 作用在最后一维，输入 `(batch, n, p)` 可以直接过，不需要展平。

#heading(level: 2)[5.4 解码器块]

三个子层：

1. *掩蔽多头自注意力*：查询、键、值都来自前一个块。遮住未来位置。
2. *编码器-解码器注意力*（交叉注意力）：查询来自解码器，键值来自编码器。
3. *前馈网络*。

三个子层都有 `AddNorm`。

交叉注意力的查询取自哪个张量：书上的实现里，是当前解码器块第一个子层经过 `AddNorm` 的输出 $Y$。它不是上一个块的输出。键和值来自编码器输出。

分工的由来：解码器要生成下一个词，手里的状态是问题。编码器输出是被查的表。B23 的 seq2seq 也是这个分工。

交叉注意力是编码器与解码器唯一的信息通道。其余部分两个模块互不知道。

#heading(level: 2)[5.5 训练时的掩蔽]

训练用强制教学（B22 的 4.2 节）。解码器输入是 `labels[:, :-1]`，标签是 `labels[:, 1:]`。

掩蔽自注意力保证第 $t$ 个位置只能看到第 0 到第 $t$ 个位置，与自回归要求一致。3.4 节讲过，掩码用二维的 `valid_lens`，每行 `[1, 2, ..., n]`，形状 `(batch, n_q)`。

#heading(level: 2)[5.6 自检 5]

#block(fill: rgb("#FAFAFA"), stroke: 0.6pt + rgb("#999"), inset: 9pt, radius: 2pt)[
  *题目*：不看书，写出编码器块从输入到输出的四个动作，标出每一步的形状。说明 dropout 放在哪。
  #v(3pt)
  #text(size: 8.5pt, fill: rgb("#666"))[先自己写。答案与判定标准在 8.5 节。]
]

// ============ 第 6 章 ============
#heading(level: 1)[6 层规范化与 AddNorm]

#heading(level: 2)[6.1 BatchNorm 与 LayerNorm]

#table(columns: (auto, auto, auto), stroke: (x, y) => (top: 0.5pt + rgb("#777")),
  align: (left, left, left),
  [], [BatchNorm（B18）], [LayerNorm],
  [归一化哪些元素], [同一个特征，跨批量], [同一个样本，跨特征],
  [依赖批量大小], [是], [否],
  [NLP 里用哪个], [不好用], [用这个],
)

NLP 里 BatchNorm 不好用：序列长度不定，padding 会混进统计量；批量小时统计量不可靠。LayerNorm 只看单个样本自己的特征维。

#heading(level: 2)[6.2 LayerNorm 手算]

对形状 `(batch, n, d)` 的输入，在最后一维（$d$）上算：

$ mu = 1/d sum_(k = 1)^d x_k, quad sigma^2 = 1/d sum_(k = 1)^d (x_k - mu)^2 $

$ "LN"(x) = (x - mu) / sqrt(sigma^2 + epsilon) dot.c gamma + beta $

手算：输入 `x = [1, 2, 3, 4]`，取 $gamma = 1$、$beta = 0$：

$ mu = 2.5, quad sigma^2 = 1.25, quad sigma approx 1.118 $

$ "输出" = (x - mu) / sigma = [-1.342, -0.447, 0.447, 1.342] $

形状 `(batch, n, d)` 里的 `(batch, n)` 两维各自独立。每个位置归一化自己的 $d$ 个特征。

#heading(level: 2)[6.3 AddNorm]

$ "AddNorm"(X, Y) = "LayerNorm"("Dropout"(Y) + X) $

$Y$ 是子层输出，$X$ 是残差输入。

#flow(
  box-node[子层输出 $Y$], arrow[→], box-node[Dropout], arrow[→],
  box-node[+], arrow[→], box-node[LayerNorm], arrow[→], box-node[输出],
)
#caption[AddNorm：dropout 只作用于子层输出。残差 $X$ 直接接到 +，不过 Dropout。]

dropout 只作用于子层输出，不作用于残差路径。把残差也丢掉会破坏梯度直通。代码题 T5 的改错里有一个反例。

#heading(level: 2)[6.4 自检 6]

#block(fill: rgb("#FAFAFA"), stroke: 0.6pt + rgb("#999"), inset: 9pt, radius: 2pt)[
  *题目*：`X = [1, 2, 3, 4]`，算出 LayerNorm 之后的四个数。`AddNorm` 里 dropout 的位置写错会怎样。
  #v(3pt)
  #text(size: 8.5pt, fill: rgb("#666"))[先自己写。答案与判定标准在 8.6 节。]
]

// ============ 第 7 章 ============
#heading(level: 1)[7 `F.scaled_dot_product_attention` 的接口设计]

B23 自己写了点积注意力。torch 2.0 起有现成实现：

#raw(block: true, lang: "python", "F.scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0)")

按五项看它的接口。

#heading(level: 2)[7.1 一次调用处理多少数据]

一次算出所有查询对所有键的注意力。不是一步一个词。

#table(columns: (auto, auto, 1fr), stroke: (x, y) => (top: 0.5pt + rgb("#777")),
  align: (left, left, left),
  [参数], [形状], [说明],
  [`query`], [`(batch, n_q, d)` 或 `(batch, h, n_q, d)`], [最后一维与 key 相同],
  [`key`], [`(batch, n_k, d)` 或 `(batch, h, n_k, d)`], [n_k 与 n_q 可以不同],
  [`value`], [`(batch, n_k, d_v)` 或 `(batch, h, n_k, d_v)`], [$d_v$ 可以与 $d$ 不同],
  [`attn_mask`], [可广播到 `(..., n_q, n_k)`], [bool 时 `True` 表示允许],
  [返回], [`(batch, n_q, d_v)`], [与输入维度数相同],
)

#heading(level: 2)[7.2 维度顺序]

三维时第 0 维是批量。四维时第 0 维批量、第 1 维头。

多头时把 `(batch*h, n, p/h)` 当成批量更大的三维张量传进去。这是第 2 节做形状变换的原因。

#heading(level: 2)[7.3 返回值和 dropout]

只返回加权求和的结果，不返回注意力权重。需要权重时自己按公式算一遍。`dropout_p` 作用在注意力权重上，默认 0.0。

#heading(level: 2)[7.4 掩码的语义]

`attn_mask` 用 bool 时，*`True` 表示允许参与，`False` 表示遮住*。

B23 的 `masked_softmax` 填 `-1e6` 的位置被遮住，两套语义相反。

#table(columns: (auto, auto, auto), stroke: (x, y) => (top: 0.5pt + rgb("#777")),
  align: (left, left, left),
  [函数], [允许参与], [被遮住],
  [`scaled_dot_product_attention`], [`True`], [`False`],
  [`masked_softmax`], [原值], [`-1e6`],
)

float 掩码是另一种语义：值直接加到分数上，用 `-inf` 遮住。

#warn[
  `attn_mask` 的 bool 语义容易记反：`True` 表示保留，`False` 表示遮住。写反了形状照样对，结果全错。
]

掩码形状与 `valid_lens` 的对应：

#table(columns: (auto, auto), stroke: (x, y) => (top: 0.5pt + rgb("#777")),
  align: (left, left),
  [`valid_lens` 形式], [掩码形状],
  [一维 `(batch,)`], [`(batch*h, 1, n_k)`，查询维用 1 广播],
  [二维 `(batch, n_q)`], [`(batch*h, n_q, n_k)`，每个查询一行],
)

传四维 `(batch*h, 1, 1, n_k)` 会与内部的分数张量对不上。

#heading(level: 2)[7.5 自检 7]

#block(fill: rgb("#FAFAFA"), stroke: 0.6pt + rgb("#999"), inset: 9pt, radius: 2pt)[
  *题目*：`batch = 2`、`num_heads = 3`、`n_q = 4`、`n_k = 4`、`valid_lens = [2, 4]`（一维）。写出 `attn_mask` 的形状，并逐行说明样本 0 的三个头允许看哪几个键。
  #v(3pt)
  #text(size: 8.5pt, fill: rgb("#666"))[先自己写。答案与判定标准在 8.7 节。]
]

// ============ 第 8 章 ============
#heading(level: 1)[8 自测题与答案]

#heading(level: 2)[8.0 先做题目]

先合上讲义做完这 7 题。每题后面有「判定标准」，写出来的答案对得上这些标准才算会。

#block(width: 100%, fill: rgb("#FAFAFA"), stroke: 0.6pt + rgb("#999"), inset: 12pt, radius: 2pt, above: 0.6em, below: 0.6em)[
  1. `num_hiddens = 12`、`num_heads = 3`。算出每头维数、多头时 $W_q$ 的参数总数、单头 12 维时 $W_q$ 的参数数。
  2. 写出 `transpose_qkv` 对 `X (1,2,6)`、`h = 3` 的三步结果，以及直接 `reshape(3,2,2)` 的结果。
  3. 解码器自注意力 `batch = 2`、`n = 4`、`h = 2`：`dec_valid_lens` 的形状与内容。一维 `[1,2,3,4]` 会怎么错。
  4. `d = 4`、`i = 3` 的位置编码（4 个数）。`P` 用什么存、为什么。
  5. 编码器块的四个动作与形状。dropout 放在哪。
  6. `X = [1,2,3,4]` 的 LayerNorm 输出。dropout 位置写错会怎样。
  7. `batch = 2`、`h = 3`、`n_q = n_k = 4`、`valid_lens = [2,4]`：`attn_mask` 的形状与样本 0 各行的允许位置。
]

#pagebreak()

#heading(level: 2)[8.1 自检 1 答案]

每头维数 $= 12 / 3 = 4$。每个 $W_q$ 形状 `(4, 12)`，48 个参数。三个头共 144 个。单头 12 维时 $W_q$ 形状 `(12, 12)`，144 个参数。

*判定标准*：写出 4、144、144，并指出 $3 times (4 times 12) = 12 times 12$。

#heading(level: 2)[8.2 自检 2 答案]

正确的 `transpose_qkv`：批量 0（头 0）`[1,2]` 与 `[7,8]`；批量 1（头 1）`[3,4]` 与 `[9,10]`；批量 2（头 2）`[5,6]` 与 `[11,12]`。

直接 `reshape(3, 2, 2)`：批量 0 `[1,2]` 与 `[3,4]`；批量 1 `[5,6]` 与 `[7,8]`；批量 2 `[9,10]` 与 `[11,12]`。

*判定标准*：正确表里每个头拿同一个通道段；错误表里位置 1 拿到位置 0 的其他头。

#heading(level: 2)[8.3 自检 3 答案]

`dec_valid_lens` 形状 `(2, 4)`，内容 `[[1, 2, 3, 4], [1, 2, 3, 4]]`。

传一维 `[1, 2, 3, 4]` 时，按 B23 的约定，它表示「样本 0 长度 1、样本 1 长度 2、样本 2 长度 3、样本 3 长度 4」——一共 4 个样本，且每个样本的所有查询只看列出的长度。这批输入只有 2 个样本，语义完全错位。

*判定标准*：形状写 `(2, 4)` 不是 `(4,)`；两行相同；说明一维是「每个样本一个长度」。

#heading(level: 2)[8.4 自检 4 答案]

$i = 3$、$d = 4$：

#table(columns: (auto, auto, auto), stroke: (x, y) => (top: 0.5pt + rgb("#777")),
  align: (left, left, left),
  [维], [计算], [值],
  [0], [$sin(3 / 10000^0) = sin(3)$], [`0.1411`],
  [1], [$cos(3)$], [`-0.9900`],
  [2], [$sin(3 / 10000^(0.5)) = sin(0.03)$], [`0.0300`],
  [3], [$cos(0.03)$], [`0.9996`],
)

`P` 用 `register_buffer` 存。它由公式算出，不参与训练，不在 `parameters()` 里，优化器不会更新它。

*判定标准*：前两维用角度 3，后两维用角度 0.03；偶数维 sin、奇数维 cos；说出 buffer 与 Parameter 的区别。

#heading(level: 2)[8.5 自检 5 答案]

#table(columns: (auto, auto, auto), stroke: (x, y) => (top: 0.5pt + rgb("#777")),
  align: (left, left, left),
  [步], [操作], [形状],
  [1], [自注意力：$X$ 同时当 q、k、v], [`(batch, n, p)` → `(batch, n, p)`],
  [2], [`AddNorm(X, 第 1 步)`], [`(batch, n, p)`],
  [3], [FFN], [`(batch, n, p)` → `(batch, n, p)`，中间到 $d_(f f)$],
  [4], [`AddNorm(第 2 步, 第 3 步)`], [`(batch, n, p)`],
)

dropout 在 `AddNorm` 里，只作用于子层输出。

*判定标准*：说出 2 个 AddNorm；说出 dropout 只作用于子层输出。

#heading(level: 2)[8.6 自检 6 答案]

`[1,2,3,4]` 的 LayerNorm 输出是 `[-1.342, -0.447, 0.447, 1.342]`（$gamma = 1$、$beta = 0$）。

如果 dropout 写在加法之后（`dropout(Y + X)`），残差路径 $X$ 也会被随机丢掉。正确做法是 `LayerNorm(dropout(Y) + X)`。

*判定标准*：写出四个归一化值；指出残差不能被 dropout。

#heading(level: 2)[8.7 自检 7 答案]

形状 `(6, 1, 4)`。批量维是 `batch × num_heads = 2 × 3 = 6`，查询那一维用 1 来广播。

样本 0 的三个头掩码相同，都是 `[True, True, False, False]`。样本 1 的掩码全为 `True`。

*判定标准*：形状第一维是 6；`True` 表示允许；`valid_lens = 2` 遮住后两个键。

#heading(level: 2)[8.8 做不出来时回看]

#table(columns: (auto, auto), stroke: (x, y) => (top: 0.5pt + rgb("#777")),
  align: (left, left),
  [题], [回看小节],
  [8.1], [1.4],
  [8.2], [2.2 与 2.3],
  [8.3], [3.4],
  [8.4], [4.2 与 4.3],
  [8.5], [5.2 与 6.3],
  [8.6], [6.2 与 6.3],
  [8.7], [7.4],
)

回看后隔一天重做。看着答案能读懂不算会，不看书能写出来才算会。

// ============ 速查 ============
#heading(level: 1)[命令速查]

#table(columns: (auto, 1fr, auto), stroke: (x, y) => (top: 0.5pt + rgb("#777")),
  align: (left, left, left),
  [命令], [作用], [节],
  [`x.reshape(batch, n, h, -1)`], [拆出头维], [2.3],
  [`x.permute(0, 2, 1, 3)`], [交换头维与序列维], [2.3],
  [`x.transpose(1, 2)`], [同上，只交换两维], [2.5],
  [`torch.repeat_interleave(valid_lens, h, dim=0)`], [把长度按头复制], [3.4],
  [`torch.arange(1, n + 1).repeat(batch, 1)`], [生成因果掩码的 `valid_lens`], [3.4],
  [`torch.arange(0, d, 2)`], [取偶数维下标], [4.2],
  [`P[:, :, 0::2] = ...`], [步长切片赋值], [4.3],
  [`torch.pow(10000, ...)`], [位置编码的频率], [4.2],
  [`register_buffer(name, tensor)`], [存不训练的张量], [4.3],
  [`nn.LayerNorm(d)`], [现成的层规范化], [6.2],
  [`F.scaled_dot_product_attention(...)`], [算注意力], [7],
)
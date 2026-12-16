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
#set par(leading: 0.85em, justify: false, first-line-indent: 0em, spacing: 1.1em)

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
#let box-node(body, fill: rgb("#EDF3FA"), stroke: rgb("#1F4E79"), inset: 8pt) = box(
  inset: (x: inset, y: 5pt), radius: 3pt, stroke: 0.7pt + stroke, fill: fill,
  align(center, text(size: 9.5pt)[#body]),
)
#let dbox(body, fill: rgb("#EDF3FA"), stroke: rgb("#1F4E79")) = block(
  width: 100%, fill: fill, stroke: 0.6pt + stroke, inset: (x: 4pt, y: 5pt),
  radius: 2pt, align(center + horizon, text(size: 8.4pt)[#body]),
)
#let arrow(body) = text(size: 13pt, fill: rgb("#666"))[#body]
#let arrow-sm() = text(size: 10pt, fill: rgb("#666"))[→]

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
#let hcell(v, fc: rgb("#D3E2F4")) = box(
  width: 20pt, height: 16pt, fill: fc, stroke: 0.5pt + rgb("#999"),
  align(center + horizon, text(size: 7.6pt)[#v]),
)
#let tcell(v, fc: rgb("#D3E2F4")) = box(
  width: 22pt, height: 17pt, fill: fc, stroke: 0.5pt + rgb("#999"),
  align(center + horizon, text(size: 7.8pt)[#v]),
)

// ---- 封面 ----
#page(footer: none)[
#set par(justify: false)
#align(center)[
  #v(36mm)
  #text(size: 11pt, fill: rgb("#777"))[动手学深度学习 · 第二版 · 第 10 章]
  #v(8mm)
  #text(size: 24pt, weight: "bold", fill: rgb("#16324F"))[多头注意力、自注意力]
  #text(size: 24pt, weight: "bold", fill: rgb("#16324F"))[与 Transformer]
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
#outline(depth: 2)

#pagebreak()

B23 的注意力模块只做一件事：给定查询、键和值，按相关程度加权平均。它没有可训练的参数，查询、键和值从哪里来由调用方决定。把它接在 seq2seq 里，解码器能每一步重看整个输入，但“该关注什么”仍由调用方给的表示决定，模型自己学不到。

这一章补上的就是这一层。给查询、键和值各加一组可训练的投影，注意力就能学着衡量相似度。一组投影只对应一种相似度，于是同时用几组，再把几个头的输出拼回去。这样得到的多头注意力（multihead attention）可以并行计算，也成了 Transformer 的基本单元。

对应教材第二版 10.5、10.6、10.7（#link("https://zh.d2l.ai/chapter_attention-mechanisms/multihead-attention.html")[多头注意力]、#link("https://zh.d2l.ai/chapter_attention-mechanisms/self-attention-and-positional-encoding.html")[自注意力与位置编码]、#link("https://zh.d2l.ai/chapter_attention-mechanisms/transformer.html")[Transformer]）；第一版没有这一章。第二版给 `transpose_qkv`、`transpose_output`、`MultiHeadAttention`、`PositionalEncoding`、`AddNorm`、`LayerNorm` 标了 `#@save`，这一章要自己写。代码题只验形状、数值和掩蔽行为，不训练模型。

// ============ 第 0 章 ============
#heading(level: 1)[0 符号约定]

这一章用 $p$ 表示 `num_hiddens`，用 $h$ 表示 `num_heads`。B23 用 $h$ 表示隐藏维，在这一章改记为 $p$，读 B23 的笔记时留意这个改名。

#block(breakable: false, above: 0.4em, below: 0.4em)[
  #table(columns: (auto, auto, auto, 1fr), stroke: (x, y) => (top: 0.5pt + rgb("#777")),
    align: (left, left, left, left),
    [代码参数], [数学符号], [含义], [例子],
    [`num_hiddens`], [$p$], [一个位置的隐藏向量长度], [8],
    [`num_heads`], [$h$], [隐藏向量切成几份], [2],
    [无], [$p slash h$], [每个头的向量长度], [4],
    [`n_q`、`n_k`], [无], [查询个数、键值个数], [3、5],
    [`batch`], [无], [一次处理几个样本], [2],
    [`ffn_num_hiddens`], [$d_(f f)$], [前馈网络中间层宽度], [32],
  )
]

每个头的维数是 $p slash h$，因此 `num_hiddens` 必须能被 `num_heads` 整除。8 维切 2 个头，每头 4 维；8 维切 3 个头没有整数解，reshape 时会失败。

序列长度分查询个数 `n_q` 与键值个数 `n_k`。自注意力里两者相等；交叉注意力里查询来自解码器、键值来自编码器，两者可以不同。

// ============ 第 1 章 ============
#heading(level: 1)[1 多头注意力]

#heading(level: 2)[1.1 可学习的投影]

B23 的 `DotProductAttention` 先算 $bold(Q) bold(K)^T slash sqrt(d)$，再对分数做 softmax 得到权重，最后用权重对 $bold(V)$ 加权求和。整个过程没有一个可训练参数：给定同样的 $bold(Q)$、$bold(K)$、$bold(V)$，输出总是一样。

要让注意力能学，可以在进入注意力之前加一层可训练变换，把查询、键和值各投影一次：

$ bold(q)' = bold(W)_q bold(q), quad bold(k)' = bold(W)_k bold(k), quad bold(v)' = bold(W)_v bold(v) $

一组变换加一次缩放点积注意力，称为一个头（head）。投影矩阵决定在哪个子空间里比较查询与键。

#heading(level: 2)[1.2 多个子空间]

同一个句子里往往同时存在几种关系。以“他 喜欢 她 的 书”为例，“喜欢”和“书”之间是动宾关系，“他”和“她”指代不同的人，相邻的词之间还有位置上的邻近。

一个头里，$bold(W)_q$ 和 $bold(W)_k$ 把查询和键映到同一个子空间，注意力在这个子空间里量相似度。只有一组投影时，三种关系都要用同一把尺子衡量，彼此干扰。用几组独立的投影把查询和键映到不同子空间，让每个头在自己的子空间里计算，可能是有益的。把某个头解释成某一种关系只是事后的说法，头之间怎么分工由训练决定；能确定的是，在参数总量不变时，$h$ 个头给出 $h$ 个子空间和 $h$ 次独立的注意力计算，可以表示比单次加权平均更复杂的函数。

#heading(level: 2)[1.3 多头注意力的结构]

设头数为 $h$。每个头 $i$ 有三组自己的投影：$bold(W)_i^((q))$、$bold(W)_i^((k))$、$bold(W)_i^((v))$。第 $i$ 个头的输出是

$ bold(h)_i = f(bold(W)_i^((q)) bold(q), bold(W)_i^((k)) bold(k), bold(W)_i^((v)) bold(v)) $

其中 $f$ 是缩放点积注意力。$h$ 个头的输出拼接起来，再过一次线性变换 $bold(W)_o$ 得到最终输出：

$ "输出" = bold(W)_o [bold(h)_1; dots; bold(h)_h] $

每个头的维数取 $p slash h$。例如 $p = 512$、$h = 8$ 时，每头 64 维。如果每个头仍取 $p$ 维，拼接后的维数变成 $h p$，投影和输出变换的参数都会随头数增长；取 $p slash h$ 使拼接后的总维数回到 $p$，参数规模与单头相当。

#block(breakable: false, width: 100%, outset: (x: 18mm), above: 0.9em, below: 0.3em, [
  #set par(justify: false)
  #grid(
    columns: (26mm, 5mm, 31mm, 5mm, 36mm, 5mm, 34mm, 5mm, 15mm, 5mm, 15mm),
    align: center + horizon,
    dbox[查询、键、值], arrow-sm(), dbox[线性投影#linebreak()$W_q$、$W_k$、$W_v$],
    arrow-sm(), dbox[拆成 $h$ 个头#linebreak()缩放点积注意力],
    arrow-sm(), dbox[拼接#linebreak()transpose_output],
    arrow-sm(), dbox[$W_o$], arrow-sm(), dbox[输出],
  )
])
#caption[多头注意力的数据流：查询、键、值各过线性投影，拆成 h 个头并行做缩放点积注意力，拼回后过输出投影。]

#heading(level: 2)[1.4 参数量]

以 $p = 12$ 为例，算头数从 1 加到 3 时 $bold(W)_q$ 的参数总量。这里不计偏置，与默认的 `bias=False` 一致。

单头时 $bold(W)_q$ 的形状是 `(12, d_q)`，共 $12 times d_q$ 个参数。三头时每头 4 维，每个头的 $bold(W)_i^((q))$ 形状是 `(4, d_q)`，三个头合计 $3 times 4 times d_q = 12 times d_q$ 个。$h times (p slash h) = p$，头数约掉了；三个头的投影拼在一起，正好是一个 `(12, d_q)` 的大矩阵。

实现里因此只建一个 `nn.Linear(query_size, num_hiddens)`，再用第 2 节的形状变换分给各个头。输出投影 $bold(W)_o$ 在两种情形下都存在，形状都是 `(p, p)`。参数总量没有变；头数改变的是同一组参数怎样切分、计算几次注意力。

// ============ 第 2 章 ============
#heading(level: 1)[2 形状变换]

#heading(level: 2)[2.1 头与批量的合并]

torch 的注意力函数接收 `(batch, n, d)` 的三维张量，第 0 维是批量。$h$ 个头各算一次时，可以写一个 $h$ 次的循环，也可以把头这一维并进批量维，一次算完：

$ ("batch", n, p) -> ("batch" times h, n, p slash h) $

第 1 道代码题 `transpose_qkv` 做的就是这件事。

#heading(level: 2)[2.2 直接 reshape 的问题]

输入 `(batch, n, p)`，想把最后一维切成 $h$ 块。一个常见的起点是 `X.reshape(batch * h, n, p // h)`，这样切出来的并不是按头分组的数据。

以 `batch=1`、`n=2`、`p=6`、`h=3` 为例，每头 2 维：

#raw(block: true, lang: "python", "X[0, 0] = [1, 2, 3, 4, 5, 6]\nX[0, 1] = [7, 8, 9, 10, 11, 12]")

位置 0 的三个头依次是 `[1,2]`、`[3,4]`、`[5,6]`，位置 1 的三个头依次是 `[7,8]`、`[9,10]`、`[11,12]`。按头分组时，3 个批量应当是这样的：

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

两种结果的形状都是 `(3, 2, 2)`。直接 reshape 的批量 0 在位置 1 拿到 `[3, 4]`，那是位置 0 的头 1，不是位置 1 的头 0 `[7, 8]`。reshape 按内存中元素的先后顺序每 2 个分一组；元素按位置 0、位置 1 排列，连续 6 个数属于位置 0 的三个头，reshape 不知道头这一维在哪里。

#heading(level: 2)[2.3 拆头、换位、合并]

要让每个头拿到所有位置上自己那段通道，需要先把头拆成独立的一维，再把它挪到批量维旁边。以 `batch=2`、`n=3`、`p=8`、`h=2` 为例，每头 4 维。样本 0 位置 0 的 8 个数记作 `a0..a3` 与 `b0..b3`，分别属于头 0 和头 1：

#raw(block: true, lang: "python", "X[0, 0] = [a0, a1, a2, a3,  b0, b1, b2, b3]")

#table(columns: (auto, 1fr, auto), stroke: (x, y) => (top: 0.4pt + rgb("#999")),
  align: (left, left, left), inset: (y: 4pt),
  [步], [操作], [形状],
  [1], [reshape 拆出头维], [`(batch, n, p)` → `(batch, n, h, p/h)`],
  [2], [permute 把头挪到批量旁], [`(batch, n, h, p/h)` → `(batch, h, n, p/h)`],
  [3], [reshape 合并前两维], [`(batch, h, n, p/h)` → `(batch*h, n, p/h)`],
)

第一步 reshape 把最后一维拆成 `(h, p/h)`，下标 2 成为头。第二步 permute 交换第 1、2 维，样本 0 的头 0 成为一个独立的 `(n, p/h)` 矩阵。第三步 reshape 把前两维合并成 `batch*h`，输出 4 个批量，依次是样本 0 头 0、样本 0 头 1、样本 1 头 0、样本 1 头 1。

#align(center, block(breakable: false, above: 0.8em, below: 0.3em, [
  #text(size: 8.5pt, fill: rgb("#666"))[样本 0 位置 0 的 8 个数，颜色按头分]
  #v(5pt)
  #grid(columns: (auto,) + (auto,) * 8, column-gutter: 2pt, row-gutter: 2pt,
    text(size: 7.6pt)[位置 0],
    hcell("a0"), hcell("a1"), hcell("a2"), hcell("a3"),
    hcell("b0", fc: rgb("#E5A096")), hcell("b1", fc: rgb("#E5A096")),
    hcell("b2", fc: rgb("#E5A096")), hcell("b3", fc: rgb("#E5A096")),
  )
]))
#caption[蓝底是头 0 的 4 个数，红底是头 1 的 4 个数；灰度打印时红底更深。reshape 先把它们分开，permute 再把头挪到批量旁。]

reshape 先把头拆成独立的一维，permute 才能把它挪到批量旁，顺序不能换。

#heading(level: 2)[2.4 逆变换]

注意力算完的形状是 `(batch*h, n, p/h)`，要拼回 `(batch, n, p)`。`transpose_output` 把三步倒过来。

#block(breakable: false, above: 0.4em, below: 0.4em)[
  #table(columns: (auto, 1fr, auto), stroke: (x, y) => (top: 0.5pt + rgb("#777")),
    align: (left, left, left),
    [步], [做什么], [得到],
    [1], [把前两维看成 `(batch, h)`], [`(batch, h, n, p/h)`],
    [2], [交换第 1、2 维], [`(batch, n, h, p/h)`],
    [3], [合并后两维], [`(batch, n, p)`],
  )
]

两个函数互为逆操作，来回一次回到原值。

#heading(level: 2)[2.5 `permute` 与 `transpose`]

`Tensor.transpose(dim0, dim1)` 只交换两维，接收两个参数；`Tensor.permute(d0, d1, d2, d3)` 重新排列全部维，参数个数与维数相同。交换第 1、2 维时，`X.transpose(1, 2)` 与 `X.permute(0, 2, 1, 3)` 结果相同；`X.transpose(0, 2, 1, 3)` 会因参数过多而失败。

// ============ 第 3 章 ============
#heading(level: 1)[3 自注意力]

#heading(level: 2)[3.1 查询、键、值同源]

自注意力（self-attention）里，查询、键和值都来自同一个输入：

$ "输出" = "Attention"(X, X, X) $

每个位置对序列里所有位置算注意力，包括自己。B23 的 seq2seq 里查询来自解码器、键值来自编码器，两者是不同的来源；自注意力让序列内部互相看。

#heading(level: 2)[3.2 一个位置的输出]

设序列有 3 个位置，每个位置 2 维：

#raw(block: true, lang: "python", "X = [[1, 0],\n     [0, 1],\n     [1, 1]]")

取第 0 个位置作查询，算它的输出。缩放点积先除以 $sqrt(2)$。查询 `[1, 0]` 与三个键的点积分别是 1、0、1，除以 1.414 后得到分数 `[0.707, 0, 0.707]`。三个分数指数化后为 `[2.028, 1, 2.028]`，总和 5.056，softmax 权重为 `[0.401, 0.198, 0.401]`。按权重对三个值加权求和：

$ 0.401 times [1,0] + 0.198 times [0,1] + 0.401 times [1,1] = [0.802, 0.599] $

第 0 个位置的输出是 `[0.802, 0.599]`，其余两个位置同法计算。这里查询、键和值都直接取自 $X$，没有投影；代码题 T2 会先投影再算。

#heading(level: 2)[3.3 与 RNN、CNN 的比较]

RNN 必须按时间步递推，任意两个位置之间的路径长度是 $O(n)$。卷积层一次只看窗口内的位置，靠堆叠层数扩大感受野，最大路径长度是 $O(n/k)$。自注意力里任意两个位置直接相连，路径长度是 1。

代价在计算量上。每个位置都要与所有位置算分数，一层的时间复杂度是 $O(n^2 d)$，序列越长增长越快；CNN 一层是 $O(k n d^2)$。Transformer 之后的长文本模型大多在降低这一项开销。

#block(breakable: false, above: 0.4em, below: 0.4em)[
  #table(columns: (auto, auto, auto, auto), stroke: (x, y) => (top: 0.5pt + rgb("#777")),
    align: (left, left, left, left),
    [], [RNN], [CNN], [自注意力],
    [并行度], [差，必须逐步算], [好], [好],
    [任意两位置的最大路径长度], [$O(n)$], [$O(n/k)$], [$O(1)$],
    [每层计算量], [$O(n d^2)$], [$O(k n d^2)$], [$O(n^2 d)$],
  )
]

#heading(level: 2)[3.4 掩蔽与 `valid_lens` 的两种形状]

解码器生成第 $t$ 个词时，看不到第 $t$ 个位置之后的词，需要把那些位置遮住。B23 的 `masked_softmax` 用 `valid_lens` 表示哪些键有效，它接受两种形状：

#block(breakable: false, above: 0.4em, below: 0.4em)[
  #table(columns: (auto, 1fr), stroke: (x, y) => (top: 0.5pt + rgb("#777")),
    align: (left, left),
    [`valid_lens` 形状], [含义],
    [`(batch,)`], [每个样本一个有效长度，该样本的所有查询共用],
    [`(batch, n_q)`], [每个查询各有一个有效长度],
  )
]

因果掩码（causal mask）要用第二种。4 个位置的序列里，查询 0 只能看键 0，有效长度 1；查询 1 只能看键 0、1，有效长度 2；查询 2 能看键 0、1、2，有效长度 3；查询 3 能看全部 4 个，有效长度 4。每个查询的长度不同，因此 `valid_lens` 写成形状 `(batch, n_q)` 的二维张量，每一行都是 `[1, 2, 3, 4]`。书上的写法是：

#raw(block: true, lang: "python", "dec_valid_lens = torch.arange(1, n + 1).repeat(batch, 1)")

如果按一维的约定传 `[1, 2, 3, 4]`，它会被解释成每个样本各有一个长度：样本 0 的所有查询只看键 0，样本 1 的只看键 0、1，依此类推。样本数变成 4，与这批数据的 2 个样本对不上；掩蔽也变成按样本共享，而这里需要的是按查询逐行变化。

#align(center, block(breakable: false, above: 0.8em, below: 0.3em, [
  #text(size: 8.5pt, fill: rgb("#666"))[因果掩码：每个查询只能看自己和左边的键]
  #v(5pt)
  #grid(columns: (auto,) + (auto,) * 4, column-gutter: 3pt, row-gutter: 3pt,
    [], text(size: 8pt)[键 0], text(size: 8pt)[键 1], text(size: 8pt)[键 2], text(size: 8pt)[键 3],
    text(size: 8pt)[查询 0], tcell("T"), tcell("F", fc: rgb("#D9D9D9")), tcell("F", fc: rgb("#D9D9D9")), tcell("F", fc: rgb("#D9D9D9")),
    text(size: 8pt)[查询 1], tcell("T"), tcell("T"), tcell("F", fc: rgb("#D9D9D9")), tcell("F", fc: rgb("#D9D9D9")),
    text(size: 8pt)[查询 2], tcell("T"), tcell("T"), tcell("T"), tcell("F", fc: rgb("#D9D9D9")),
    text(size: 8pt)[查询 3], tcell("T"), tcell("T"), tcell("T"), tcell("T"),
  )
]))
#caption[`T` 表示允许，`F` 表示遮住；每一行是 `[1, 2, 3, 4]`，形状 `(batch, n_q)`。]

多头之后批量维是 `batch*h`，长度也要按头展开：`torch.repeat_interleave(valid_lens, h, dim=0)` 把样本 0 的长度连续复制给样本 0 的 $h$ 个头，再复制样本 1 的。直接写 `valid_lens.repeat(h)` 会得到 `[L0, L1, L0, L1]` 的顺序，样本 0 的第二个头会拿到样本 1 的长度。

两类长度的区别最后落在掩码张量上：一维 `valid_lens` 下每个样本的所有查询共用一行掩码，可广播成 `(batch*h, 1, n_k)`；二维 `valid_lens` 下每个查询一行，掩码形状是 `(batch*h, n_q, n_k)`。第 7 节会看到它们在 `scaled_dot_product_attention` 里的用法。

// ============ 第 4 章 ============
#heading(level: 1)[4 位置编码]

#heading(level: 2)[4.1 顺序信息]

自注意力只按内容算权重。交换序列里两个位置，输出只是跟着交换；把 3.2 节的 $X$ 两行对调，第 0 个位置的输出变成原来第 2 个位置的输出。模型本身分不出谁在前。

RNN 靠逐步递推带有顺序，CNN 靠卷积核的位置，自注意力两者都没有。为了让模型知道位置，可以把位置信息算成向量再加到输入上：

$ X' = X + P $

$P$ 与 $X$ 同形状 `(n, d)`。

#heading(level: 2)[4.2 正弦余弦编码]

位置编码（positional encoding）的每一维用不同频率的正弦或余弦：

$ p_(i, 2 j) = sin(i / 10000^(2 j / d)), quad p_(i, 2 j + 1) = cos(i / 10000^(2 j / d)) $

$i$ 是位置，$j = 0, 1, dots, d/2 - 1$；偶数维用 sin，奇数维用 cos。取 $d = 4$，前三个位置的值如下（保留 4 位小数）。

#block(breakable: false, above: 0.4em, below: 0.4em)[
  #table(columns: (auto, auto, auto), stroke: (x, y) => (top: 0.5pt + rgb("#777")),
    align: (left, left, left),
    [位置], [第 0、1 维（$j = 0$）], [第 2、3 维（$j = 1$）],
    [$i = 0$], [`sin(0)=0`、`cos(0)=1`], [`sin(0)=0`、`cos(0)=1`],
    [$i = 1$], [`sin(1)=0.8415`、`cos(1)=0.5403`], [`sin(0.01)=0.0100`、`cos(0.01)=1.0000`],
    [$i = 2$], [`sin(2)=0.9093`、`cos(2)=-0.4161`], [`sin(0.02)=0.0200`、`cos(0.02)=0.9998`],
  )
]

第 2、3 维的分母是 $10000^(2/4) = 100$，所以 $i = 1$ 时角度是 $1/100 = 0.01$。靠前的维度频率高，变化快；靠后的维度频率低，变化慢。

#heading(level: 2)[4.3 实现]

$P$ 由公式算出，训练中不更新，因此用 `register_buffer("P", P)` 存。若把 `P` 包成 `nn.Parameter`，优化器会把它当参数更新。注册成 buffer 后，`P` 出现在 `state_dict` 里，不在 `parameters()` 里。

形状取 `(1, max_len, d)`，第 0 维的 1 让它能广播到任意 batch。实现时用 `torch.arange` 生成位置与维度下标，用 `torch.pow` 算 $10000^(2 j / d)$，把每个位置、每个 $j$ 对应的角度放进一个 `(max_len, d/2)` 的矩阵 $X$。偶数维取 `P[:, :, 0::2] = torch.sin(X)`，奇数维取 `P[:, :, 1::2] = torch.cos(X)`。

前向把前 $n$ 个位置的编码加到输入上，再过 dropout，即 `Dropout(X + P[:, :n, :])`。`Dropout` 是 `nn.Dropout` 的实例，丢弃概率由构造参数 `dropout` 决定；推理时 `eval()` 下 dropout 不丢弃。T3 的签名里保留了 `dropout` 参数，前向也要用上。

#heading(level: 2)[4.4 为什么用三角函数]

位置编码按公式逐元素计算，不依赖序列长度；只要预计算的 `max_len` 足够大，任意位置都能直接算出。相对位移也容易表示：$sin(i + delta)$ 可以写成 $sin i$ 与 $cos i$ 的线性组合，相隔 $delta$ 个位置这种关系在编码里表现为线性变换。这是选择固定三角函数的一个理由；位置编码也可以做成可训练参数，两种做法在后续模型里都有人使用。

// ============ 第 5 章 ============
#heading(level: 1)[5 Transformer 结构]

#heading(level: 2)[5.1 整体结构]

Transformer 用注意力和前馈网络替换 B22 的两个 RNN。编码器由 $N$ 个编码器块堆叠，解码器由 $N$ 个解码器块堆叠。

#block(breakable: false, width: 100%, outset: (x: 18mm), above: 0.9em, below: 0.3em, [
  #set par(justify: false)
  #grid(columns: (22mm, 7mm, 38mm, 7mm, 34mm, 7mm, 38mm), align: center + horizon,
    dbox[源序列], arrow-sm(), dbox[嵌入 + 位置编码], arrow-sm(), dbox[编码器块 × $N$], arrow-sm(), dbox[编码器输出],
  )
  #v(6pt)
  #grid(columns: (22mm, 7mm, 38mm, 7mm, 40mm, 7mm, 22mm, 7mm, 16mm), align: center + horizon,
    dbox[目标序列], arrow-sm(), dbox[嵌入 + 位置编码], arrow-sm(), dbox[解码器块 × $N$], arrow-sm(), dbox[线性层], arrow-sm(), dbox[输出],
  )
])
#caption[Transformer 整体结构：编码器输出作为交叉注意力的键和值，进入解码器。]

源序列先经过嵌入与位置编码，送入编码器，得到编码器输出。目标序列同样经过嵌入与位置编码，送入解码器，解码器的输出再经过线性层得到每个位置的 logits。编码器输出作为键和值进入解码器的交叉注意力。

#heading(level: 2)[5.2 编码器块]

每个编码器块有两个子层：多头自注意力，以及基于位置的前馈网络。每个子层外都包一层 `AddNorm`：

$ X -> "LayerNorm"(X + "sublayer"(X)) $

残差连接要求输入与输出同维，因此 Transformer 里各子层的输入输出都取 $p$ 维。自注意力的查询、键、值都来自前一个块的输出；前馈网络对每个位置单独计算。

#heading(level: 2)[5.3 基于位置的前馈网络]

前馈网络（feed-forward network）对序列里每个位置独立地过同一个两层 MLP：

$ "FFN"(x) = max(0, x W_1 + b_1) W_2 + b_2 $

$W_1$ 把 $p$ 维升到 $d_(f f)$（一般取 $d_(f f) = 4 p$），$W_2$ 再降回 $p$ 维。“基于位置”指同一个 MLP 作用在每个位置上，位置之间不交流；跨位置的信息交换交给注意力层。

实现上 `nn.Linear` 作用在最后一维，输入 `(batch, n, p)` 可以直接通过，不需要展平。两层线性层之间接 `nn.ReLU()`。

#heading(level: 2)[5.4 解码器块]

解码器块有三个子层：掩蔽多头自注意力、编码器-解码器注意力（交叉注意力，cross-attention）和前馈网络，三个子层都包在 `AddNorm` 里。

交叉注意力的查询来自当前解码器块第一个子层经过 `AddNorm` 之后的输出 $Y$，键和值来自编码器输出；查询并不直接取上一个解码器块的输出。书上的解码器实现先算自注意力与 `addnorm1`，再把 $Y$ 送进 `attention2`。正文里的“前一个解码器层的输出”是这一块的输入 $X$；按实现，真正送进交叉注意力的是块内第一子层之后的 $Y$。这样分工来自解码器的任务：生成下一个词时，它手里只有已经解码出的状态，源句的信息保存在编码器输出里。源句内容只通过交叉注意力进入解码器，其余子层都在解码器自己的表示上计算。B23 的 seq2seq 也是同一种分工。

#heading(level: 2)[5.5 训练时的掩蔽]

训练用强制教学（B22 的 4.2 节）。解码器输入是 `labels[:, :-1]`，标签是 `labels[:, 1:]`。掩蔽自注意力保证第 $t$ 个查询只能看到第 0 到第 $t$ 个键，与自回归的要求一致。第 3.4 节讨论过，这里用二维 `valid_lens`，形状 `(batch, n_q)`，每一行是 `[1, 2, ..., n]`。

// ============ 第 6 章 ============
#heading(level: 1)[6 层规范化与 AddNorm]

#heading(level: 2)[6.1 BatchNorm 与 LayerNorm]

两者都把数据重新中心化、重新缩放，区别在归一化的维度。BatchNorm 对同一个特征跨批量统计均值和方差，依赖批量大小；LayerNorm 在同一个样本内部跨特征统计，不依赖批量大小。

#block(breakable: false, above: 0.4em, below: 0.4em)[
  #table(columns: (auto, auto, auto), stroke: (x, y) => (top: 0.5pt + rgb("#777")),
    align: (left, left, left),
    [], [BatchNorm（B18）], [LayerNorm],
    [归一化哪些元素], [同一个特征，跨批量], [同一个样本，跨特征],
    [依赖批量大小], [是], [否],
    [NLP 里常用哪个], [较少], [较多],
  )
]

自然语言序列长度不定，padding 的位置如果混进统计量，BatchNorm 的均值与方差会偏；批量小的时候统计量也不可靠。层规范化（layer normalization）只看单个位置自己的特征维，因此 Transformer 和多数 NLP 模型使用它。

#heading(level: 2)[6.2 LayerNorm 的计算]

对形状 `(batch, n, d)` 的输入，LayerNorm 在最后一维上算均值和方差：

$ mu = 1/d sum_(k = 1)^d x_k, quad sigma^2 = 1/d sum_(k = 1)^d (x_k - mu)^2 $

$ "LN"(x) = (x - mu) / sqrt(sigma^2 + epsilon) dot.c gamma + beta $

取 `x = [1, 2, 3, 4]`、$gamma = 1$、$beta = 0$，均值是 2.5，方差是 1.25，标准差约 1.118，归一化后的输出是 `[-1.342, -0.447, 0.447, 1.342]`。形状 `(batch, n, d)` 里的 `(batch, n)` 两维各自独立，每个位置只归一化自己的 $d$ 个特征。

实现时 `nn.LayerNorm(normalized_shape)` 建这一层，`normalized_shape` 传 $d$；$gamma$ 和 $beta$ 由这一层内部维护，默认初值为 1 和 0。`eps` 默认是 1e-5，加到方差上防止除以 0。

#heading(level: 2)[6.3 AddNorm]

$ "AddNorm"(X, Y) = "LayerNorm"("Dropout"(Y) + X) $

$Y$ 是子层输出，$X$ 是残差输入。dropout 只作用在子层输出上，残差路径直接与 Dropout 的结果相加；把残差也丢掉会破坏梯度直通。代码题 T5 里有一处把 dropout 写在加法之后的写法。

#block(breakable: false, width: 100%, outset: (x: 18mm), above: 0.9em, below: 0.3em, [
  #set par(justify: false)
  #grid(columns: (26mm, 6mm, 22mm, 6mm, 12mm, 6mm, 28mm, 6mm, 16mm), align: center + horizon,
    dbox[子层输出 $Y$], arrow-sm(), dbox[Dropout], arrow-sm(), dbox[$+$],
    arrow-sm(), dbox[LayerNorm], arrow-sm(), dbox[输出],
  )
])
#caption[AddNorm：子层输出 Y 先过 Dropout，再与残差 X 相加，最后过 LayerNorm；残差 X 不经过 Dropout。]

// ============ 第 7 章 ============
#heading(level: 1)[7 `scaled_dot_product_attention` 的接口]

B23 自己写了点积注意力。torch 2.0 起有现成实现：

#raw(block: true, lang: "python", "F.scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0)")

#block(breakable: false, above: 0.9em, below: 0.4em)[
  #heading(level: 2)[7.1 一次调用处理的数据量]
  一次算出所有查询对所有键的注意力，不是一步一个词。参数形状如下。
  #v(1pt)
  #table(columns: (auto, auto, 1fr), stroke: (x, y) => (top: 0.5pt + rgb("#777")),
    align: (left, left, left),
    [参数], [形状], [说明],
    [`query`], [`(batch, n_q, d)` 或 `(batch, h, n_q, d)`], [最后一维与 key 相同],
    [`key`], [`(batch, n_k, d)` 或 `(batch, h, n_k, d)`], [n_k 与 n_q 可以不同],
    [`value`], [`(batch, n_k, d_v)` 或 `(batch, h, n_k, d_v)`], [$d_v$ 可以与 $d$ 不同],
    [`attn_mask`], [可广播到 `(..., n_q, n_k)`], [bool 时 `True` 表示允许],
    [返回], [`(batch, n_q, d_v)` 或 `(batch, h, n_q, d_v)`], [与输入维度数相同],
  )
]

#heading(level: 2)[7.2 维度顺序]

三维时第 0 维是批量；四维时第 0 维批量、第 1 维头。多头时把 `(batch*h, n, p/h)` 当成批量更大的三维张量传进去，这也是第 2 节做形状变换的原因。

#heading(level: 2)[7.3 返回值与 dropout]

只返回加权求和的结果，不返回注意力权重；需要权重时按 3.2 节的步骤自己算。`dropout_p` 作用在注意力权重上，默认 0.0，训练时传实际概率，推理时传 0。

#heading(level: 2)[7.4 掩码的语义]

`attn_mask` 用 bool 时，`True` 表示允许参与，`False` 表示遮住；B23 的 `masked_softmax` 用 `-1e6` 遮住，两套语义相反。

#block(breakable: false, above: 0.4em, below: 0.4em)[
  #table(columns: (auto, auto, auto), stroke: (x, y) => (top: 0.5pt + rgb("#777")),
    align: (left, left, left),
    [函数], [允许参与], [被遮住],
    [`scaled_dot_product_attention`], [`True`], [`False`],
    [`masked_softmax`], [原值], [`-1e6`],
  )
]

float 掩码是另一种语义，值直接加到分数上，用 `-inf` 遮住。

掩码形状与 `valid_lens` 的对应：一维 `valid_lens` 下掩码可广播成 `(batch*h, 1, n_k)`，查询维用 1 广播；二维 `valid_lens` 下掩码形状是 `(batch*h, n_q, n_k)`，每个查询一行。这里的输入是三维张量，掩码也要是三维；写成四维 `(batch*h, 1, 1, n_k)` 会与分数张量广播出多余的维度，运行时报形状不匹配。

// ============ 速查 ============
#heading(level: 1)[命令速查]

#table(columns: (auto, 1fr, auto), stroke: (x, y) => (top: 0.5pt + rgb("#777")),
  align: (left, left, left),
  table.header([命令], [作用], [讲义哪一节]),
  [`nn.Linear(in, out, bias=...)`], [线性层，最后一维], [1.4、5.3],
  [`Tensor.reshape(...)`], [拆头或合并前两维], [2.3],
  [`Tensor.permute(0, 2, 1, 3)`], [交换头维与序列维], [2.3],
  [`Tensor.transpose(1, 2)`], [只交换两维], [2.5],
  [`torch.repeat_interleave(valid_lens, h, dim=0)`], [把长度按头复制], [3.4],
  [`torch.arange(1, n + 1).repeat(batch, 1)`], [生成因果掩码长度], [3.4],
  [`torch.arange(start, end, step)`], [生成等差序列], [4.3],
  [`torch.pow(base, exp)`], [逐元素求幂], [4.3],
  [`P[:, :, 0::2] = ...`], [偶数维步长赋值], [4.3],
  [`register_buffer(name, tensor)`], [存不训练的张量], [4.3],
  [`nn.Dropout(p)`], [丢弃层，训练置零], [4.3、6.3],
  [`nn.LayerNorm(normalized_shape)`], [层规范化], [6.2],
  [`nn.ReLU()`], [逐元素取最大值], [5.3],
  [`F.scaled_dot_product_attention(...)`], [缩放点积注意力], [7],
)


// ============ 自测题 ============
#pagebreak()
#heading(level: 1)[自测题]

+ `num_hiddens = 12`、`num_heads = 3`。写出每头维数、多头时 $W_q$ 的参数总数、改成单头 12 维时 $W_q$ 的参数数。
+ `X` 形状 `(1, 2, 6)`，两行是 `[1,2,3,4,5,6]` 与 `[7,8,9,10,11,12]`，`num_heads = 3`。写出 `transpose_qkv(X, 3)` 三个批量在位置 0、位置 1 的值，以及直接 `reshape(3, 2, 2)` 的结果，指出后者哪里错。
+ 解码器自注意力，`batch = 2`、`n = 4`、`h = 2`。写出 `dec_valid_lens` 的形状与内容；如果传一维 `[1, 2, 3, 4]` 会怎样。
+ `d = 4`、`i = 3`，算出位置编码的四个数（保留 4 位小数）。`P` 用什么存，为什么。
+ 写出编码器块从输入到输出的四个动作与各步形状；dropout 放在哪里。
+ `X = [1, 2, 3, 4]`，取 $gamma = 1$、$beta = 0$，算出 LayerNorm 之后的四个数。`AddNorm` 里 dropout 的位置写错会怎样。
+ `batch = 2`、`num_heads = 3`、`n_q = n_k = 4`、`valid_lens = [2, 4]`（一维）。写出 `attn_mask` 的形状，并说明样本 0 的三个头允许看哪些键。

#pagebreak()

#heading(level: 1)[答案]

*1.* 每头维数 $= 12/3 = 4$。每个 $W_q$ 形状 `(4, 12)`，48 个参数；三个头共 144 个。单头 12 维时 $W_q$ 形状 `(12, 12)`，也是 144 个参数。$3 times (4 times 12) = 12 times 12$，头数约掉。

*2.* `transpose_qkv` 的三个批量：

#align(center, table(columns: (auto, auto, auto), stroke: (x, y) => (top: 0.4pt + rgb("#999")), align: center,
  [批量], [位置 0], [位置 1],
  [0（头 0）], [`[1, 2]`], [`[7, 8]`],
  [1（头 1）], [`[3, 4]`], [`[9, 10]`],
  [2（头 2）], [`[5, 6]`], [`[11, 12]`],
))

直接 `reshape(3, 2, 2)`：

#align(center, table(columns: (auto, auto, auto), stroke: (x, y) => (top: 0.4pt + rgb("#999")), align: center,
  [批量], [位置 0], [位置 1],
  [0], [`[1, 2]`], [`[3, 4]`],
  [1], [`[5, 6]`], [`[7, 8]`],
  [2], [`[9, 10]`], [`[11, 12]`],
))

直接 reshape 的批量 0 在位置 1 是 `[3, 4]`，那是位置 0 的头 1；按头分组时位置 1 应拿到 `[7, 8]`。

*3.* `dec_valid_lens` 形状 `(2, 4)`，两行都是 `[1, 2, 3, 4]`。传一维 `[1, 2, 3, 4]` 时，按 B23 的约定它表示 4 个样本各有一个长度：样本 0 的所有查询只看键 0，样本 1 的只看键 0、1，依此类推。这批数据只有 2 个样本，长度也与逐查询掩蔽对不上。

*4.* $i = 3$、$d = 4$：第 0 维 $sin(3) = 0.1411$，第 1 维 $cos(3) = -0.9900$，第 2 维 $sin(3 / 10000^(0.5)) = sin(0.03) = 0.0300$，第 3 维 $cos(0.03) = 0.9996$。`P` 用 `register_buffer` 存：它由公式算出，不参与训练，不在 `parameters()` 里，优化器不会更新它。

*5.* 四个动作：

#block(breakable: false, above: 0.4em, below: 0.4em)[
  #table(columns: (auto, auto, auto), stroke: (x, y) => (top: 0.5pt + rgb("#777")),
    align: (left, left, left),
    [步], [操作], [形状],
    [1], [自注意力，$X$ 同时当查询、键、值], [`(batch, n, p)` → `(batch, n, p)`],
    [2], [`AddNorm(X, 第 1 步)`], [`(batch, n, p)`],
    [3], [前馈网络], [`(batch, n, p)` → `(batch, n, p)`，中间到 $d_(f f)$],
    [4], [`AddNorm(第 2 步, 第 3 步)`], [`(batch, n, p)`],
  )
]

dropout 在 `AddNorm` 里，只作用于子层输出。

*6.* 均值 2.5、方差 1.25、标准差约 1.118，输出 `[-1.342, -0.447, 0.447, 1.342]`。若写成 `dropout(Y + X)`，残差路径 $X$ 也被随机置零；应为 `LayerNorm(dropout(Y) + X)`。

*7.* 形状 `(6, 1, 4)`：批量维 $2 times 3 = 6$，查询维用 1 广播。样本 0 的三个头掩码相同，都是 `[True, True, False, False]`；样本 1 的三个头全是 `True`。

做错的题回到对应小节重读，隔一天再做一遍。

# B23 注意力机制

B22 的 seq2seq 有一个硬瓶颈：整个输入压成一个定长背景变量。
输入 5 个词还是 50 个词，解码器拿到的都是同一形状的向量。

本章讲注意力机制。它让解码器每一步重新看一遍整个输入，按相关程度加权取平均。

本章讲四件事。第一，评分函数的几种形式。第二，掩蔽 softmax。
第三，一个最简单的注意力模型。第四，把机制接回 seq2seq 的 Bahdanau 注意力。

## 与书对应

| 讲义小节 | 纸质书（第一版） | 电子版（第二版） |
|---|---|---|
| 1 为什么需要注意力 | 10.11 的开头 | [10.1](https://zh.d2l.ai/chapter_attention-mechanisms/attention-cues.html) |
| 2 查询、键、值 | 10.11 的开头 | 10.1 |
| 3 Nadaraya-Watson | 无，第一版没有 | [10.2](https://zh.d2l.ai/chapter_attention-mechanisms/nadaraya-waston.html) |
| 4 掩蔽 softmax | 无 | [10.3](https://zh.d2l.ai/chapter_attention-mechanisms/attention-scoring-functions.html) 开头 |
| 5 加性注意力 | 10.11 的 $\boldsymbol{v}^\top\tanh(\cdots)$ | 10.3 的"加性注意力" |
| 6 缩放点积注意力 | 10.11 提到的内积 | 10.3 的"缩放点积注意力" |
| 7 Bahdanau 注意力 | 10.11 的"更新隐藏状态" | [10.4](https://zh.d2l.ai/chapter_attention-mechanisms/bahdanau-attention.html) |
| 8 实现会踩的坑 | 散在正文里，本节汇总 | 同上 |
| 自测题 | 无 | 无 |

**两版覆盖差异很大**。第一版的注意力一节只有 Bahdanau 一个应用。
它没有 Nadaraya-Watson、没有掩蔽 softmax、也没有把评分函数单独抽出来。

这三块只有第二版有。本章以电子版为主。

**解锁点**：v2 的 `masked_softmax`、`AdditiveAttention`、`DotProductAttention`、
`NadarayaWatson` 都标了 `#@save`。本章要自己写。

## 1 为什么需要注意力

### 1.1 B22 的瓶颈

B22 的编码器把整个输入读完，取最后一步的隐藏状态当背景变量：

$$\boldsymbol{c} = \boldsymbol{h}_T$$

这个向量是**定长**的。输入 5 个词与输入 50 个词，$\boldsymbol{c}$ 的形状相同。

50 个词的信息要挤进一个 $h$ 维向量。很多细节丢失。

**具体表现**：翻译长句子时，句末的词还能对得上，句首的词经常翻错或漏掉。
因为句首的信息经过几十步传递，已经被稀释。

### 1.2 注意力的思路

不问「怎么把整个输入压成一个向量」，改问「解码到这一步时，该看输入的哪些部分」。

做法：

- 解码器每一步重新看一遍整个输入的所有位置。
- 给每个位置算一个相关度分数。
- 按分数加权取平均，得到这一步的背景变量。

**关键差别**：

| | B22 | 本章 |
|---|---|---|
| 背景变量 | $\boldsymbol{c} = \boldsymbol{h}_T$，固定 | $\boldsymbol{c}_{t'} = \sum_t \alpha_{t't}\boldsymbol{h}_t$，每步重算 |
| 长输入 | 压成一个向量，丢信息 | 每个位置都保留，按需取 |

注意力不是新的一层网络。它是「加权平均」这个操作加一个学出来的打分函数。

## 2 查询、键、值

### 2.1 三个概念

先给定义，再用一句话类比。

| 概念 | 是什么 | 形状 |
|---|---|---|
| **查询**（query）| 我现在想要什么 | 一个向量 `(d,)`；`n_q` 个组成 `(n_q, d)` |
| **键**（key）| 每个位置的「标识」 | 一个向量 `(d,)`；`n_k` 个组成 `(n_k, d)` |
| **值**（value）| 实际被加权平均的内容 | 一个向量 `(v,)`；`n_k` 个组成 `(n_k, v)` |

#### 查询是什么

**查询是一个向量**，不是词，也不是一个集合。它由 `d` 个浮点数组成，
代表「我此刻想找什么」。

`n_q` 个查询排成一个矩阵，形状 `(n_q, d)`。在 seq2seq 里通常只有 1 个查询。

#### 拿着 q 去哪里查

**去 `keys` 里查，取回 `values`**。

具体过程：

1. `keys` 是 `n_k` 个向量，排成 `(n_k, d)`。
2. `queries` 是 `n_q` 个向量，排成 `(n_q, d)`。
3. 每个查询与**每一个**键算一个分数。`n_q` 个查询乘 `n_k` 个键，得到 `(n_q, n_k)` 的分数矩阵。
4. 分数过 softmax，归一化成权重。
5. 用权重对 `values` 加权求和，得到 `(n_q, v)`。

**`keys` 与 `values` 一一对应**。第 $i$ 个键配第 $i$ 个值，数量都是 `n_k`。

所以「第 3 个键与这个查询最像」意味着「重点取回第 3 个值」。

**不是只取一个**。注意力对全部 `n_k` 个值加权平均。最像的那个值权重最大，
但其余的值也按相似度分到一份。

#### 用数据库打比方

数据库有两列：key 与 value。你拿一个 query 去查，系统找出与 query 最匹配的 key，
取回对应的 value。

注意力做同一件事，三处不同：

| | 数据库 | 注意力 |
|---|---|---|
| 查什么 | 精确匹配 | 算相似度分数 |
| 查到几条 | 一条或几条 | 全部 `n_k` 条 |
| 取回什么 | 匹配到的那条 value | 全部 value 的加权平均 |

**「去哪里查」这一问，两边答案一样**：都在 `keys` 里查，取回的都是 `values`。

#### 为什么叫「查询」

它是**主动发起匹配**的一方。键是被查的，值是被取回的。

这个命名来自信息检索。一张表里若干条记录，每条有 key 与 value。
用户提交一个 query，系统返回最相关的那些 value 的加权结果。

#### 在 seq2seq 里具体是什么

翻译「我爱学习」时，解码器生成 "learning" 这一步：

| 概念 | 具体是什么 | 形状 |
|---|---|---|
| 查询 | 解码器上一步的隐藏状态 $\boldsymbol{s}_{t'-1}$ | `(batch, h)` |
| 键 | 编码器每个时间步的输出 $\boldsymbol{h}_t$ | `(batch, T, h)` |
| 值 | 同样 $\boldsymbol{h}_t$ | `(batch, T, h)` |

**查询只有 1 个**（解码器一次生成一个词），所以 `n_q = 1`。
键与值各有 `T` 个（源语言有 `T` 个词），所以 `n_k = T`。

打分的结果大概是「学习」这个位置的分数最高。加权平均后，
背景变量主要包含「学习」的信息。解码器据此生成 "learning"。

### 2.2 形状里每个字母是什么

后面所有小节都用这几个字母。先记牢，不然看形状表就是一堆符号。

| 字母 | 含义 | 一个例子 |
|---|---|---|
| `batch` | 一次处理几个样本 | 32 |
| `n_q` | **查询有几个** | 解码器一步只有 1 个 |
| `n_k` | **键有几个**，也是值的个数 | 源语言 5 个词时是 5 |
| `d` | **查询与键各用几个数表示** | 64 |
| `v` | **值用几个数表示** | 64，也可以不同 |

#### `d` 是什么

一个查询是一个向量。`d` 是这个向量的长度。

`d = 64` 表示每个查询由 64 个浮点数组成。键也一样，所以查询与键的形状里最后一维都是 `d`。

**为什么查询与键必须同长**：第二步要算内积 $\boldsymbol{q}^\top \boldsymbol{k}$。
两个向量做内积，长度必须一样。

#### `v` 是什么

一个值也是一个向量。`v` 是它的长度。

**为什么用两个字母而不是都用 `d`**：值不参与内积。它只是被加权平均的内容。
加权平均不改变向量长度，所以值的长度可以随便定，记作 `v`，与 `d` 无关。

常见的设置有 `d = v`（如 Transformer 里都是 64），也有 `v` 比 `d` 小的。

#### 具体数字走一遍

设：

```
batch = 2,  n_q = 3,  n_k = 5,  d = 4,  v = 2
```

| 张量 | 形状 | 用白话说 |
|---|---|---|
| Q | `(2, 3, 4)` | 2 个样本，每个 3 个查询，每个查询是一个 4 维向量 |
| K | `(2, 5, 4)` | 2 个样本，每个 5 个键，每个键是一个 4 维向量 |
| V | `(2, 5, 2)` | 2 个样本，每个 5 个值，每个值是一个 2 维向量 |
| 分数 | `(2, 3, 5)` | 2 个样本，3 个查询各对 5 个键的分数，共 15 个数字 |
| 权重 | `(2, 3, 5)` | 同上，但每一行求和为 1 |
| 输出 | `(2, 3, 2)` | 2 个样本，3 个查询各得到一个 2 维向量 |

**看最后一行**。输出的最后一维是 `v = 2`，不是 `d = 4`。

原因是输出 = 值的加权平均。5 个值每个 2 维，加权平均还是 2 维。
查询的维数 `d` 只在第一步算分数时用过，之后就不再出现。

### 2.3 三个步骤

1. 用查询与每个键算一个**分数**：$e_i = a(\boldsymbol{q}, \boldsymbol{k}_i)$。
2. 分数过 softmax 得到**权重**：$\alpha_i$。代码写 `torch.softmax(scores, dim=-1)`。
3. 用权重对值加权求和：$\boldsymbol{c} = \sum_i \alpha_i \boldsymbol{v}_i$。

这就是注意力的全部。后面讲的评分函数不同、掩蔽方式不同，三步不变。

![注意力的三步数据流：查询 Q 与键 K 打分得到 (batch, n_q, n_k) 的分数矩阵，沿键那一维做 softmax 得到权重，再用权重对各位置的 V 加权求和得到 (batch, n_q, v) 的输出](figs/b23-attention-flow.png)

**每一步的形状**（带上批量维）：

| 步 | 输入 | 输出 | 做什么 |
|---|---|---|---|
| 1 | Q `(batch, n_q, d)`、K `(batch, n_k, d)` | `(batch, n_q, n_k)` | 每个查询与每个键算一个分数 |
| 2 | `(batch, n_q, n_k)` | 同形状 | 沿**最后一维**（键）做 softmax，每行和为 1 |
| 3 | 权重 `(batch, n_q, n_k)`、V `(batch, n_k, v)` | `(batch, n_q, v)` | 每个查询对所有位置的值加权求和 |

**第 2 步为什么沿最后一维**。最后一维是键。一个查询要给出它分配到各个键上的权重，
这些权重加起来等于 1。所以归一化发生在键这一维，每个查询独立。

查错的第一件事是看 softmax 的 `dim` 写的是不是 `-1`。写成别的维就是按列归一化，
权重不再是「一个查询对各个键的分配」。

**分数矩阵的形状值得记住**：`(batch, n_q, n_k)`。行是查询，列是键。
一张图看懂：查询有 3 个、键有 4 个，矩阵就是 3 行 4 列。

### 2.4 键与值常是同一个东西

上面的 seq2seq 例子里，键与值都是编码器的隐藏状态。

**这不是必须的**。Transformer 的自注意力里，键与值来自不同的投影。
它们的角色不同：

- 键只用来与查询比对，算分数。
- 值是实际被平均的内容。

分开是为了让模型能独立控制「用什么来匹配」与「取回什么信息」。

## 3 Nadaraya-Watson 核回归

这是注意力最小的例子。没有神经网络，纯加权平均，但结构完整。

### 3.1 非参数的版本

给定训练数据 $(\boldsymbol{x}_i, y_i)$，对新的 $\boldsymbol{x}$：

$$f(\boldsymbol{x}) = \sum_{i=1}^{n}
\frac{\exp\left(-\frac{1}{2}(x - x_i)^2\right)}
{\sum_j \exp\left(-\frac{1}{2}(x - x_j)^2\right)} y_i$$

对照 2.2 的三步看：

| 注意力的概念 | 在这里是什么 |
|---|---|
| 查询 $\boldsymbol{q}$ | $x$，要预测的位置 |
| 键 $\boldsymbol{k}_i$ | $x_i$，训练数据的位置 |
| 值 $\boldsymbol{v}_i$ | $y_i$，训练数据的标签 |
| 评分函数 | $-\frac{1}{2}(q - k)^2$，负的平方距离 |

**读法**：离 $x$ 近的训练点权重大，远处的权重小。加权平均得到预测。

**一个数值例子**。训练数据三点：$(0, 0)$、$(1, 10)$、$(2, 20)$。预测 $x = 1$。

- 距离平方：$(1-0)^2 = 1$、$(1-1)^2 = 0$、$(1-2)^2 = 1$。
- 分数：$-0.5$、$0$、$-0.5$。
- 权重（softmax 后）：$0.274$、$0.452$、$0.274$。
- 预测：$0.274\times0 + 0.452\times10 + 0.274\times20 = 10.0$。

正好是中间那个点的值。因为查询与它重合。

### 3.2 参数化的版本

给距离乘一个可学习的参数 $w$：

$$f(\boldsymbol{x}) = \sum_i
\text{softmax}\left(-\frac{1}{2}((x - x_i)w)^2\right) y_i$$

$w$ 控制「有多关注附近」：

- $w$ 大：曲线更尖锐，只看很近的点。
- $w$ 小：更平滑。
- $w = 0$：完全均匀，退化成所有 $y_i$ 的平均。

上例中取 $w = 10$，权重变成 $0$、$1$、$0$，预测恰好等于 10。
取 $w = 0$，权重各 $1/3$，预测是 $10$。这个例子太巧，看不出差别。
换个查询点 $x = 0.5$ 就能看出：$w$ 大时主要看前两点，$w$ 小时三点都算。

**训练**：用平方损失拟合 $y$，梯度下降学 $w$。

### 3.3 这个例子的价值

它把注意力拆成三个可以分开想的部分：

1. **打分**：$a(q,k)$ 怎么算。
2. **归一化**：softmax。
3. **加权平均**：$\sum \alpha_i v_i$。

后面所有的注意力都是这个结构。区别只在打分函数、是否并行、叠加几层。

## 4 掩蔽 softmax

### 4.1 为什么需要

批量里序列长度不同。短的序列要补到最长，叫 **padding**。

padding 的位置不是真实内容，不该参与注意力。

**做法**：把无效位置的分数设成很大的负数，softmax 之后它们的权重接近 0。

**具体例子**。一个批量两条序列，有效长度分别是 2 与 3。补齐到 3 之后：

```
样本 0：真 真 补
样本 1：真 真 真
```

样本 0 的第 3 个位置要掩蔽。

![掩蔽的四个阶段：原始分数矩阵 3 行 4 列，掩码把第 0 行第 4 列标成 True，填 -1e6 之后那个位置变成极小的负数，softmax 之后它的权重是 0.00，每行仍然求和为 1](figs/b23-mask-matrix.png)

图里的数字是真实算出来的。`valid_lens = [3, 4, 4]`，第 0 个查询的第 4 个键是 padding。
softmax 之后那个位置的权重是 0.00，其余三个重新归一化，加起来仍然是 1。

### 4.2 `valid_lens` 是什么

先说这个参数本身，前面几节一直没定义它。

**`valid_lens` 是「每个样本有几个真实位置」**。形状 `(batch,)` 的整型张量，
第 $i$ 个元素是样本 $i$ 的有效长度。

接 4.1 的例子：

```
样本 0：真 真 补
样本 1：真 真 真
```

对应的 `valid_lens` 是 `[2, 3]`：

| 样本 | `valid_lens[i]` | 含义 |
|---|---|---|
| 0 | 2 | 前 2 个位置是真的，第 3 个是 padding |
| 1 | 3 | 全部 3 个都是真的 |

**它从哪来**：调用方传进来。通常是 padding 之前的真实长度。
在机器翻译里，就是每个源语句子有几个词。

**它的作用**：告诉掩蔽函数「从哪里开始是 padding」。
`valid_lens[i] = k` 意思是第 $k$ 位之后（下标 $\ge k$）全是填充。

这个量的用法如下：

```python
valid_lens = torch.tensor([2, 3])
mask = torch.arange(3)[None, :] >= valid_lens[:, None]
```

`mask` 是：

```
tensor([[False, False,  True],
        [False, False, False]])
```

第 0 行第 3 列是 `True`——样本 0 的第 3 个位置要掩蔽。第 1 行全 `False`。

`mask` 的真假是「这个位置要不要掩」。`True` 表示要盖掉。

### 4.3 为什么 `valid_lens` 有两种形状

除了 `None`，`valid_lens` 还能是 `(batch,)` 或 `(batch, n)`。区别在**有多少个查询**。

**查询**（query）是注意力里主动去"看"的那一方。形状 `(batch, n_q, d)`，
`n_q` 是查询个数。

| `valid_lens` 形状 | 查询个数 | 典型场景 |
|---|---|---|
| `None` | 任意 | 所有位置都有效，不用掩蔽 |
| `(batch,)` | 每个样本只有 1 个长度，所有查询共用 | 解码器只有 1 步时；或编码器自注意力 |
| `(batch, n)` | 每个查询各有一个长度 | 解码器有多个查询，每个查询看到的有效长度不同 |

`(batch,)` 为什么要「扩展」成 `(batch * n,)`：因为张量拍平之后每个查询变成独立的一行，
每行都要有自己的长度。一个样本有 $n$ 个查询，它的长度就要重复 $n$ 次。

### 4.4 三个 torch 函数

实现步骤里用到三个 API，先用具体数字看清它们做什么。

#### `torch.repeat_interleave`

把每个元素重复若干次。

```python
torch.repeat_interleave(torch.tensor([2, 3]), 2)
# tensor([2, 2, 3, 3])
```

第二个参数是「每个重复几次」。`[2, 3]` 每个重复 2 次，得到 `[2, 2, 3, 3]`。

名字的由来：`repeat` 是重复，`interleave` 是「交错」。
它不是 `[2, 3, 2, 3]`（那是 `repeat`），而是每个元素连着重复。

#### `reshape(-1, m)`

`-1` 表示「这一维自己算」。

```python
X = torch.arange(24).reshape(2, 3, 4)     # (2, 3, 4)
X.reshape(-1, 4).shape                     # (6, 4)
```

总元素 24，另一维是 4，所以 `-1` 那维是 24 / 4 = 6。

用在掩蔽里：`(batch, n, m)` 拍平成 `(batch * n, m)`，每个查询一行。

#### `masked_fill`

按布尔掩码填值。

```python
t = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
m = torch.tensor([[False, False, True, True]])
t.masked_fill(m, -1e6)
# tensor([[1.0, 2.0, -1000000.0, -1000000.0]])
```

**语义**：`mask` 里是 `True` 的位置填成第二个参数，`False` 的位置原样保留。

方向别搞反。`True` 是**要盖掉的**，不是要保留的。

#### `torch.softmax(x, dim=-1)`

沿指定维归一化。`dim=-1` 是最后一维。

```python
s = torch.tensor([[1.0, 1.0, -1e6, -1e6]])
torch.softmax(s, dim=-1)
# tensor([[0.5, 0.5, 0.0, 0.0]])
```

前两个是 1，后两个是 -1e6。`exp(-1e6)` 下溢成 0，所以权重只落在前两位，各占 0.5。

### 4.5 实现步骤

现在能把五步写成具体的代码了。

1. **把 `(batch,)` 的长度扩展成 `(batch * n,)`**。
   用 `torch.repeat_interleave(valid_lens, n)`。
   若 `valid_lens` 已经是 `(batch, n)`，先 `reshape(-1)` 拍平。

2. **把 `X` 拍平成 `(batch * n, m)`**。用 `X.reshape(-1, X.shape[-1])`。

3. **构造布尔掩码并填值**。
   下标大于等于 `valid_lens` 的位置要盖掉：

   ```python
   mask = torch.arange(m, device=X.device)[None, :] >= valid_lens[:, None]
   X = X.masked_fill(mask, -1e6)
   ```

   第一行 `torch.arange(m)` 造出 `[0, 1, ..., m-1]`，加 `[None, :]` 变成
   `(1, m)`。`valid_lens[:, None]` 变成 `(batch*n, 1)`。两者广播成 `(batch*n, m)` 的布尔张量。

4. **过 softmax**：`torch.softmax(X, dim=-1)`。

5. **变回原形状**：`X.reshape(batch, n, m)`。

**为什么拍平**。`masked_fill` 要求掩码与张量同形状。不拍平要构造三维掩码，
广播规则更容易错。拍平后每个查询是独立的一行，逐行掩蔽，逻辑简单。

### 4.6 为什么不用 `-inf`

`-inf` 参与 `exp` 得到 0，前向没问题。

问题在反向。`exp(-inf)` 的梯度是 `0 * inf`，结果是 `nan`。

用有限的 `-1e6`：softmax 输出仍是 0，梯度也是 0，不会出现 `nan`。

**这个区别在训练时才会暴露**。只跑前向看不出问题。

## 5 加性注意力

两种打分函数放在一起看：

![两种注意力打分函数的对照：左边加性注意力用两个投影把 q 与 k 映射到同一隐藏维 h，逐元素相加后过 tanh，再用一个向量压成标量分数；右边缩放点积直接取内积再除以 sqrt(d)，没有额外参数](figs/b23-additive-vs-dot.png)

左半边的每一步都可能要调参数，右半边一步参数都没有。下面分别展开。

### 5.1 公式

$$a(\boldsymbol{q}, \boldsymbol{k}) = \boldsymbol{w}_v^\top
\tanh(\boldsymbol{W}_q\boldsymbol{q} + \boldsymbol{W}_k\boldsymbol{k})$$

参数：

- $\boldsymbol{W}_q \in \mathbb{R}^{h \times q}$：查询的投影。
- $\boldsymbol{W}_k \in \mathbb{R}^{h \times k}$：键的投影。
- $\boldsymbol{w}_v \in \mathbb{R}^{h}$：把隐藏维压成一个分数。

**为什么叫加性**：$\boldsymbol{W}_q\boldsymbol{q}$ 与 $\boldsymbol{W}_k\boldsymbol{k}$ 是
**相加**的，再过 tanh 与一个线性层。

### 5.2 适用场景

查询与键的长度不同（$q \neq k$）时用这个。

两个投影把它们映射到同一个隐藏维 $h$，之后才能相加。

### 5.3 形状与广播

设批量 $b$、查询数 $n_q$、键数 $n_k$、隐藏维 $h$：

| 量 | 形状 |
|---|---|
| 查询 | `(b, n_q, q)` |
| 键 | `(b, n_k, k)` |
| 投影后的查询 | `(b, n_q, h)` |
| 投影后的键 | `(b, n_k, h)` |
| 分数 | `(b, n_q, n_k)` |
| 权重 | `(b, n_q, n_k)` |
| 输出 | `(b, n_q, v)` |

**广播怎么做**：两个投影后的张量形状不同，不能直接相加。

- 查询的 `(b, n_q, h)` 要在中间插一维，变成 `(b, n_q, 1, h)`。
- 键的 `(b, n_k, h)` 要在前面插一维，变成 `(b, 1, n_k, h)`。
- 相加得到 `(b, n_q, n_k, h)`，每个查询与每个键都配上了。

代码里用 `q.unsqueeze(2) + k.unsqueeze(1)`。`unsqueeze(dim)` 在指定位置插入一维。

三个投影都用 `nn.Linear(in, out, bias=False)`，再过 `torch.tanh(x)`。

#### 为什么不加偏置

写全一点，加性注意力的分数是：

$$a(\boldsymbol{q}, \boldsymbol{k}) = \boldsymbol{w}_v^\top
\tanh(\boldsymbol{W}_q\boldsymbol{q} + \boldsymbol{W}_k\boldsymbol{k})$$

如果两个投影都加偏置：

$$\boldsymbol{w}_v^\top
\tanh(\boldsymbol{W}_q\boldsymbol{q} + \boldsymbol{b}_q
+ \boldsymbol{W}_k\boldsymbol{k} + \boldsymbol{b}_k)$$

两个偏置加起来是一个常数向量 $\boldsymbol{b}_q + \boldsymbol{b}_k$。
但 `tanh` 是非线性的，这个常数**不能**像线性层那样被后面的 $\boldsymbol{w}_v$ 吸收掉。

**所以加 bias 不是错的，只是多两个可训练参数**。书上的 `AdditiveAttention`
用 `use_bias=False`，理由是省参数。注意力的表达能力主要来自 `tanh` 与两个投影，
偏置的贡献很小。

**结论**：跟着题面写 `bias=False`。想加也行，断言照样过，只是参数多两个。

**一个手算的例子**。隐藏维 $h = 2$，一个查询对一个键，投影之后：

```
q_proj = [0.5, -0.2]
k_proj = [0.3,  0.4]
```

两步：

1. 相加得 `[0.8, 0.2]`，过 tanh 得 `[0.664, 0.197]`。
2. 与 $\boldsymbol{w}_v^\top = [1.0, -0.5]$ 做内积：`0.664 × 1.0 + 0.197 × (-0.5) = 0.565`。

这 `0.565` 就是那个查询对那个键的分数。多个查询与多个键时，每个组合都算一遍，
拼成 `(n_q, n_k)` 的矩阵。

## 6 缩放点积注意力

### 6.1 公式

$$a(\boldsymbol{q}, \boldsymbol{k}) = \frac{\boldsymbol{q}^\top \boldsymbol{k}}{\sqrt{d}}$$

适用场景：查询与键的长度相同，都是 $d$。

**没有额外参数**。分数直接由内积给出。

### 6.2 为什么除以 sqrt(d)

假设 $\boldsymbol{q}$ 与 $\boldsymbol{k}$ 的元素独立、零均值、单位方差。
先算点积的方差。

$$\text{Var}\left(\sum_{i=1}^{d} q_i k_i\right) = \sum_{i=1}^{d} \text{Var}(q_i k_i) = d$$

**方差是 $d$**。$d = 64$ 时点积的标准差是 8，$d = 512$ 时是 22.6。

分数范围大，softmax 会变得极端（接近 one-hot）。
权重集中在一个位置，梯度接近 0，训练不动。

除以 $\sqrt{d}$ 把方差压回 1。

### 6.3 矢量化形式

批量 $b$、$n$ 个查询、$m$ 个键值对：

$$\text{softmax}\left(\frac{\boldsymbol{Q}\boldsymbol{K}^\top}{\sqrt{d}}\right)\boldsymbol{V}$$

**批量维在最前面**。`torch.bmm` 要求三维输入：

```python
scores = torch.bmm(Q, K.transpose(1, 2)) / math.sqrt(d)
weights = torch.softmax(scores, dim=-1)
out = torch.bmm(weights, V)
```

`K.transpose(1, 2)` 交换第 1、2 维，把 `(b, m, d)` 变成 `(b, d, m)`。

形状逐步：

| 量 | 形状 |
|---|---|
| `Q` | `(b, n, d)` |
| `K` | `(b, m, d)` |
| `K.transpose(1, 2)` | `(b, d, m)` |
| `Q K^T` | `(b, n, m)` |
| softmax 之后 | `(b, n, m)` |
| `V` | `(b, m, v)` |
| 输出 | `(b, n, v)` |

**`bmm` 与 `matmul` 的区别**：`bmm` 只吃三维，前两维不广播；`matmul` 支持广播。
这里批量维相同，用哪个都行。`bmm` 更明确。

**softmax 的维度不能搞错**。要在键那一维（最后一维）归一化，表示
「这个查询对所有键的权重和为 1」。写成 `dim=1` 就变成按查询归一化，语义完全不同。

**与第 5 节的对照**：加性注意力要先算 `(b, n_q, n_k, h)` 的四维中间张量，
点积注意力只有 `(b, n, m)` 三维。参数也从三个降到一个都不需要。

## 7 Bahdanau 注意力

### 7.1 每步重算背景变量

把上面的机制接进 B22 的 seq2seq。

先定两个字母。$T$ 是**源语言有几个词**，也就是编码器输出几个时间步。
$h$ 是**隐藏状态的维数**，与第 3 节同一个意思。

$$\boldsymbol{c}_{t'} = \sum_{t=1}^{T} \alpha_{t't}\boldsymbol{h}_t$$

$$\alpha_{t't} = \text{softmax}_t\left(a(\boldsymbol{s}_{t'-1}, \boldsymbol{h}_t)\right)$$

**关键**：$t'$ 变了，$\boldsymbol{c}$ 就变。这是与 B22 的差别。

**形状**。解码器在第 $t'$ 步做一次注意力：

| 量 | 形状 | 说明 |
|---|---|---|
| 编码器输出 $\boldsymbol{H}$ | `(batch, T, h)` | 所有时间步，要保留下来 |
| 解码器上一步状态 $\boldsymbol{s}_{t'-1}$ | `(batch, h)` | 一个查询 |
| 当成查询用 | `(batch, 1, h)` | 加一维，只有 1 个查询 |
| 分数 | `(batch, 1, T)` | 这个查询对 $T$ 个位置的分数 |
| 权重 | `(batch, 1, T)` | 沿 $T$ 归一化 |
| 背景变量 $\boldsymbol{c}_{t'}$ | `(batch, 1, h)` | 加权求和之后 |

**查询数为什么是 1**：解码器一次只生成一个词。把 `(batch, h)` 加一维变成
`(batch, 1, h)` 就能直接套第 6 节的批量形式。

**$\boldsymbol{c}_{t'}$ 的 `(batch, 1, h)` 怎么用**：`squeeze(1)` 去掉中间那维，
与 $\boldsymbol{s}_{t'-1}$ 拼起来喂给 GRU。

### 7.2 解码器的 GRU 也要改

B22 的解码器：$\boldsymbol{s}_{t'} = g(y_{t'-1}, \boldsymbol{s}_{t'-1})$。

加了注意力之后：$\boldsymbol{s}_{t'} = g(y_{t'-1}, \boldsymbol{s}_{t'-1}, \boldsymbol{c}_{t'})$。

具体到 GRU 的三个门，每一项都多一个 $\boldsymbol{W}_{c*}\boldsymbol{c}_{t'}$：

$$\boldsymbol{r}_{t'} = \sigma(\boldsymbol{W}_{yr}\boldsymbol{y}_{t'-1}
+ \boldsymbol{W}_{sr}\boldsymbol{s}_{t'-1} + \boldsymbol{W}_{cr}\boldsymbol{c}_{t'} + \boldsymbol{b}_r)$$

$$\boldsymbol{z}_{t'} = \sigma(\boldsymbol{W}_{yz}\boldsymbol{y}_{t'-1}
+ \boldsymbol{W}_{sz}\boldsymbol{s}_{t'-1} + \boldsymbol{W}_{cz}\boldsymbol{c}_{t'} + \boldsymbol{b}_z)$$

$$\tilde{\boldsymbol{s}}_{t'} = \tanh(\boldsymbol{W}_{ys}\boldsymbol{y}_{t'-1}
+ \boldsymbol{W}_{ss}(\boldsymbol{s}_{t'-1}\odot\boldsymbol{r}_{t'})
+ \boldsymbol{W}_{cs}\boldsymbol{c}_{t'} + \boldsymbol{b}_s)$$

所以在有注意力的解码器里，GRU 的每个门都多一组权重。

### 7.3 与 B22 的对比

| | B22 seq2seq | B22 加 Bahdanau |
|---|---|---|
| 编码器返回 | 只返回 $\boldsymbol{h}_T$ | 返回**所有** $\boldsymbol{h}_t$ |
| 解码器初始状态 | 直接用 $\boldsymbol{h}_T$ | $\boldsymbol{h}_T$ 只作初始，之后每步重算 $\boldsymbol{c}_{t'}$ |
| 长输入 | 丢失信息 | 每个位置都能被回头看 |
| 计算量 | 小 | 大（每步要跟整个输入算一次注意力）|

**代价**：计算量与内存都变大。长序列上的效果提升明显，所以值得。

## 8 实现会踩的坑

| 坑 | 症状 | 原因 |
|---|---|---|
| 掩蔽用了 `-inf` | 梯度出现 `nan` | `0 * inf`（4.4）|
| 掩蔽的位置没设成负的大数 | padding 参与注意力 | 4.1 |
| 加性注意力没做广播 | 形状不匹配 | 查询与键要在不同维度扩展（5.3）|
| 点积注意力忘了除以 $\sqrt{d}$ | 训练不稳 | $d$ 大时 softmax 过尖（6.2）|
| softmax 的维度搞错 | 权重在错误维度归一化 | 最后一维是键（6.3）|
| 注意力用编码器最后一步当键 | 只有一步，没意义 | 键要用**所有**编码器状态（7.1）|
| 解码器忘了把 $\boldsymbol{c}_{t'}$ 送进 GRU | 效果与 B22 相同 | 每个门都要加 $\boldsymbol{W}_{c*}\boldsymbol{c}_{t'}$（7.2）|

## 命令速查

| 命令 | 作用 | 讲义哪一节 |
|---|---|---|
| `torch.softmax(x, dim=-1)` | 归一化 | 2.2 |
| `torch.bmm(Q, K.transpose(1, 2))` | 批量矩阵乘，算所有分数 | 6.3 |
| `torch.repeat_interleave(t, n)` | 把长度扩展成逐 query 一份 | 4.3 |
| `X.masked_fill(mask, -1e6)` | 掩蔽 | 4.3 |
| `q.unsqueeze(2)` | 插入一维以便广播 | 5.3 |
| `nn.Linear(in, out, bias=False)` | 打分函数里的投影 | 5.1 |
| `torch.tanh(x)` | 加性注意力的激活 | 5.1 |

## 自测题

1. 写出 B22 的背景变量公式，说明它的瓶颈，并指出注意力怎么绕过它。
2. 分别写出查询、键、值在 seq2seq 里对应的东西。
3. 写出注意力的三个步骤。
4. 说明键与值可以是不同的东西，并解释为什么要把它们分开。
5. 写出 Nadaraya-Watson 的预测公式，指出打分函数是什么。
6. 说明掩蔽 softmax 的作用，并说明为什么不能用 `-inf`。
7. 写出加性注意力的打分函数与适用场景。
8. 写出缩放点积注意力的打分函数，说明除以 $\sqrt{d}$ 的理由。
9. 写出 Bahdanau 注意力的背景变量公式，说明它与 B22 的差别。
10. 说明 Bahdanau 解码器的 GRU 与 B22 的差在哪。

## 答案（做完再看）

**1.** B22 的 $\boldsymbol{c} = \boldsymbol{h}_T$ 是定长向量，长输入会丢信息。
注意力改成每一步重新看一遍所有 $\boldsymbol{h}_t$，按相关度加权取平均：
$\boldsymbol{c}_{t'} = \sum_t \alpha_{t't}\boldsymbol{h}_t$。

**2.** 查询是解码器当前步的隐藏状态。键与值都是编码器各步的隐藏状态。

**3.** 用查询与每个键算分数；分数过 softmax 得权重；用权重对值加权求和。

**4.** 键只用来与查询比对，值是实际被平均的内容。
分开是为了让模型能独立控制「用什么匹配」与「取回什么」。

**5.** $f(x) = \sum_i \text{softmax}\left(-\frac{1}{2}(x-x_i)^2\right) y_i$。
打分函数是负的平方距离。

**6.** 把 padding 位置的分数设成负的大数，让它们的权重接近 0。

不能用 `-inf`：反向传播时 `exp(-inf)` 的梯度是 `0 * inf`，得到 `nan`。

**7.** $a(\boldsymbol{q},\boldsymbol{k}) = \boldsymbol{w}_v^\top\tanh(
\boldsymbol{W}_q\boldsymbol{q} + \boldsymbol{W}_k\boldsymbol{k})$。
适用于查询与键长度不等的时候。

**8.** $a(\boldsymbol{q},\boldsymbol{k}) = \boldsymbol{q}^\top\boldsymbol{k}/\sqrt{d}$。

点积的方差是 $d$。$d$ 大时分数范围大，softmax 过尖，梯度接近 0。
除以 $\sqrt{d}$ 把方差压回 1。

**9.** $\boldsymbol{c}_{t'} = \sum_t \alpha_{t't}\boldsymbol{h}_t$，
$\alpha_{t't} = \text{softmax}_t(a(\boldsymbol{s}_{t'-1},\boldsymbol{h}_t))$。

与 B22 的差别：$t'$ 变了背景变量就变，不再是固定的 $\boldsymbol{h}_T$。

**10.** B22 的 GRU 只看 $y_{t'-1}$ 与 $\boldsymbol{s}_{t'-1}$。
加了注意力之后每个门多一项 $\boldsymbol{W}_{c*}\boldsymbol{c}_{t'}$，
GRU 的每个门都多一组权重。

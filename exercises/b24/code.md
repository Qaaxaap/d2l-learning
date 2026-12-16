# B24 代码题

把你的实现写在 `work/b24/b24.py` 里。函数名、类名、签名与属性名必须和下面一致。

验收：`just check b24` 或 `python3 tools/check_b24.py work/b24/b24.py`。断言全过，并且我读过代码之后，这一章才算过。

T5 是改错题，不往 `work/b24/b24.py` 里加这些类；把三处问题与改法写给我。断言脚本只验 T1–T4。

---

## 需要的导入

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
```

签名里的 `torch.Tensor | None` 表示该参数可以是张量或 `None`。`int | tuple[int, ...]` 表示整数或整数元组。

## 断言按名字读的属性

断言脚本会从你的对象上按名字取下面这些属性。改名会报 `AttributeError`。

| 题 | 必须有的属性 | 要求 |
|---|---|---|
| T2 | `num_heads` | `int`，等于构造时传入的 `num_heads` |
| T2 | `w_q` | `nn.Linear(query_size, num_hiddens, bias=bias)` |
| T2 | `w_k` | `nn.Linear(key_size, num_hiddens, bias=bias)` |
| T2 | `w_v` | `nn.Linear(value_size, num_hiddens, bias=bias)` |
| T2 | `w_o` | `nn.Linear(num_hiddens, num_hiddens, bias=bias)` |
| T3 | `P` | buffer，形状 `(1, max_len, num_hiddens)`，float32；不是 `nn.Parameter` |
| T3 | `dropout` | `nn.Dropout`，丢弃概率为传入值 |
| T4 AddNorm | `dropout` | `nn.Dropout`，丢弃概率为传入值 |
| T4 AddNorm | `ln` | `nn.LayerNorm(normalized_shape)` |
| T4 PositionWiseFFN | `dense1` | `nn.Linear(ffn_num_input, ffn_num_hiddens)` |
| T4 PositionWiseFFN | `relu` | `nn.ReLU()` |
| T4 PositionWiseFFN | `dense2` | `nn.Linear(ffn_num_hiddens, ffn_num_outputs)` |
| T4 EncoderBlock | `attention` | `MultiHeadAttention` |
| T4 EncoderBlock | `addnorm1` | `AddNorm` |
| T4 EncoderBlock | `ffn` | `PositionWiseFFN` |
| T4 EncoderBlock | `addnorm2` | `AddNorm` |

教材 `MultiHeadAttention` 的代码用 `self.W_q`、`self.W_k`、`self.W_v`、`self.W_o`；本课程题面按 PEP 8（Python 命名约定）统一用小写 `w_q`、`w_k`、`w_v`、`w_o`，断言按小写读。两者是同一组投影，照书读时不要抄成大写。`P` 与 `ln` 是固定的两个名字，照写。

T2 的 dropout 概率存成浮点属性，名字任意，断言不按名字读它；不要存成 `nn.Dropout` 模块（SDPA 的 `dropout_p` 只接受浮点数）。前向必须按训练/推理模式决定传不传它。

---

## T1 拆头与合并

```python
def transpose_qkv(X: torch.Tensor, num_heads: int) -> torch.Tensor:
    """(batch, n, p) -> (batch * num_heads, n, p // num_heads)。"""


def transpose_output(X: torch.Tensor, num_heads: int) -> torch.Tensor:
    """(batch * num_heads, n, d_head) -> (batch, n, num_heads * d_head)。"""
```

### 输入

| 参数 | 类型与形状 | 含义 |
|---|---|---|
| `X`（`transpose_qkv`） | `(batch, n, p)` 的浮点张量 | 投影后的查询、键或值；`n` 是查询数或键值对数，`p` 是特征维 |
| `X`（`transpose_output`） | `(batch * num_heads, n, d_head)` 的浮点张量 | 各头注意力输出按行叠在一起的结果 |
| `num_heads` | `int` | 头数 `h`，必须是正整数；为 0 或负数时抛 `ValueError`；`p` 必须能被 `h` 整除 |

### 输出

| 函数 | 形状 | 行/列的含义 |
|---|---|---|
| `transpose_qkv` | `(batch * num_heads, n, p // num_heads)` | 第 `b * num_heads + i` 行是 `X[b, :, i * d_head : (i + 1) * d_head]`，`d_head = p // num_heads` |
| `transpose_output` | `(batch, n, num_heads * d_head)` | 第 `b` 个样本的第 `i` 段（列 `i*d_head:(i+1)*d_head`）来自输入的第 `b * num_heads + i` 行 |

行顺序是先 batch 后 head：`(b0h0, b0h1, ..., b1h0, b1h1, ...)`。

### 算法

`transpose_qkv`：

1. 把最后一维 `p` 拆成 `(num_heads, d_head)`：`reshape` 成 `(batch, n, num_heads, d_head)`。
2. 把 head 维挪到 batch 维旁边：`permute` 成 `(batch, num_heads, n, d_head)`。
3. 把前两维并成一维：`reshape` 成 `(batch * num_heads, n, d_head)`。

`transpose_output`：

1. 把第 0 维拆成 `(batch, num_heads)`：`reshape` 成 `(batch, num_heads, n, d_head)`。
2. 把 head 维挪回最后一维：`permute` 成 `(batch, n, num_heads, d_head)`。
3. 把最后两维并成一维：`reshape` 成 `(batch, n, num_heads * d_head)`。

直接 `reshape` 不 `permute` 会得到同样的形状，但每一行混进不同的头或时间步；讲义 3.2 节有编号例子。

### 检查

| 检查 | 期望 |
|---|---|
| `transpose_qkv(arange(24).reshape(2,3,4), 2)` | 行依次是 `[[0,1],[4,5],[8,9]]`、`[[2,3],[6,7],[10,11]]`、`[[12,13],[16,17],[20,21]]`、`[[14,15],[18,19],[22,23]]` |
| `transpose_output(transpose_qkv(X, h), h)` | 与 `X` 相等 |
| `transpose_qkv(transpose_output(Y, h), h)` | 与 `Y` 相等（`Y` 的 batch 维与 `h` 对齐时） |
| 任意 `n`（如 5）与头数（如 3、4） | 形状与逐行内容符合上面的行/列规则 |
| `p % num_heads != 0` 或 `X.shape[0] % num_heads != 0` | 抛 `ValueError` |
| `num_heads` 为 0 或负数 | 抛 `ValueError` |

---

## T2 多头注意力

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, key_size: int, query_size: int, value_size: int,
                 num_hiddens: int, num_heads: int, dropout: float,
                 bias: bool = False) -> None:
        ...

    def forward(self, queries: torch.Tensor, keys: torch.Tensor,
                values: torch.Tensor,
                valid_lens: torch.Tensor | None = None) -> torch.Tensor:
        ...
```

### 输入

| 参数 | 类型与形状 | 含义 |
|---|---|---|
| `queries` | `(batch, n_q, query_size)` 的浮点张量 | `n_q` 个查询，每个 `query_size` 维 |
| `keys` | `(batch, n_k, key_size)` 的浮点张量 | `n_k` 个键；`n_k` 可以与 `n_q` 不同 |
| `values` | `(batch, n_k, value_size)` 的浮点张量 | `n_k` 个值，与 `keys` 一一对应 |
| `valid_lens` | `None` / `(batch,)` / `(batch, n_q)` 的整型张量 | 每个样本（或每个查询）能看到前多少个键；取值在 `[1, n_k]`，位置下标小于该长度的键有效 |
| `key_size`、`query_size`、`value_size` | `int` | 三个输入特征维，可以互不相同 |
| `num_hiddens` | `int` | 投影后的特征维 `p`；要能被 `num_heads` 整除，否则抛 `ValueError` |
| `num_heads` | `int` | 头数 `h`，正整数；为 0 或负数时抛 `ValueError` |
| `dropout` | `float` | 注意力权重的丢弃概率，取值 `[0, 1]`；传给 SDPA 的 `dropout_p` |
| `bias` | `bool` | 四个 `nn.Linear` 是否带偏置，默认 `False` |

### 输出

返回 `(batch, n_q, num_hiddens)` 的浮点张量，第 `(b, t)` 个位置是第 `b` 个样本第 `t` 个查询的多头注意力结果。只返回输出，不返回注意力权重。

### 算法

1. 四个投影：`q = w_q(queries)`、`k = w_k(keys)`、`v = w_v(values)`，特征维都变成 `num_hiddens`；`w_o: nn.Linear(num_hiddens, num_hiddens, bias=bias)` 作用在合并后的输出上。
2. 用 T1 的 `transpose_qkv` 拆头：`q` 变成 `(batch*h, n_q, p/h)`，`k`、`v` 变成 `(batch*h, n_k, p/h)`。
3. 若 `valid_lens` 不是 `None`：用 `repeat_interleave(..., num_heads, dim=0)` 把样本的长度按头重复成 `(batch*h,)` 或 `(batch*h, n_q)`；再构造布尔掩码，`True` 表示该键有效，形状为 `(batch*h, 1, n_k)`（一维 `valid_lens`）或 `(batch*h, n_q, n_k)`（二维 `valid_lens`）。下标 `<` 有效长度的位置为 `True`。`valid_lens is None` 时不传掩码。
4. 一次调用 `F.scaled_dot_product_attention(q, k, v, attn_mask=..., dropout_p=...)`，得到 `(batch*h, n_q, p/h)`。一次前向只调用一次这个函数。`dropout_p` 在训练模式下等于 `dropout`，在 `eval()` 模式下等于 `0.0`。
5. 用 T1 的 `transpose_output` 合并：`(batch, n_q, p)`。
6. 返回 `w_o(合并后的输出)`，形状 `(batch, n_q, p)`。

### 检查

| 检查 | 期望 |
|---|---|
| 形状 | `(batch, n_q, num_hiddens)`；`n_q != n_k`、三个输入特征维互不相等时也成立 |
| 数值 | 与独立参考实现（按头拆成四维后手算 softmax）一致 |
| `valid_lens=None` | 所有键都参与 |
| `valid_lens` 一维 | 每个样本的所有查询共用该长度；`n_q=1` 也能跑 |
| `valid_lens` 二维 | 每个查询各有一个长度；一维行顺序要按 `repeat_interleave` 分给各头 |
| 改动被掩蔽位置的键/值 | 相应查询的输出不变；掩码方向反了会变 |
| 因果掩码 `dec_valid_lens = arange(1, n+1).repeat(batch, 1)` | 改动位置 `t+1` 之后的输入，位置 `0..t` 的输出不变 |
| 单次 SDPA 调用 | 一次前向只调用一次 `F.scaled_dot_product_attention` |
| `dropout` 训练/推理 | `eval()` 两次前向相同；`train()` 且 `dropout=0.5` 两次不同；`dropout=0` 时训练也确定 |
| `dropout=1`、`bias=True`、`train()` | 注意力权重全丢，输出等于 `w_o` 的偏置 |
| `bias` 与参数量 | 默认 `bias=False`；`w_q` 权重 `(p, query_size)`，总参数量 `p*(query_size+key_size+value_size) + p*p`（不计偏置）；`bias=True` 时多 `4*p` |
| `num_hiddens % num_heads != 0` | 构造时抛 `ValueError` |
| `num_heads` 为 0 或负数 | 构造时抛 `ValueError` |

---

## T3 位置编码

```python
class PositionalEncoding(nn.Module):
    def __init__(self, num_hiddens: int, dropout: float,
                 max_len: int = 1000) -> None:
        ...

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        ...
```

### 输入

| 参数 | 类型与形状 | 含义 |
|---|---|---|
| `X` | `(batch, n, num_hiddens)` 的浮点张量 | 已经乘过嵌入缩放、准备加位置编码的表示；`n` 不能超过 `max_len` |
| `num_hiddens` | `int` | 特征维 `d`，取正偶数；为奇数时构造阶段抛 `ValueError`；`0::2` 与 `1::2` 的列数各为 `d/2` |
| `dropout` | `float` | 加完位置编码后的丢弃概率，取值 `[0, 1]` |
| `max_len` | `int` | 预先算好的最大位置数，默认 1000 |

### 输出

返回 `(batch, n, num_hiddens)` 的浮点张量：`X + P[:, :n, :]` 再经过 dropout。

`P` 是形状 `(1, max_len, num_hiddens)` 的 buffer；`P[0, i, 2j] = sin(i / 10000^(2j/d))`，`P[0, i, 2j+1] = cos(i / 10000^(2j/d))`，`i = 0..max_len-1`，`j = 0..d/2-1`。

### 算法

1. 位置列：形状 `(max_len, 1)`，内容是 `0..max_len-1`，dtype 为 `float32`。
2. 频率分母：形状 `(d/2,)`，第 `j` 项是 `10000^(2j/d)`，dtype 为 `float32`。
3. 位置列除以分母，广播成 `(max_len, d/2)`；第 `i` 行第 `j` 列是 `i / 10000^(2j/d)`。
4. `P` 形状 `(1, max_len, d)`：偶数列 `0::2` 放正弦，奇数列 `1::2` 放余弦；`d` 为偶数。
5. `P` 用 `register_buffer("P", P)` 存成 buffer；前向把 `X` 与 `P` 的前 `n` 行相加，再过 `self.dropout`（位置编码的相加与广播见讲义 7.4 节）。

### 检查

| 检查 | 期望 |
|---|---|
| `P` 的存放 | 在 `named_buffers()` 与 `state_dict()` 里；不在 `named_parameters()` 与 `parameters()` 里；`requires_grad is False`；`load_state_dict` 能读回 |
| `P` 的形状 | `(1, max_len, num_hiddens)`；`max_len` 默认 1000；`self.dropout` 是 `nn.Dropout` |
| 数值 | `d=4`、`max_len=10` 时前三个位置是 `[[0, 1, 0, 1], [0.841471, 0.540302, 0.010000, 0.999950], [0.909297, -0.416147, 0.019999, 0.999800]]`；`d=8` 的整张表与公式一致 |
| `eval()` 前向 | 等于 `X + P[:, :n, :]`；batch 维广播；同一输入在两个样本里输出相同 |
| `train()` 的 dropout | `dropout=0.5` 两次前向不同；`dropout=1.0` 输出全 0 |
| `eval()` 的 dropout | `dropout=1.0` 时输出仍等于 `X + P[:, :n, :]` |
| `n > max_len` | 抛异常（`RuntimeError` 或 `ValueError`）；`n == max_len` 正常 |
| `num_hiddens` 为奇数 | 构造时抛 `ValueError` |

---

## T4 AddNorm、PositionWiseFFN 与 EncoderBlock

### T4.1 AddNorm

```python
class AddNorm(nn.Module):
    def __init__(self, normalized_shape: int | tuple[int, ...],
                 dropout: float) -> None:
        ...

    def forward(self, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        ...
```

**输入**：`X` 与 `Y` 形状相同，都是 `(batch, n, num_hiddens)`（也可以是别的形状，只要最后若干维与 `normalized_shape` 匹配）。`X` 是残差支路的输入，`Y` 是子层输出。`normalized_shape` 原样传给 `nn.LayerNorm`；`dropout` 是丢弃概率。

**输出**：与 `X` 同形状，等于 `LayerNorm(Dropout(Y) + X)`。`Dropout` 只作用在 `Y` 上。

**算法**：先对 `Y` 过 `self.dropout`，加 `X`，再过 `self.ln`。

**检查**：

| 检查 | 期望 |
|---|---|
| 属性 | `self.dropout` 是 `nn.Dropout`；`self.ln` 是 `nn.LayerNorm(normalized_shape)` |
| `eval()` | 等于 `LayerNorm(Y + X)` |
| `train()` 且 `dropout=1.0` | `Dropout(Y)=0`，输出等于 `LayerNorm(X)` |
| `normalized_shape` 为 `6`、`(6,)` 或 `(3, 6)` | 原样传给 `nn.LayerNorm`，多维时也一致 |

### T4.2 PositionWiseFFN

```python
class PositionWiseFFN(nn.Module):
    def __init__(self, ffn_num_input: int, ffn_num_hiddens: int,
                 ffn_num_outputs: int) -> None:
        ...

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        ...
```

**输入**：`X` 形状 `(batch, n, ffn_num_input)`。

**输出**：形状 `(batch, n, ffn_num_outputs)`；每个位置的特征向量独立经过 `dense2(relu(dense1(x)))`，不同位置不混合。两层 `nn.Linear` 用默认设置（带偏置）。

**算法**：建 `dense1 = nn.Linear(ffn_num_input, ffn_num_hiddens)`、`relu = nn.ReLU()`、`dense2 = nn.Linear(ffn_num_hiddens, ffn_num_outputs)`；前向依次过 `dense1`、`relu`、`dense2`。

**检查**：

| 检查 | 期望 |
|---|---|
| 形状与属性 | `(2, 3, 4)` 输入、`(4, 8, 6)` 层时输出 `(2, 3, 6)`；三个属性类型与 `in/out_features` 符合要求 |
| 逐位置 | 同一个向量放在不同位置，输出相同；不同样本的同一位置也相同 |
| ReLU | 把 `dense1` 权重清零、偏置设为 `-1`，输出应等于 `dense2` 的偏置 |
| 与手算 | 等于 `dense2(relu(dense1(X)))` |

### T4.3 EncoderBlock

```python
class EncoderBlock(nn.Module):
    def __init__(self, num_hiddens: int, ffn_num_hiddens: int,
                 num_heads: int, dropout: float,
                 bias: bool = False) -> None:
        ...

    def forward(self, X: torch.Tensor,
                valid_lens: torch.Tensor | None = None) -> torch.Tensor:
        ...
```

**输入**：`X` 形状 `(batch, n, num_hiddens)`；`valid_lens` 为 `None`、`(batch,)` 或 `(batch, n)`，含义与 T2 相同。`num_hiddens` 是特征维 `p`，`ffn_num_hiddens` 是前馈隐藏维，`num_heads` 是头数；`bias` 传给自注意力的四个线性层。

**输出**：与 `X` 同形状 `(batch, n, num_hiddens)`。

**结构**：

| 属性 | 构造 |
|---|---|
| `attention` | `MultiHeadAttention(num_hiddens, num_hiddens, num_hiddens, num_hiddens, num_heads, dropout, bias=bias)` |
| `addnorm1` | `AddNorm(num_hiddens, dropout)` |
| `ffn` | `PositionWiseFFN(num_hiddens, ffn_num_hiddens, num_hiddens)` |
| `addnorm2` | `AddNorm(num_hiddens, dropout)` |

**算法**：

1. `Y = addnorm1(X, attention(X, X, X, valid_lens))`，即自注意力使用同一份 `X` 作查询、键、值。
2. 返回 `addnorm2(Y, ffn(Y))`。

**检查**：

| 检查 | 期望 |
|---|---|
| 属性类型 | `attention`、`addnorm1`、`ffn`、`addnorm2` 分别是上表四种类型 |
| 形状与不改输入 | 输出 `(batch, n, num_hiddens)`；`X` 不被原地修改；`valid_lens=None` 也能跑 |
| 与手工串联 | 等于 `addnorm2(y, ffn(y))`，其中 `y = addnorm1(X, attention(X,X,X,valid_lens))` |
| `valid_lens` 生效 | 把每个样本超出有效长度的位置改成大数，有效位置的输出不变 |

---

## T5 改错

下面这段想实现拆头、位置编码的存放与 AddNorm。它能跑，但有三处问题，每处都会让结果或行为不对。

契约：

- `transpose_qkv`：输入 `(batch, n, p)`，返回 `(batch * num_heads, n, p // num_heads)`；行顺序与 T1 相同；接上 `transpose_output` 应还原输入。
- `PositionalEncoding`：这里只演示 `P` 的存放，`P` 由调用方传入，构造公式与前向省略。`P` 要能用 `state_dict()` 保存、随模型搬设备；不是可训练参数。
- `AddNorm`：前向为 `LayerNorm(Dropout(Y) + X)`，`dropout` 只作用在 `Y` 上。

```python
def transpose_qkv(X, num_heads):
    X = X.reshape(X.shape[0], X.shape[1], num_heads, -1)
    return X.reshape(-1, X.shape[1], X.shape[3])


# 只演示 P 的存放；P 由调用方传入，构造公式与前向省略
class PositionalEncoding(nn.Module):
    def __init__(self, P, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.P = P


class AddNorm(nn.Module):
    def __init__(self, normalized_shape, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(normalized_shape)

    def forward(self, X, Y):
        return self.ln(self.dropout(Y + X))
```

### 分级提示

1. **先看症状**。把 `transpose_qkv` 的输出接回 `transpose_output`，用 `batch=2`、`n=3`、`p=4`、`h=2` 的编号张量（0 到 23）看是否还原；打印 `state_dict()`，看位置编码在不在里面；把 `AddNorm` 切到 `train()` 且 `dropout=1.0`，看输出是否还保留 `X`。
2. **再定位**。把三段代码与题面契约逐句对照，写出每段违反了哪一句。需要回看时，形状变换在讲义 3 节，位置编码的存放与 buffer 在 7 节，AddNorm 与 dropout 的位置在 8.4 节。
3. **最后验证**。用编号张量、`state_dict()` 与 `named_buffers()`、`train()` 下 `dropout=1` 的 AddNorm 各写一个检查，改一处跑一处。给 `transpose_qkv` 补上 `permute(0, 2, 1, 3)` 后，`X` 的形状是 `(batch, h, n, d_head)`，最后一次 `reshape` 要用 `(batch*num_heads, n, d_head)`、`X.shape[2]`、`X.shape[3]` 这类写法；仍用 `X.shape[1]` 会把 `h` 当成 `n`。

把三处的位置、原因与改法写给我。

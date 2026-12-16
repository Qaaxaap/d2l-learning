# B24 代码题

把你的实现写在 `work/b24/b24.py` 里，函数名与签名必须和下面一致。

验收：`just check b24`。断言全过，并且我读过代码之后，这一题才算过。

## 需要的导入

```python
import torch
import torch.nn as nn
```

`valid_lens` 可能为空，签名里写成 `torch.Tensor | None`。

这一章不训练。断言验形状变换、多头是否真的分了头、位置编码的数值与 dropout 行为。

## 断言按名字读的属性

断言脚本会从你的对象上按名字取属性。下面这些必须照写，改名会报 `AttributeError`。

| 题 | 必须有的属性 | 是什么 |
|---|---|---|
| T2 | `self.w_q` | `nn.Linear(query_size, num_hiddens, bias=bias)` |
| T2 | `self.w_k` | `nn.Linear(key_size, num_hiddens, bias=bias)` |
| T2 | `self.w_v` | `nn.Linear(value_size, num_hiddens, bias=bias)` |
| T2 | `self.w_o` | `nn.Linear(num_hiddens, num_hiddens, bias=bias)` |
| T3 | `self.P` | buffer，形状 `(1, max_len, num_hiddens)` |
| T4 | `self.ln` | `AddNorm` 里的 `nn.LayerNorm(normalized_shape)` |

线性层的属性用小写。数学公式里写 $\boldsymbol{W}_q$，代码里写 `w_q`。`P` 保留大写，与公式里的位置编码矩阵同名。

下面各表里，`p` 指 `num_hiddens`，`h` 指 `num_heads`，与讲义一致。

---

## T1 形状变换

```python
def transpose_qkv(X: torch.Tensor, num_heads: int) -> torch.Tensor:
    """(batch, n, p) -> (batch * num_heads, n, p / num_heads)。"""


def transpose_output(X: torch.Tensor, num_heads: int) -> torch.Tensor:
    """(batch * num_heads, n, p / num_heads) -> (batch, n, p)。"""
```

**三步**（讲义 2.3）：reshape 拆头、permute 把头挪到批量旁、reshape 合并前两维。
逆变换反过来做。

| 检查 | 期望 |
|---|---|
| `transpose_qkv` 形状 | `(batch * h, n, p / h)` |
| 第 i 个头的内容 | 等于 `X[:, :, i*(p/h) : (i+1)*(p/h)]` |
| 两个函数互逆 | 转一圈回到原值 |


## T2 多头注意力

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, key_size: int, query_size: int, value_size: int,
                 num_hiddens: int, num_heads: int, dropout: float = 0.0,
                 bias: bool = False) -> None:
        """四个 nn.Linear：w_q、w_k、w_v、w_o，是否带偏置由 bias 决定。"""

    def forward(self, queries: torch.Tensor, keys: torch.Tensor,
                values: torch.Tensor, valid_lens: torch.Tensor | None = None
                ) -> torch.Tensor:
        """queries: (batch, n_q, query_size)
        keys:    (batch, n_k, key_size)
        values:  (batch, n_k, value_size)
        返回 (batch, n_q, num_hiddens)。n_q 与 n_k 可以不同。

        valid_lens 三种形式：
          None                      不掩蔽
          (batch,)                  每个样本一个键值有效长度，该样本所有查询共用
          (batch, n_q)              每个查询一个有效长度，因果掩码用这种
        """
```

**`__init__` 建什么**

| 属性 | 怎么建 | 输入 → 输出 |
|---|---|---|
| `self.w_q` | `nn.Linear(query_size, num_hiddens, bias=bias)` | `(..., q)` → `(..., p)` |
| `self.w_k` | `nn.Linear(key_size, num_hiddens, bias=bias)` | `(..., k)` → `(..., p)` |
| `self.w_v` | `nn.Linear(value_size, num_hiddens, bias=bias)` | `(..., v)` → `(..., p)` |
| `self.w_o` | `nn.Linear(num_hiddens, num_hiddens, bias=bias)` | `(..., p)` → `(..., p)` |

**`forward` 的形状**：

| 步 | 操作 | 形状 |
|---|---|---|
| 1 | 三个投影 | `(batch, n_q, q)` / `(batch, n_k, k)` / `(batch, n_k, v)` → `(batch, n_q, p)` / `(batch, n_k, p)` / `(batch, n_k, p)` |
| 2 | `transpose_qkv` 分头 | `(batch * h, n_q, p / h)`，键值同理用 `n_k` |
| 3 | 注意力 | `(batch * h, n_q, p / h)` |
| 4 | `transpose_output` 拼回来 | `(batch, n_q, p)` |
| 5 | `w_o` | `(batch, n_q, p)` |

**内部怎么算注意力**：用 torch 自带的

```python
F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=...)
```

它的用法见讲义 7 节。`mask` 用 bool，`True` 表示允许。

**`attn_mask` 从 `valid_lens` 构造**。约束：

1. 传进注意力时批量维是 `batch * h`，掩码要能广播到这一维。
2. `valid_lens` 为 `(batch,)` 时，每个样本的所有查询用同一个掩码行，掩码可广播成 `(batch * h, 1, n_k)`。
3. `valid_lens` 为 `(batch, n_q)` 时，每个查询一行，掩码形状是 `(batch * h, n_q, n_k)`。
4. 第 `i` 个值 `L` 表示：这个样本（或这个查询）只看前 `L` 个键；第 `L` 个起是 `False`。

构造方式自己定，断言只看行为。

| 检查 | 期望 |
|---|---|
| 输出形状 | `(batch, n_q, num_hiddens)`，`n_q` 与 `n_k` 可以不同 |
| `num_heads=1` 时 | 等价于单头缩放点积注意力 |
| 各头的结果 | 互不相同（说明真的分了头）|
| 一维 `valid_lens` | 超出长度的键不参与注意力 |
| 二维 `valid_lens` | 每个查询按自己的长度掩蔽 |

## T3 位置编码

```python
class PositionalEncoding(nn.Module):
    def __init__(self, num_hiddens: int, dropout: float = 0.0,
                 max_len: int = 1000) -> None:
        """P 用公式算出，注册成 buffer，不训练。self.dropout 是 nn.Dropout(dropout)。"""

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """X 形状 (batch, n, num_hiddens)。返回 Dropout(X + P[:, :n, :])。"""
```

公式（讲义 4.2）：

$$p_{i, 2j} = \sin\left(\frac{i}{10000^{2j/d}}\right), \qquad
p_{i, 2j+1} = \cos\left(\frac{i}{10000^{2j/d}}\right)$$

| 检查 | 期望 |
|---|---|
| `P` 形状 | `(1, max_len, num_hiddens)` |
| `P` 的具体值 | 与公式对上 |
| 可训练参数个数 | **0**，`P` 在 buffer 里 |
| 前向 | `Dropout(X + P[:, :n, :])`：训练模式按 `dropout` 丢弃，eval 模式不丢 |

## T4 编码器块

```python
class AddNorm(nn.Module):
    def __init__(self, normalized_shape: int, dropout: float = 0.0) -> None:
        """LayerNorm + Dropout。"""

    def forward(self, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """返回 LayerNorm(dropout(Y) + X)。"""


class PositionWiseFFN(nn.Module):
    def __init__(self, ffn_num_input: int, ffn_num_hiddens: int,
                 ffn_num_outputs: int) -> None:
        """两层全连接，中间 ReLU。"""

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """X 形状 (batch, n, ffn_num_input)。

        返回形状 (batch, n, ffn_num_outputs)。每个位置独立过同一个 MLP。
        """


class EncoderBlock(nn.Module):
    def __init__(self, key_size: int, query_size: int, value_size: int,
                 num_hiddens: int, norm_shape: int, ffn_num_input: int,
                 ffn_num_hiddens: int, num_heads: int, dropout: float,
                 use_bias: bool = False) -> None:
        """多头自注意力 → AddNorm → 前馈 → AddNorm。"""

    def forward(self, X: torch.Tensor, valid_lens: torch.Tensor | None = None
                ) -> torch.Tensor:
        """X 形状 (batch, n, num_hiddens)。返回同形状。"""
```


**`AddNorm` 内部**

| 项 | 值 |
|---|---|
| 层 | `nn.LayerNorm(normalized_shape)` + `nn.Dropout(dropout)` |
| 属性 | `self.ln` 是 LayerNorm，`self.dropout` 是 Dropout |
| `forward(X, Y)` | `LayerNorm(dropout(Y) + X)` |

**`PositionWiseFFN` 内部**

| 层 | 形状 |
|---|---|
| 第一层 Linear | `(..., ffn_num_input)` → `(..., ffn_num_hiddens)` |
| ReLU | 同形状 |
| 第二层 Linear | `(..., ffn_num_hiddens)` → `(..., ffn_num_outputs)` |

**`EncoderBlock` 的四个动作**

| 步 | 操作 | 形状 |
|---|---|---|
| 1 | 自注意力：`X` 同时当 q、k、v | `(batch, n, p)` → `(batch, n, p)` |
| 2 | `AddNorm(X, 第 1 步)` | 同形状 |
| 3 | FFN | `(batch, n, p)` → `(batch, n, p)` |
| 4 | `AddNorm(第 2 步, 第 3 步)` | 同形状 |

**检查**

| 检查 | 期望 |
|---|---|
| `AddNorm` 输出 | `LayerNorm(dropout(Y) + X)` |
| 编码器块输出形状 | `(batch, n, num_hiddens)` |
| 编码器块里的 AddNorm 个数 | 2 |

## T5 改错

下面这段实现了多头注意力的形状变换、位置编码与 AddNorm。**三处**问题。

`transpose_qkv`：输入 `(batch, n, p)`，输出 `(batch * num_heads, n, p / num_heads)`。

`PositionalEncoding`：`forward` 接收 `(batch, n, num_hiddens)`，返回同形状。

`AddNorm`：`forward(X, Y)` 里 `X` 与 `Y` 都是 `(batch, n, num_hiddens)`，
残差连接要求两者同形状。

```python
def transpose_qkv(X, num_heads):
    # X: (batch, n, p)
    return X.reshape(-1, X.shape[1], X.shape[2] // num_heads)

class PositionalEncoding(nn.Module):
    def __init__(self, num_hiddens, dropout, max_len=1000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        P = torch.zeros(1, max_len, num_hiddens)
        X = torch.arange(max_len).reshape(-1, 1) / torch.pow(
            10000, torch.arange(0, num_hiddens, 2) / num_hiddens)
        P[:, :, 0::2] = torch.sin(X)
        P[:, :, 1::2] = torch.cos(X)
        self.P = nn.Parameter(P)

    def forward(self, X):
        return self.dropout(X + self.P[:, :X.shape[1], :])

class EncoderBlock(nn.Module):
    def forward(self, X: torch.Tensor, valid_lens=None):
        Y = self.addnorm1(X, self.attention(X, X, X, valid_lens))
        return self.addnorm2(Y, self.ffn(Y))

class AddNorm(nn.Module):
    def forward(self, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        return self.ln(self.dropout(Y + X))
```

三处分别在 `transpose_qkv`、`PositionalEncoding`、`AddNorm` 里。先自己找，卡住再看提示：

1. `transpose_qkv`：直接 reshape 之后，批量 0 的位置 1 装的是哪个样本、哪个位置的哪几段。
2. `PositionalEncoding`：把 `P` 包成 `nn.Parameter` 之后，它进不进优化器。
3. `AddNorm`：`dropout(Y + X)` 与 `dropout(Y) + X` 差在哪。

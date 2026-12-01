# B23 代码题

把你的实现写在 `work/b23/b23.py` 里，函数名与签名必须和下面一致。

验收：`just check b23`。断言全过，并且我读过代码之后，这一题才算过。

---

## 需要的导入

```python
import math

import torch
import torch.nn as nn
```

`valid_lens` 可能为空，签名里写成 `torch.Tensor | None`。

## 断言按名字读的属性

断言脚本会从你的对象上按名字取属性。下面这几个必须照写，改名会报 `AttributeError`。

| 题 | 必须有的属性 | 是什么 |
|---|---|---|
| T2 | `self.w_q` | `nn.Linear(query_size, num_hiddens, bias=False)` |
| T2 | `self.w_k` | `nn.Linear(key_size, num_hiddens, bias=False)` |
| T2 | `self.w_v` | `nn.Linear(num_hiddens, 1, bias=False)` |
| T2、T3 | `self.attention_weights` | 前向时赋值，形状 `(batch, n_q, n_k)` |

**为什么全小写**：PEP 8 规定实例属性用小写加下划线。类名才用 CamelCase。
数学公式里抄 $\boldsymbol{W}_q$，代码里写 `w_q`，两边不冲突。

**`self.attention_weights` 在 `__init__` 里初始化成 `None`**，前向时覆盖。
不要用 `nn.Parameter`，也不要 `register_buffer`。

## 先看一段：这一章做什么

四个零件：掩蔽 softmax、加性注意力、缩放点积注意力、Nadaraya-Watson 核回归。

前一章（B22）把输入压成一个定长背景变量；这一章让"解码时每步重新看一遍输入"。
这四个零件合起来就是注意力的全部机制。

---

## T1 掩蔽 softmax

```python
def sequence_mask(X: torch.Tensor, valid_len: torch.Tensor,
                  value: float = 0.0) -> torch.Tensor:
    """把 X 每行第 valid_len[i] 位之后填成 value。X 形状 (n, m)。"""


def masked_softmax(X: torch.Tensor, valid_lens: torch.Tensor | None
                   ) -> torch.Tensor:
    """在最后一维做 softmax，按 valid_lens 掩蔽。

    X 形状 (batch, n, m)。
    valid_lens：None / (batch,) / (batch, n)。
    """
```

| 检查 | 期望 |
|---|---|
| `valid_lens=None` | 等价于普通 softmax |
| `valid_lens` 是一维 | 每个样本一个长度，该样本所有 query 共用 |
| `valid_lens` 是二维 | 每个 query 各一个长度 |
| 掩蔽位置 | 权重为 0 |
| 有效位置 | 权重和为 1 |
| 梯度 | **不含 `nan`** |

**提示**：掩蔽值用 `-1e6`，不要用 `-float("inf")`。

## T2 加性注意力

```python
class AdditiveAttention(nn.Module):
    def __init__(self, key_size: int, query_size: int, num_hiddens: int) -> None:
        """建三个无偏置的 Linear，再初始化 self.attention_weights。"""

    def forward(self, queries: torch.Tensor, keys: torch.Tensor,
                values: torch.Tensor, valid_lens: torch.Tensor | None = None
                ) -> torch.Tensor:
        """返回 (batch, n_q, v)，并把权重存进 self.attention_weights。"""
```

### 拿着 queries 去哪里查

**去 `keys` 里查，取回 `values`**。

`forward` 收到的三个张量：

| 参数 | 形状 | 是什么 |
|---|---|---|
| `queries` | `(batch, n_q, q)` | `n_q` 个查询，每个 `q` 维 |
| `keys` | `(batch, n_k, k)` | `n_k` 个键，每个 `k` 维 |
| `values` | `(batch, n_k, v)` | `n_k` 个值，每个 `v` 维，**与 keys 一一对应** |

**`n_q` 与 `n_k` 可以不等。`q` 与 `k` 也可以不等**。前两个投影把它们各自映射到
`num_hiddens` 维，之后才能相加。

**五个动作**：

1. 每个查询与每个键算一个分数，得到 `(batch, n_q, n_k)`。
2. 分数过 softmax（归一化在键那一维），得到权重，形状不变。
3. 把权重存进 `self.attention_weights`。
4. 用权重对 `values` 加权求和：`(batch, n_q, n_k) @ (batch, n_k, v)`。
5. 返回 `(batch, n_q, v)`。

**为什么 `values` 的个数与 `keys` 一样**：第 $i$ 个键对应第 $i$ 个值。
权重说「这个查询在第 $i$ 个键上放多少注意力」，就按这个权重取回第 $i$ 个值。

**`batch` 这一维始终独立**。第 0 个样本的查询只看第 0 个样本的键，
不会串到别的样本上。

### `__init__` 建什么

| 属性 | 怎么建 | 输入形状 → 输出形状 |
|---|---|---|
| `self.w_q` | `nn.Linear(query_size, num_hiddens, bias=False)` | `(..., q)` → `(..., h)` |
| `self.w_k` | `nn.Linear(key_size, num_hiddens, bias=False)` | `(..., k)` → `(..., h)` |
| `self.w_v` | `nn.Linear(num_hiddens, 1, bias=False)` | `(..., h)` → `(..., 1)` |

**断言会读这些属性名**。必须叫 `self.w_q`、`self.w_k`、`self.w_v`、`self.attention_weights`。
改名之后断言找不到，会报 `AttributeError`。

**为什么全小写**：PEP 8 规定实例属性用小写加下划线。类名才用 CamelCase。
数学公式里仍写 $\boldsymbol{W}_q$，代码里写 `w_q`，两边不冲突。

**`num_hiddens` 是什么**：打分用的中间空间维数。查询原来是 `query_size` 维、
键原来是 `key_size` 维，两个投影把它们都映到 `num_hiddens` 维，长度一样了才能相加。
它与 `query_size`、`key_size` 都没有关系，是一个自己定的超参数。
讲义 5.2 有详细说明。

**`w_v` 为什么是 `num_hiddens → 1`**：`tanh` 输出的是一段 `num_hiddens` 维的向量，
但一个查询对一个键只能有一个分数。`w_v` 把这 `num_hiddens` 个数加权求和成一个数。
这一层没有非线性。
| `self.attention_weights` | `None` | 前向时赋值 |

**`query_size` 与 `key_size` 可以不等**。加性注意力允许查询与键的特征维不同，
两个投影把它们映射到同一个 `num_hiddens` 之后才能相加。这是它相对点积注意力的优势。

**`bias=False` 的理由**：加性注意力的打分函数里有 `tanh`，偏置加进去是非线性的，
不能被后面的 `w_v` 吸收，所以省掉。加也行，断言照样过。

### `self.attention_weights` 是什么

**它是一个普通属性，不是参数**。三件事要记住：

1. **在 `__init__` 里初始化成 `None`**：
   `self.attention_weights: torch.Tensor | None = None`
2. **在 `forward` 末尾赋值**：`self.attention_weights = weights`
3. **不要**用 `nn.Parameter`，**不要** `register_buffer`。每次前向都会重新算，
   它不属于模型参数，也不该进 `state_dict`。

**形状**：`(batch, n_q, n_k)`。与第 2 节的分数矩阵同形，行是查询，列是键。

**用途**：调用方读它来画图，看模型「注意」了哪些位置。训练时用不到。

### `forward` 的形状逐步

假设 `batch=2`、`n_q=3`、`n_k=5`、`q=4`、`k=6`、`h=8`、`v=7`。

| 步 | 操作 | 形状 |
|---|---|---|
| 1 | `queries` 过 `w_q` | `(2, 3, 4)` → `(2, 3, 8)` |
| 2 | `keys` 过 `w_k` | `(2, 5, 6)` → `(2, 5, 8)` |
| 3 | 第 1 步结果加一维 | `(2, 3, 1, 8)` |
| 4 | 第 2 步结果加一维 | `(2, 1, 5, 8)` |
| 5 | 两者相加（广播） | `(2, 3, 5, 8)` |
| 6 | `tanh` | `(2, 3, 5, 8)` |
| 7 | 过 `w_v` | `(2, 3, 5, 1)` |
| 8 | `squeeze(-1)` | `(2, 3, 5)` |
| 9 | softmax（最后一维） | `(2, 3, 5)` |
| 10 | 存进 `self.attention_weights` | `(2, 3, 5)` |
| 11 | 权重乘 `values`（`bmm`） | `(2, 3, 5)` @ `(2, 5, 7)` → `(2, 3, 7)` |

**第 3、4 步的加维用 `unsqueeze`**：

```python
q = self.w_q(queries).unsqueeze(2)     # (b, n_q, 1, h)
k = self.w_k(keys).unsqueeze(1)        # (b, 1, n_k, h)
features = torch.tanh(q + k)           # (b, n_q, n_k, h)，靠广播
```

`(b, n_q, 1, h)` 与 `(b, 1, n_k, h)` 相加时，第 2 维的 `1` 会复制成 `n_k`，
第 1 维的 `1` 会复制成 `n_q`。结果 `(b, n_q, n_k, h)` 就是「每个查询与每个键」的所有组合。

### `valid_lens` 怎么用

`valid_lens` 传进来时，softmax 那一步换成第 4 节的掩蔽 softmax。

**不传时**（`None`）：直接 `torch.softmax(scores, dim=-1)`。

**传了时**：先按第 4 节的五步构造掩码、把无效位置填成 `-1e6`，再 softmax。

**关键**：`valid_lens` 的每个值表示「那个查询能看到几个键」。`n_k` 是键的总数，
`valid_lens[i]` 之后的位置是填充。

`self.attention_weights` 存的仍然是**掩蔽之后**的权重，被掩位置的权重是 0。

### 检查

| 检查 | 期望 |
|---|---|
| 输出形状 | `(batch, n_q, v)` |
| `self.attention_weights` 形状 | `(batch, n_q, n_k)` |
| 每个查询的权重和 | 1（`valid_lens=None` 时）|
| 被掩位置的权重 | 0 |
| 与手算 | 见下 |

**手算的例子**。`batch=1`、`n_q=1`、`n_k=2`、`h=2`、`v=1`，权重取成全 1：

```
w_q = [[1, 0], [0, 1]]     queries = [[[1.0, 2.0]]]
w_k = [[1, 0], [0, 1]]     keys = [[[3.0, 1.0], [0.0, 4.0]]]
w_v = [[1.0], [1.0]]
```

第一步投影不做变换（权重是单位矩阵），直接相加：

- 查询 `(1, 2)` 与键 `(3, 1)`：`[4, 3]`，tanh 得 `[0.9993, 0.9951]`，与 `w_v` 内积得 `1.9944`
- 查询 `(1, 2)` 与键 `(0, 4)`：`[1, 6]`，tanh 得 `[0.7616, 0.99999]`，内积得 `1.7616`

softmax 后是 `[0.558, 0.442]`。加权 `values=[[[10.0], [20.0]]]` 得
`0.558 × 10 + 0.442 × 20 = 14.42`。

## T3 缩放点积注意力

```python
class DotProductAttention(nn.Module):
    def __init__(self, dropout: float = 0.0) -> None:
        """存一个 nn.Dropout，丢弃概率就是传进来的值。"""

    def forward(self, queries: torch.Tensor, keys: torch.Tensor,
                values: torch.Tensor, valid_lens: torch.Tensor | None = None
                ) -> torch.Tensor:
        """返回 (batch, n_q, v)，并把权重存进 self.attention_weights。"""
```

### 与 T2 的两处差别

1. **不需要投影**。三个 Linear 全去掉，分数直接由内积给出。
2. **查询与键必须同维**。`queries` 与 `keys` 的最后一维都要是 `d`。
   长度不同就算不了内积，这也是 T2 存在的理由。

### 五个动作

按顺序做：

1. **算分数**：`scores = torch.bmm(queries, keys.transpose(1, 2)) / math.sqrt(d)`
2. **掩蔽**（只在 `valid_lens` 不是 `None` 时）：换成第 4 节的掩蔽 softmax
3. **softmax**：`weights = torch.softmax(scores, dim=-1)`
4. **dropout**：`weights = self.dropout(weights)`
5. **存权重再加权求和**。先把 `weights` 赋给 `self.attention_weights`，再 `return torch.bmm(weights, values)`。

### 形状逐步

设 `batch=2`、`n_q=3`、`n_k=5`、`d=4`、`v=7`。

| 步 | 操作 | 形状 |
|---|---|---|
| 1 | `queries` | `(2, 3, 4)` |
| 2 | `keys` | `(2, 5, 4)` |
| 3 | `keys.transpose(1, 2)` | `(2, 4, 5)` |
| 4 | `bmm(queries, 第 3 步)` | `(2, 3, 5)` |
| 5 | 除以 `sqrt(d)` | `(2, 3, 5)` |
| 6 | softmax，最后一维 | `(2, 3, 5)` |
| 7 | dropout | `(2, 3, 5)` |
| 8 | 存进 `self.attention_weights` | `(2, 3, 5)` |
| 9 | `bmm(第 8 步, values)` | `(2, 3, 7)` |

**`d` 从哪来**：`queries.shape[-1]`。不用传参，从张量读。

**`transpose(1, 2)` 做什么**：交换第 1、2 维，把 `(2, 5, 4)` 变成 `(2, 4, 5)`。
这样 `bmm` 才能把最后两维当成矩阵相乘。

### dropout 放在哪

**放在 softmax 之后、乘 values 之前**。

softmax 输出的权重和是 1。dropout 之后和小于 1，这是训练时有意为之，
相当于随机丢掉一部分注意力。

**`dropout=0.0` 时 `nn.Dropout(0)` 什么都不做**。断言默认用 0。

**训练与推理不同**：`nn.Dropout` 在 `model.train()` 下随机丢弃，在 `model.eval()` 下不动。
断言调用前如果没切 `eval()`，同一个输入两次调用的权重会不同。

### `valid_lens` 怎么用

与 T2 一样：传了就换成掩蔽 softmax，不传就直接 softmax。

**被掩位置的权重是 0**。`self.attention_weights` 存的是 dropout 之后的值。

### 为什么除以 sqrt(d)

不除，分数的方差随 `d` 线性增长。`d = 64` 时点积的标准差约 8，
softmax 会把绝大部分权重压在一个位置，接近 one-hot。
除以 `sqrt(d)` 把方差压回 1，权重保持平缓。

**断言查「`d=64` 时权重最大值小于 0.99」就是这个原因**。忘了除，这一条会失败。

### 手算例子

设 `batch=1`、`n_q=1`、`n_k=2`、`d=2`、`v=1`：

```
queries = [[[1.0, 2.0]]]
keys    = [[[3.0, 1.0], [0.0, 4.0]]]
values  = [[[10.0], [20.0]]]
```

**第 1 步，算内积**：

- 查询 `[1, 2]` 与键 1 `[3, 1]`：`1×3 + 2×1 = 5`
- 查询 `[1, 2]` 与键 2 `[0, 4]`：`1×0 + 2×4 = 8`

**第 2 步，除以 `sqrt(2) = 1.4142`**：

- `5 / 1.4142 = 3.5355`
- `8 / 1.4142 = 5.6569`

**第 3 步，softmax**：

- 权重 = `[0.1070, 0.8930]`

**第 4 步，加权求和**：

- `0.1070 × 10 + 0.8930 × 20 = 1.070 + 17.860 = 18.93`

**不除 `sqrt(d)` 会怎样**：分数是 `[5, 8]`，softmax 得 `[0.0474, 0.9526]`，
明显更接近 one-hot。

### 检查

| 检查 | 期望 |
|---|---|
| 输出形状 | `(batch, n_q, v)` |
| `self.attention_weights` 形状 | `(batch, n_q, n_k)` |
| 每个查询的权重和 | 1（`dropout=0` 且 `valid_lens=None` 时）|
| 与手算 | 见上面的例子，输出 18.93 |
| `d=64` 时权重最大值 | 小于 0.99 |
| `eval()` 下两次前向 | 权重相同 |

## T4 Nadaraya-Watson 核回归

### 要解决什么问题

数轴上有若干已知点 `(k_i, v_i)`。来了一个新位置 `q`，要估计它对应的值。

**做法**：看新位置离哪些已知点近，用近的那些点的 `v` 加权平均。距离越近，权重越大。

这种「按距离加权平均」的方法叫核回归。Nadaraya 与 Watson 两个人在 1964 年各自独立提出，
所以用两个人的名字。

**与注意力的关系**：把「新位置」叫查询、「已知点的位置」叫键、「已知点的值」叫值，
就是注意力的一个特例。这里查询、键、值都是**标量**，所以是一维的。

### 输入输出

```python
def nadaraya_watson(queries: torch.Tensor, keys: torch.Tensor,
                    values: torch.Tensor, w: float = 1.0
                    ) -> tuple[torch.Tensor, torch.Tensor]:
```

| 参数 | 形状 | 是什么 | 例子 |
|---|---|---|---|
| `queries` | `(batch, n_q)` | 要估计的位置，`n_q` 个 | `[[1.0]]` |
| `keys` | `(batch, n_k)` | 已知点的位置，`n_k` 个 | `[[0.0, 1.0, 2.0]]` |
| `values` | `(batch, n_k)` | 已知点对应的值，与 keys 一一对应 | `[[0.0, 10.0, 100.0]]` |
| `w` | 标量 | 带宽，控制权重多集中 | `1.0` |

**返回两个东西**：

| 返回值 | 形状 | 是什么 |
|---|---|---|
| 输出 | `(batch, n_q)` | 每个查询的估计值 |
| 权重 | `(batch, n_q, n_k)` | 每个查询对所有键的权重，每行和为 1 |

**为什么都只有一维**：这是核回归的例子，数据点是数轴上的点。真实注意力里
查询与键是向量，这里简化成一维，为了看清权重怎么算。

`batch` 这一维始终独立。第 0 个样本的查询只看第 0 个样本的键。

### 算法

五个动作：

1. **算距离**：每个查询与每个键的差，再平方。
   把 `queries` 加一维成 `(batch, n_q, 1)`，`keys` 加一维成 `(batch, 1, n_k)`，
   相减后广播成 `(batch, n_q, n_k)`。
2. **变分数**：乘 `w`，平方，再乘 `-0.5`。公式是 $-0.5\left((q - k)w\right)^2$。
3. **softmax**：沿最后一维（键）归一化。
4. **加权求和**：权重乘 `values`，沿键那一维求和。
5. **返回** `(输出, 权重)`。

**为什么加负号**：距离越大，分数越小。softmax 之后距离大的权重小。

**为什么乘 `-0.5`**：让公式与高斯核对上。对 softmax 的结果没有影响，
常数因子会被归一化掉。

**为什么乘 `w` 而不是除**：`w` 是带宽。`w` 大时分数对距离更敏感，权重更集中。

### 形状逐步

设 `batch=2`、`n_q=3`、`n_k=5`。

| 步 | 操作 | 形状 |
|---|---|---|
| 1 | `queries.unsqueeze(2)` | `(2, 3, 1)` |
| 2 | `keys.unsqueeze(1)` | `(2, 1, 5)` |
| 3 | 相减（广播） | `(2, 3, 5)` |
| 4 | 平方、乘 `w^2`、乘 `-0.5` | `(2, 3, 5)` |
| 5 | softmax，最后一维 | `(2, 3, 5)` |
| 6 | `values.unsqueeze(1)` | `(2, 1, 5)` |
| 7 | 权重 × 第 6 步，沿最后一维求和 | `(2, 3)` |

### 手算例子

固定一组输入：

```
queries = [[1.0]]
keys    = [[0.0, 1.0, 2.0]]
values  = [[0.0, 10.0, 100.0]]
```

**第 1 步，距离**：

| 查询 | 键 | 差 | 平方 |
|---|---|---|---|
| 1.0 | 0.0 | 1.0 | 1 |
| 1.0 | 1.0 | 0.0 | 0 |
| 1.0 | 2.0 | -1.0 | 1 |

**`w = 1.0`**：

- 分数：`-0.5 × 1`、`-0.5 × 0`、`-0.5 × 1` → `[-0.5, 0, -0.5]`
- softmax：`[0.2741, 0.4519, 0.2741]`
- 输出：`0.2741×0 + 0.4519×10 + 0.2741×100 = 0 + 4.519 + 27.41 = 31.93`

**`w = 10.0`**：

- 分数：`-0.5 × 100`、`0`、`-0.5 × 100` → `[-50, 0, -50]`
- softmax：`[0.0, 1.0, 0.0]`
- 输出：`1.0 × 10 = 10.0`

**`w = 0.0`**：

- 分数：全 `0`
- softmax：`[0.3333, 0.3333, 0.3333]`
- 输出：`(0 + 10 + 100) / 3 = 36.67`

**三个 `w` 的输出差别**：

| `w` | 输出 | 含义 |
|---|---|---|
| 0 | 36.67 | 完全不信距离，三个值平均 |
| 1 | 31.93 | 偏向最近的 10，但还看得到 100 |
| 10 | 10.0 | 只信最近的 10 |

### 检查

| 检查 | 期望 |
|---|---|
| 输出形状 | `(batch, n_q)` |
| 权重形状 | `(batch, n_q, n_k)` |
| 每行权重和 | 1 |
| 与手算 | 上面那组输入，`w=1` 输出 31.93 |
| `w=10` | 权重集中在与查询重合的位置 |
| `w=0` | 权重完全均匀 |

## T5 改错

下面这段想实现注意力。**三处**问题。

`masked_softmax`：`X` 是 `(batch, n, m)`，`valid_lens` 是 `None` 或
`(batch,)` 或 `(batch, n)`；返回与 `X` 同形状。

`AdditiveAttention`：`queries` 是 `(batch, n_q, q)`，`keys` 是 `(batch, n_k, k)`，
`values` 是 `(batch, n_k, v)`，其中 `q ≠ k` 是允许的；返回 `(batch, n_q, v)`。

`DotProductAttention`：`queries` 是 `(batch, n_q, d)`，`keys` 是 `(batch, n_k, d)`，
两者最后一维相同，都是 `d`；返回 `(batch, n_q, v)`。

```python
def masked_softmax(X, valid_lens):
    if valid_lens is None:
        return F.softmax(X, dim=-1)
    shape = X.shape
    if valid_lens.dim() == 1:
        valid_lens = torch.repeat_interleave(valid_lens, shape[1])
    else:
        valid_lens = valid_lens.reshape(-1)
    mask = (torch.arange(shape[-1])[None, :] < valid_lens[:, None])
    X = X.reshape(-1, shape[-1]).masked_fill(~mask, float("-inf"))
    return F.softmax(X.reshape(shape), dim=-1)


class AdditiveAttention(nn.Module):
    def __init__(self, key_size, query_size, num_hiddens):
        super().__init__()
        self.w_q = nn.Linear(query_size, num_hiddens, bias=False)
        self.w_k = nn.Linear(key_size, num_hiddens, bias=False)
        self.w_v = nn.Linear(num_hiddens, 1, bias=False)

    def forward(self, queries, keys, values):
        q = self.w_q(queries)
        k = self.w_k(keys)
        features = torch.tanh(q + k)
        scores = self.w_v(features).squeeze(-1)
        return torch.bmm(F.softmax(scores, dim=-1), values)


class DotProductAttention(nn.Module):
    def forward(self, queries, keys, values):
        scores = torch.bmm(queries, keys.transpose(1, 2))
        return torch.bmm(F.softmax(scores, dim=-1), values)
```

三处分别指：**掩蔽值**、**加性注意力的广播**、**点积注意力的缩放**。

三段提示：

1. 第一处训练几步梯度就变 `nan`。
2. 第二处要求 `n_q == n_k` 才能跑。
3. 第三处 `d` 大时权重接近 one-hot。
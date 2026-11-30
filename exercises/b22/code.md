# B22 代码题

把你的实现写在 `work/b22/b22.py` 里，函数名与签名必须和下面一致。

验收：`just check b22`。断言全过，并且我读过代码之后，这一题才算过。

---

## 需要的导入

题面的签名用到 `Callable`，从 `typing` 导入：

```python
from typing import Any, Callable

import torch
import torch.nn as nn
```

`init_state` 是任意类型的状态对象（`Any`），`beam_search` 不关心它的内部结构。
它由调用方的 `step_fn` 决定：可能是张量，也可能是元组。

## 先看一段：这一章做什么

把两个 RNN 拼成 seq2seq，再写一个通用的束搜索。

**这一章不训练**。验证的是形状、拼接关系、搜索算法的行为。

---

## T1 编码器

```python
class Encoder(nn.Module):
    def __init__(self, vocab_size: int, embed_size: int, num_hiddens: int,
                 num_layers: int = 1) -> None:
        """建两个层。

        1. self.embedding = nn.Embedding(vocab_size, embed_size)
           权重形状 (vocab_size, embed_size)。输入是整数索引，
           输出在最后一维多出 embed_size。

        2. self.rnn = nn.GRU(embed_size, num_hiddens, num_layers)
           三个参数依次是输入维、隐藏维、层数。
           不加 batch_first，所以批量在第二维。
        """

    def forward(self, X: torch.Tensor, state: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """X 是 (seq_len, batch) 的整数张量。返回 (outputs, state)。

        两步：

        1. X 过嵌入层，得到 (seq_len, batch, embed_size)。
        2. 过 GRU。

        state 是 GRU 的初始隐藏状态 h_0：

        - 传 None 时 GRU 自己初始化全零状态
        - 传张量时形状必须是 (num_layers, batch, num_hiddens)

        GRU 返回 (out, h_n)，两个都要返回出去：

        outputs = out，形状 (seq_len, batch, num_hiddens)，
                  是每个时间步的最后一层输出。
        state   = h_n，形状 (num_layers, batch, num_hiddens)，
                  是每一层最后一步的隐藏状态。
        """
```

| 检查 | 期望 |
|---|---|
| `outputs` 形状 | `(seq_len, batch, h)` |
| `state` 形状 | `(num_layers, batch, h)` |
| 单层时 `state[0]` 与 `outputs[-1]` | 数值相同 |
| 传一个非零 `state` | 输出与传 None 时不同（证明 state 真的被用上）|

## T2 解码器

```python
class Decoder(nn.Module):
    def __init__(self, vocab_size: int, embed_size: int, num_hiddens: int,
                 num_layers: int = 1) -> None:
        """建三个层。

        1. self.embedding = nn.Embedding(vocab_size, embed_size)
        2. self.rnn = nn.GRU(embed_size, num_hiddens, num_layers)
        3. self.dense = nn.Linear(num_hiddens, vocab_size)

        前两个与 T1 的参数完全相同。第三个把隐藏状态映射成词表大小的打分。
        """

    def init_state(self, enc_state: torch.Tensor) -> torch.Tensor:
        """把编码器的最终状态拿来做解码器的初始状态。

        输入形状 (num_layers, batch, h)，返回同形状。

        **返回值要 detach 过**：requires_grad 为 False，数值与输入相同。
        不 detach 的话，编码器的整张计算图会连进解码器，反向传播时显存翻倍。
        """

    def forward(self, X: torch.Tensor, state: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """X 是 (seq_len, batch) 的整数张量，**第一位是 <bos>**。

        state 是解码器的初始隐藏状态，形状 (num_layers, batch, h)。
        没有默认值，每次调用都必须传。

        返回 (logits, state)。分三步：

        1. X 过嵌入层，得到 (seq_len, batch, embed_size)。
        2. 过 GRU，把 state 当 h_0：

           out 是 (seq_len, batch, num_hiddens)
           h_n 是 (num_layers, batch, num_hiddens)

        3. out 过 self.dense。

           nn.Linear 作用在最后一维上。输入 (seq_len, batch, num_hiddens)，
           输出 (seq_len, batch, vocab_size)。前面两维原样保留，
           **不需要展平**。

        logits 是未归一化的打分，**不做 softmax**。
        把前两维展平后可以直接喂给 cross_entropy。
        """
```

| 检查 | 期望 |
|---|---|
| `logits` 形状 | `(seq_len, batch, vocab_size)` |
| `state` 形状 | `(num_layers, batch, h)` |
| `init_state` 返回的张量 | **`requires_grad` 为 False（detach 过）** |
| `init_state` 的数值 | 与输入相同（detach 只切梯度）|
| `logits` 没做 softmax | 沿最后一维求和**不等于** 1（每个位置都检查）|

**为什么检查「不等于 1」**：加了 softmax 之后每一行分布严格求和为 1。
`cross_entropy` 内部会再做一次 log_softmax，重复做会让梯度不对。

## T3 seq2seq（训练前向）

```python
class Seq2Seq(nn.Module):
    def __init__(self, encoder: Encoder, decoder: Decoder) -> None: ...

    def forward(self, enc_X: torch.Tensor, dec_X: torch.Tensor,
                enc_state: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """**这个方法只用于训练。** 返回 (logits, dec_state)。

        enc_X: (enc_len, batch)，源语言的词索引。
        dec_X: (dec_len, batch)，目标语言的词索引，第一位是 <bos>。
               训练时这个序列已知，就是标签右移一位。
        enc_state: 可选的编码器初始状态。传 None 时由编码器自己初始化。

        内部按顺序做三件事：

        1. 编码器读 enc_X，得到 (enc_outputs, enc_state_new)
        2. 解码器的 init_state(enc_state_new) 给出解码器的初始状态
        3. 解码器读 dec_X 与这个初始状态，得到 (logits, dec_state)

        返回：

        logits: (dec_len, batch, vocab_size)。喂给 cross_entropy 算损失。
        dec_state: (num_layers, batch, h)。最后一步的状态。
                   训练本身用不到，留着给需要接着解码的调用方。
        """
```

| 检查 | 期望 |
|---|---|
| `logits` 形状 | `(dec_len, batch, vocab_size)` |
| `dec_state` 形状 | `(num_layers, batch, h)` |
| 与手写三步的数值 | 完全一致。手动指：先 `encoder(enc_X)`，再 `decoder.init_state(enc_state)`，再 `decoder(dec_X, state)` |
| `enc_state` 传 None | 能跑通 |

### 推理不能调 forward

`forward` 要求传 `dec_X`。训练时目标序列已知，推理时不存在——目标语言正是要生成的东西。

所以推理必须拆开写，不能走 `Seq2Seq.forward`。两种做法。

**做法一：贪心循环**

1. 编码器读源语言：`enc_out, enc_state = encoder(enc_X)`
2. 解码器初始状态：`state = decoder.init_state(enc_state)`
3. 第一个词取 `<bos>`
4. 循环最多 `max_len` 次：
   - 把当前词变成形状 `(1, 1)` 的张量（1 个时间步、1 个样本）
   - `logits, state = decoder(那个张量, state)`
   - `next_token = logits[-1, 0].argmax().item()`
   - `next_token` 是 `<eos>` 就停
   - 否则收进结果，进入下一轮

**做法二：把第 4 步换成 T4 的 beam_search**

`step_fn` 里做同样的事：

```python
def step_fn(token, state):
    x = torch.tensor([[token]])
    logits, new_state = decoder(x, state)
    return F.log_softmax(logits[-1, 0], dim=-1), new_state
```

**每次只喂 1 个时间步的原因**：第 `t+1` 步的输入是第 `t` 步的输出。
这个依赖关系决定了不能一次喂整段。

**四个组件各管一段**：

| 组件 | 管什么 | 什么时候用 |
|---|---|---|
| `Encoder` | 源语言读成背景变量 | 训练与推理都用 |
| `Decoder` | 目标语言解码 | 训练喂整段，推理喂一步 |
| `Seq2Seq.forward` | 把两者串起来 | **只在训练时用** |
| `beam_search` | 搜索最优输出 | **只在推理时用** |

## T4 束搜索

```python
def beam_search(step_fn: Callable[..., Any], init_state: Any,
                beam_size: int, max_len: int,
                bos_token: int, eos_token: int,
                alpha: float = 0.75) -> tuple[list[int], float]:
    """通用束搜索。返回 (best_tokens, best_score)。

    step_fn(token, state) -> (log_probs, next_state)
      token: Python 整数。首轮传 bos_token，之后传上一步选出的词。
      state: 上一轮的状态。首轮传 init_state。
      log_probs: 形状 (vocab_size,) 的张量，**已经是对数概率**
                （调用方内部做过 log_softmax）。
      next_state: 新状态，结构由 step_fn 自己决定，beam_search 不碰它。

    bos_token: 首轮喂给 step_fn 的 token，不出现在返回值里。
    eos_token: 序列结束标记。
    alpha: 长度惩罚指数。

    best_tokens: list[int]，不含 bos，也不含 eos。
    best_score: 长度归一化之后的分数，Python float。
    """
```

### 七条约定

先在代码之前把约定写死。这些细节不写清，同一份题面能写出几种都"看起来对"的实现。

| 编号 | 约定 | 取什么值 |
|---|---|---|
| 1 | 归一化公式 | `cum_logprob / (length ** alpha)`，**不是** GNMT 的 `((5 + length) / 6) ** alpha` |
| 2 | `length` 的定义 | 等于 `max(len(best_tokens), 1)`。不含 `<bos>`，不含 `<eos>` |
| 3 | `<eos>` 的分数 | **累加进总分**。`新分数 = 原分数 + log_probs[eos]`，然后 tokens 去掉末尾的 eos |
| 4 | 终止条件 | **跑满 `max_len` 轮**。不因为凑够 `beam_size` 个完成序列就提前停。只有活跃候选为空时才提前退出 |
| 5 | `max_len` 时还没遇到 eos 的序列 | 不参与最终比较。最终从完成列表里挑；**完成列表为空时**才从剩余活跃候选里挑 |
| 6 | 遇到 eos 之后 | 进完成列表，**不再占活跃 beam 的名额** |
| 7 | 并列分数 | 按分数降序排。分数相同时保留先生成的那个（Python 的 `sort` 本身稳定） |

**第 3 条最容易写错**。不累加 eos 的分数，等于假装序列在 eos 之前就结束了，
长度惩罚的分母也会跟着变。

**第 4 条也是**。有人认为"凑够 beam_size 条完成序列就能停"，那样会漏掉后面更好的候选。

### 算法步骤

按这五步做。

1. 候选列表一开始只有一项：`(token 列表为空, 累积分数 0.0, 初始状态)`。
   另开一个空列表放**已结束**的候选。

2. 重复 `max_len` 轮：

   a. 对每个候选：
      - 上一个词 = 候选 token 列表的最后一个；列表为空时用 `bos_token`
      - 调 `step_fn(上一个词, 候选状态)`，拿 `log_probs` 与 `next_state`
      - 对词表里每个词 `w`：
        - 新 tokens = 原 tokens + `[w]`
        - 新分数 = 原分数 + `log_probs[w]`
        - `w == eos_token` 时，把 `(新 tokens 去掉末尾的 eos, 新分数)` 放进已结束列表（约定 3、6）
        - 否则放进下一轮的候选

   b. 下一轮的候选按分数从高到低排，只留前 `beam_size` 个。

   c. **活跃候选为空时提前退出**（约定 4）。否则继续，即使已结束列表已经有若干条。

3. 最终选择：

   - 已结束列表非空：只从它里面挑（约定 5）
   - 已结束列表为空：从剩余活跃候选里挑

4. 归一化：`score / max(length, 1) ** alpha`（约定 1、2）。
   长度为 0 时分母取 1，分数就是原始的累积对数概率。
   **不是把分数设成 0**——那样空序列会永远排第一。

5. 返回 `(tokens, 归一化分数)`，两个都是 Python 对象。

### 算例：束宽 2 避开贪心的坑

词表 4 个词，编号如下。`BOS = 9`，`EOS = 3`。

`step_fn` 返回的概率按"已经生成的词"查表：

| 已生成 | 下一个词的概率 |
|---|---|
| 空（首轮） | A 0.5，C 0.4，B 0.1 |
| A | B 0.4，C 0.3，EOS 0.3 |
| C | B 0.6，EOS 0.3，C 0.1 |
| A, B | C 0.4，EOS 0.6 |
| C, B | EOS 0.6 |
| A, B, C | EOS 0.6 |

**贪心（束宽 1）**：首轮取 A（0.5），第二步取 B（0.4），第三步取 EOS（0.6）。
得到 `[A, B]`，对数概率和 `log0.5 + log0.4 + log0.6 ≈ -2.12`。

**束宽 2**：

第 1 轮保留 A（0.5）与 C（0.4）。

第 2 轮扩展：

| 候选 | 新加的词 | 新分数 | 状态 |
|---|---|---|---|
| A | B | 0.5 × 0.4 = 0.2 | 未结束 |
| A | C | 0.5 × 0.3 = 0.15 | 未结束 |
| A | EOS | 0.5 × 0.3 = 0.15 | 已结束 |
| C | B | 0.4 × 0.6 = 0.24 | 未结束 |
| C | EOS | 0.4 × 0.3 = 0.12 | 已结束 |
| C | C | 0.4 × 0.1 = 0.04 | 未结束 |

按分数保留前 2：`C→B`（0.24）、`A→B`（0.20）。

第 3 轮扩展：

| 候选 | 新加的词 | 新分数 | 状态 |
|---|---|---|---|
| C, B | EOS | 0.24 × 0.6 = 0.144 | 已结束 |
| A, B | EOS | 0.20 × 0.6 = 0.12 | 已结束 |
| A, B | C | 0.20 × 0.4 = 0.08 | 未结束 |

第 4 轮：`A→B→C` 只能接 EOS，得 0.08 × 0.6 = 0.048，已结束。

**已结束的候选**（用对数概率加，长度惩罚 0.75）：

| tokens | 对数概率和 | 长度 | 归一化 |
|---|---|---|---|
| `[A]` | log 0.15 = −1.897 | 1 | −1.897 |
| `[C]` | log 0.12 = −2.120 | 1 | −2.120 |
| `[C, B]` | log 0.144 = −1.938 | 2 | −1.938 / 2^0.75 = **−1.152** |
| `[A, B]` | log 0.12 = −2.120 | 2 | −2.120 / 2^0.75 = −1.261 |
| `[A, B, C]` | log 0.048 = −3.037 | 3 | −3.037 / 3^0.75 = −1.332 |

**最高的是 `[C, B]`，归一化分数 −1.152。**

束宽 2 输出了 `[C, B]`，贪心输出 `[A, B]`。这就是束搜索的价值：首轮最大的 A 后面接不上好词，C 后面有 0.6 的 B。

| 检查 | 期望 |
|---|---|
| 束宽 1 | 等价于贪心，得到 `[A, B]` |
| 束宽 2（上面这张表）| 得到 `[C, B]` |
| 第一步就是 EOS | 返回空序列 `[]` |
| 分数 | 对数概率相加，最后除以 `len ** 0.75` |

## T5 改错

下面这段想实现 seq2seq 与束搜索。**三处**问题。

`Encoder`：输入 `X` 是 `(seq_len, batch)` 的整数张量（词索引）。
`step_fn` 之外的编码器要返回两个值：`outputs` 是 `(seq_len, batch, num_hiddens)`，
`state` 是 `(num_layers, batch, num_hiddens)`。调用方拿 `state` 当解码器的初始状态。

`Decoder.init_state`：接收 `(num_layers, batch, num_hiddens)`，返回同形状。

`beam_search`：`step_fn(token, state)` 返回 `(log_probs, next_state)`，
其中 `log_probs` 是 `(vocab_size,)` 的对数概率。候选序列的分数是对数概率的**累加**。

```python
class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_size, num_hiddens):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.rnn = nn.GRU(embed_size, num_hiddens)

    def forward(self, X):
        return self.rnn(self.embedding(X))[0]

class Decoder(nn.Module):
    def init_state(self, enc_state):
        return enc_state

def beam_search(step_fn, init_state, beam_size, max_len, bos, eos, alpha=0.75):
    candidates = [([], 1.0, init_state)]
    for _ in range(max_len):
        new_candidates = []
        for tokens, score, state in candidates:
            prev = tokens[-1] if tokens else bos
            probs, new_state = step_fn(prev, state)
            for idx in range(probs.size(0)):
                new_tokens = tokens + [idx]
                new_score = score * probs[idx].item()
                new_candidates.append((new_tokens, new_score, new_state))
        new_candidates.sort(key=lambda c: c[1], reverse=True)
        candidates = new_candidates[:beam_size]
    best = candidates[0]
    return best[0], best[1] / (len(best[0]) ** alpha)
```

三处分别指：**编码器的返回值**、**`init_state`**、**束搜索的分数表示**。

三段提示：

1. 第一处让背景变量拿到了形状不对的张量。
2. 第二处让显存翻倍。
3. 第三处跑到十几步时所有分数都变成 0。
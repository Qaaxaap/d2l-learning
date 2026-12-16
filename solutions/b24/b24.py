"""B24 参考答案。做完再看。

跑一遍：
    python3 solutions/b24/b24.py
或者拿它验断言：
    python3 tools/check_b24.py solutions/b24/b24.py

T1-T4 是代码题要交的四个部分；T5 的三处错误与改法写在文件末尾。
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- T1 拆头与合并 ----------

def transpose_qkv(X: torch.Tensor, num_heads: int) -> torch.Tensor:
    """把 (batch, n, p) 拆成 (batch * num_heads, n, p // num_heads)。

    行顺序：先按 batch，再按 head。第 b * num_heads + i 行是
    X[b, :, i * d_head : (i + 1) * d_head]。
    """
    if num_heads <= 0:
        raise ValueError("num_heads 必须是正整数")
    batch, n, p = X.shape
    if p % num_heads != 0:
        raise ValueError(
            f"最后一维 {p} 不能被 num_heads={num_heads} 整除"
        )
    d_head = p // num_heads
    # 先拆出 head 维，再把 head 挪到 batch 旁边，最后把 batch 与 head 并成一维。
    X = X.reshape(batch, n, num_heads, d_head)
    X = X.permute(0, 2, 1, 3)
    return X.reshape(batch * num_heads, n, d_head)


def transpose_output(X: torch.Tensor, num_heads: int) -> torch.Tensor:
    """transpose_qkv 的逆操作。

    输入 (batch * num_heads, n, d_head)，返回 (batch, n, num_heads * d_head)。
    """
    if num_heads <= 0:
        raise ValueError("num_heads 必须是正整数")
    rows, n, d_head = X.shape
    if rows % num_heads != 0:
        raise ValueError(
            f"第 0 维 {rows} 不能被 num_heads={num_heads} 整除"
        )
    batch = rows // num_heads
    # 先把 batch 与 head 分开，再把 head 挪回最后一维，最后并回特征维。
    X = X.reshape(batch, num_heads, n, d_head)
    X = X.permute(0, 2, 1, 3)
    return X.reshape(batch, n, num_heads * d_head)


# ---------- T2 多头注意力 ----------

class MultiHeadAttention(nn.Module):
    """四个线性投影加一次 scaled_dot_product_attention。"""

    def __init__(self, key_size: int, query_size: int, value_size: int,
                 num_hiddens: int, num_heads: int, dropout: float,
                 bias: bool = False) -> None:
        super().__init__()
        if num_heads <= 0:
            raise ValueError("num_heads 必须是正整数")
        if num_hiddens % num_heads != 0:
            raise ValueError(
                f"num_hiddens={num_hiddens} 不能被 num_heads={num_heads} 整除"
            )
        self.num_heads = num_heads
        self.w_q = nn.Linear(query_size, num_hiddens, bias=bias)
        self.w_k = nn.Linear(key_size, num_hiddens, bias=bias)
        self.w_v = nn.Linear(value_size, num_hiddens, bias=bias)
        self.w_o = nn.Linear(num_hiddens, num_hiddens, bias=bias)
        # SDPA 是函数，不会看 module.training；训练/推理由这里决定传什么。
        self.dropout = dropout

    def forward(self, queries: torch.Tensor, keys: torch.Tensor,
                values: torch.Tensor,
                valid_lens: torch.Tensor | None = None) -> torch.Tensor:
        """queries: (batch, n_q, query_size)
        keys:    (batch, n_k, key_size)
        values:  (batch, n_k, value_size)
        valid_lens: None / (batch,) / (batch, n_q)
        返回 (batch, n_q, num_hiddens)。
        """
        # 投影之后特征维都是 num_hiddens。
        q = transpose_qkv(self.w_q(queries), self.num_heads)
        k = transpose_qkv(self.w_k(keys), self.num_heads)
        v = transpose_qkv(self.w_v(values), self.num_heads)

        attn_mask = None
        if valid_lens is not None:
            # 行顺序是 (b0h0, b0h1, ..., b1h0, ...)，所以长度要按样本连续重复。
            lens = valid_lens.repeat_interleave(self.num_heads, dim=0)
            n_k = k.shape[1]
            positions = torch.arange(n_k, device=q.device)
            if lens.dim() == 1:
                # 每个样本所有查询共用同一个长度：(b*h, 1, n_k)
                attn_mask = positions[None, :] < lens[:, None]
                attn_mask = attn_mask.unsqueeze(1)
            else:
                # 每个查询各有一个长度：(b*h, n_q, n_k)
                attn_mask = positions[None, None, :] < lens[:, :, None]

        dropout_p = self.dropout if self.training else 0.0
        output = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=dropout_p
        )
        output_concat = transpose_output(output, self.num_heads)
        return self.w_o(output_concat)


# ---------- T3 位置编码 ----------

class PositionalEncoding(nn.Module):
    """固定的正弦/余弦位置编码，存成 buffer P。"""

    def __init__(self, num_hiddens: int, dropout: float,
                 max_len: int = 1000) -> None:
        super().__init__()
        if num_hiddens % 2 != 0:
            raise ValueError("num_hiddens 必须是偶数")
        self.dropout = nn.Dropout(dropout)
        P = torch.zeros((1, max_len, num_hiddens))
        position = torch.arange(max_len, dtype=torch.float32).reshape(-1, 1)
        div_term = torch.pow(
            10000.0,
            torch.arange(0, num_hiddens, 2, dtype=torch.float32) / num_hiddens,
        )
        P[:, :, 0::2] = torch.sin(position / div_term)
        P[:, :, 1::2] = torch.cos(position / div_term)
        # buffer：进 state_dict，随 .to(device) 搬家，不进 parameters()。
        self.register_buffer("P", P)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """X: (batch, n, num_hiddens)，n <= max_len，返回同形状。"""
        X = X + self.P[:, :X.shape[1], :]
        return self.dropout(X)


# ---------- T4 残差相加、前馈、编码器块 ----------

class AddNorm(nn.Module):
    """LayerNorm(Dropout(Y) + X)。dropout 只作用在子层输出 Y 上。"""

    def __init__(self, normalized_shape: int | tuple[int, ...],
                 dropout: float) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(normalized_shape)

    def forward(self, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        return self.ln(self.dropout(Y) + X)


class PositionWiseFFN(nn.Module):
    """同一个两层 MLP 作用在每个位置的特征向量上。"""

    def __init__(self, ffn_num_input: int, ffn_num_hiddens: int,
                 ffn_num_outputs: int) -> None:
        super().__init__()
        self.dense1 = nn.Linear(ffn_num_input, ffn_num_hiddens)
        self.relu = nn.ReLU()
        self.dense2 = nn.Linear(ffn_num_hiddens, ffn_num_outputs)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """X: (batch, n, ffn_num_input)，返回 (batch, n, ffn_num_outputs)。"""
        return self.dense2(self.relu(self.dense1(X)))


class EncoderBlock(nn.Module):
    """自注意力 + 前馈，各带一次残差相加与层规范化。"""

    def __init__(self, num_hiddens: int, ffn_num_hiddens: int,
                 num_heads: int, dropout: float,
                 bias: bool = False) -> None:
        super().__init__()
        self.attention = MultiHeadAttention(
            num_hiddens, num_hiddens, num_hiddens, num_hiddens,
            num_heads, dropout, bias=bias,
        )
        self.addnorm1 = AddNorm(num_hiddens, dropout)
        self.ffn = PositionWiseFFN(num_hiddens, ffn_num_hiddens, num_hiddens)
        self.addnorm2 = AddNorm(num_hiddens, dropout)

    def forward(self, X: torch.Tensor,
                valid_lens: torch.Tensor | None = None) -> torch.Tensor:
        """X: (batch, n, num_hiddens)，返回同形状。"""
        Y = self.addnorm1(X, self.attention(X, X, X, valid_lens))
        return self.addnorm2(Y, self.ffn(Y))


"""T5 改错

第 1 处：transpose_qkv 少了一步 permute。
    reshape 只按元素顺序重新分组，把 (b, n, h, d_head) 直接并成 (b*h, n, d_head)
    时，同一行会混进多个头甚至多个时间步。必须先 permute(0, 2, 1, 3) 把 head
    挪到 batch 旁边，再合并前两维。用 batch=2、n=3、p=4、h=2 检查：只加
    permute 而不改返回，X.reshape(-1, X.shape[1], X.shape[3]) 得到 (6,2,2)；
    permute 后 X.shape[1] 是 h，不是 n，应写 (batch*num_heads, n, d_head)
    或 X.shape[2]、X.shape[3]。

第 2 处：P 存成了普通属性，没有 register_buffer。
    T5 的 PositionalEncoding 只演示存放，P 由调用方传入；self.P = P 不进
    state_dict，也不会跟着 model.to(device) 搬家；保存再读回后位置编码丢失。
    改成 self.register_buffer("P", P)：进 state_dict、随设备搬、不进
    parameters()，优化器不会更新它。

第 3 处：AddNorm 的 dropout 位置错了。
    写成 self.ln(self.dropout(Y + X)) 时，dropout 会把残差 X 一起丢掉。训练时
    dropout=1 输出恒为 LayerNorm(0)，残差支路失效。正确写法是
    self.ln(self.dropout(Y) + X)：只有子层输出 Y 过 dropout。
"""


if __name__ == "__main__":
    torch.manual_seed(0)
    X = torch.arange(16, dtype=torch.float32).reshape(2, 2, 4)
    print("T1 transpose_qkv:", transpose_qkv(X, 2).shape)
    print("T1 还原:", torch.equal(transpose_output(transpose_qkv(X, 2), 2), X))

    attn = MultiHeadAttention(6, 4, 7, 8, 2, 0.0)
    attn.eval()
    queries = torch.randn(2, 3, 4)
    keys = torch.randn(2, 5, 6)
    values = torch.randn(2, 5, 7)
    print("T2 输出:", attn(queries, keys, values).shape)
    print("T2 掩码:", attn(queries, keys, values, torch.tensor([3, 4])).shape)

    pe = PositionalEncoding(4, 0.0, max_len=10)
    pe.eval()
    print("T3 P:", pe.P.shape, "前三个位置:")
    print(pe.P[0, :3])

    ffn = PositionWiseFFN(4, 8, 6)
    ffn.eval()
    print("T4 FFN:", ffn(torch.randn(2, 3, 4)).shape)
    blk = EncoderBlock(8, 16, 2, 0.0)
    blk.eval()
    print("T4 EncoderBlock:", blk(torch.randn(2, 5, 8), torch.tensor([3, 4])).shape)

"""
def masked_softmax(X, valid_lens):
    if valid_lens is None:
        return F.softmax(X, dim=-1)
    shape = X.shape
    if valid_lens.dim() == 1:
        valid_lens = torch.repeat_interleave(valid_lens, shape[1])
    else:
        valid_lens = valid_lens.reshape(-1)
    mask = (torch.arange(shape[-1])[None, :] < valid_lens[:, None])
    X = X.reshape(-1, shape[-1]).masked_fill(~mask, float("-inf"))用1e6 否则反传变成nan即使乘0.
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
        features = torch.tanh(q + k)没有增加维度的广播
        scores = self.w_v(features).squeeze(-1)
        return torch.bmm(F.softmax(scores, dim=-1), values)


class DotProductAttention(nn.Module):
    def forward(self, queries, keys, values):
        scores = torch.bmm(queries, keys.transpose(1, 2))没有除以sqrt d
        return torch.bmm(F.softmax(scores, dim=-1), values)
"""

import torch
import torch.nn as nn


def sequence_mask(x: torch.Tensor, valid_len: torch.Tensor,
                  value: float = 0.0) -> torch.Tensor:
    """把 X 每行第 valid_len[i] 位之后填成 value。X 形状 (n, m)。"""
    mask = torch.arange(x.shape[-1])[None, :] >= valid_len[:, None]
    return x.masked_fill(mask, value)


def masked_softmax(x: torch.Tensor, valid_lens: torch.Tensor | None
                   ) -> torch.Tensor:
    """在最后一维做 softmax，按 valid_lens 掩蔽。

    X 形状 (batch, n, m)。
    valid_lens：None / (batch,) / (batch, n)。
    """
    shape = x.shape
    if valid_lens is None:
        return x.softmax(dim=-1)
    if len(valid_lens.shape) < 2:
        valid_lens = torch.repeat_interleave(valid_lens, x.shape[1])
    valid_lens = valid_lens.reshape(-1)
    x = x.reshape(-1, x.shape[-1])
    return (sequence_mask(x, valid_lens, -1e6).softmax(dim=-1)).reshape(shape)


class AdditiveAttention(nn.Module):
    def __init__(self, key_size: int, query_size: int, num_hiddens: int) -> None:
        """三个无偏置的 Linear：W_q、W_k、w_v。"""
        super().__init__()
        self.w_q = nn.Linear(query_size, num_hiddens, bias=False)
        self.w_k = nn.Linear(key_size, num_hiddens, bias=False)
        self.w_v = nn.Linear(num_hiddens, 1, bias=False)
        self.attention_weights = None

    def forward(self, queries: torch.Tensor, keys: torch.Tensor,
                values: torch.Tensor, valid_lens: torch.Tensor | None = None
                ) -> torch.Tensor:
        """queries: (batch, n_q, q)  keys: (batch, n_k, k)  values: (batch, n_k, v)

        返回 (batch, n_q, v)，并把权重存进 self.attention_weights。
        """
        q = self.w_q(queries)
        k = self.w_k(keys)
        ret = masked_softmax(
            (
                self.w_v(torch.tanh(q[:, :, None, :] + k[:, None, :, :]))
                .squeeze(-1)
            ), valid_lens)
        self.attention_weights = ret
        return ret @ values


class DotProductAttention(nn.Module):
    def __init__(self, dropout: float = 0.0) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.attention_weights = None


    def forward(self, queries: torch.Tensor, keys: torch.Tensor,
                values: torch.Tensor, valid_lens: torch.Tensor | None = None
                ) -> torch.Tensor:
        """queries: (batch, n_q, d)  keys: (batch, n_k, d)  values: (batch, n_k, v)

        返回 (batch, n_q, v)，并把权重存进 self.attention_weights。
        """
        ret = masked_softmax(queries @ keys.mT / (keys.shape[-1] ** 0.5), valid_lens)
        ret = self.dropout(ret)
        self.attention_weights = ret
        return ret @ values


def nadaraya_watson(queries: torch.Tensor, keys: torch.Tensor,
                    values: torch.Tensor, w: float = 1.0
                    ) -> tuple[torch.Tensor, torch.Tensor]:
    """queries: (batch, n_q)  keys: (batch, n_k)  values: (batch, n_k)

    返回 (输出 (batch, n_q), 注意力权重 (batch, n_q, n_k))。
    """
    queries = queries.unsqueeze(2)
    keys = keys.unsqueeze(1)
    minu = queries - keys
    pts = -0.5 * w**2 * minu**2
    pts = pts.softmax(dim=-1)
    return ((pts @ values.unsqueeze(1).mT).sum(-1), pts)

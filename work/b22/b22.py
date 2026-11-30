"""
class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_size, num_hiddens):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.rnn = nn.GRU(embed_size, num_hiddens)

    def forward(self, X):
        return self.rnn(self.embedding(X))[0] 题目不清楚。

class Decoder(nn.Module):
    def init_state(self, enc_state):
        return enc_state 没有断开计算图 显存持续占用不能释放

def beam_search(step_fn, init_state, beam_size, max_len, bos, eos, alpha=0.75):
    candidates = [([], 1.0, init_state)]
    for _ in range(max_len):
        new_candidates = []
        for tokens, score, state in candidates:
            prev = tokens[-1] if tokens else bos
            probs, new_state = step_fn(prev, state)
            for idx in range(probs.size(0)):
                new_tokens = tokens + [idx]
                new_score = score * probs[idx].item() 加而非乘
                new_candidates.append((new_tokens, new_score, new_state))
        new_candidates.sort(key=lambda c: c[1], reverse=True)
        candidates = new_candidates[:beam_size]
    best = candidates[0]
    return best[0], best[1] / (len(best[0]) ** alpha)
"""

from typing import Any, Callable

import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(
        self, vocab_size: int, embed_size: int, num_hiddens: int, num_layers: int = 1
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.rnn = nn.GRU(embed_size, num_hiddens, num_layers)

    def forward(
        self, X: torch.Tensor, state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ex = self.embedding(X)
        return self.rnn(ex, state)


class Decoder(nn.Module):
    def __init__(
        self, vocab_size: int, embed_size: int, num_hiddens: int, num_layers: int = 1
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.rnn = nn.GRU(embed_size, num_hiddens, num_layers)
        self.dense = nn.Linear(num_hiddens, vocab_size)

    def init_state(self, enc_state: torch.Tensor) -> torch.Tensor:
        return enc_state.detach()

    def forward(
        self, X: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ex = self.embedding(X)
        out, h_n = self.rnn(ex, state)
        out = self.dense(out)
        return (out, h_n)


class Seq2Seq(nn.Module):
    def __init__(self, encoder: Encoder, decoder: Decoder) -> None:
        super().__init__()
        self.enc = encoder
        self.dec = decoder

    def forward(
        self,
        enc_X: torch.Tensor,
        dec_X: torch.Tensor,
        enc_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ex, estate = self.enc(enc_X, enc_state)
        estaten = self.dec.init_state(estate)
        return self.dec(dec_X, estaten)


def beam_search(
    step_fn: Callable[..., Any],
    init_state: Any,
    beam_size: int,
    max_len: int,
    bos_token: int,
    eos_token: int,
    alpha: float = 0.75,
) -> tuple[list[int], float]:
    act = [
        {
            "tok": [],
            "sco": 0.0,
            "sta": init_state,
            "lst": bos_token,
        }
    ]
    cpd = []
    for _ in range(max_len):
        if not act:
            break
        nact = []
        for now in act:
            log_probs, next_state = step_fn(now["lst"], now["sta"])
            for token, lp in enumerate(log_probs):
                if token == eos_token:
                    sco = now["sco"] + lp
                    lens = max(len(now["tok"]), 1)  # pyright: ignore[reportArgumentType]
                    norm = sco / (lens**alpha)
                    cpd.append(
                        {
                            "tok": now["tok"],
                            "sco": sco,
                            "sta": None,
                            "lst": token,
                            "norm": norm,
                        }
                    )
                else:
                    nact.append(
                        {
                            "tok": now["tok"] + [token],  # pyright: ignore[reportOperatorIssue]
                            "sco": now["sco"] + lp,
                            "sta": next_state,
                            "lst": token,
                        }
                    )
        nact.sort(key=lambda c: c["sco"], reverse=True)
        act = nact[:beam_size]
    if cpd:
        cpd.sort(key=lambda c: c["norm"], reverse=True)
        return (cpd[0]["tok"], cpd[0]["norm"])
    elif not act:
        return [], 0.0
    else:
        for now in act:
            lens = max(len(now["tok"]), 1)  # pyright: ignore[reportArgumentType]
            now["norm"] = now["sco"] / (lens**alpha)
        act.sort(key=lambda c: c["norm"], reverse=True)
        return (act[0]["tok"], act[0]["norm"])  # pyright: ignore[reportReturnType]

"""B24 验收断言。用法: python3 tools/check_b24.py solutions/b24/b24.py

读取实现文件并验证 exercises/b24/code.md 里的 T1-T4。
"""

import importlib.util
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
USER_FILE = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "work" / "b24" / "b24.py"

_failures: list[str] = []
_passed: list[str] = []

# 加载用户模块前把 F.scaled_dot_product_attention 包一层，用来确认 T2 确实调用了它。
_ORIGINAL_SDPA = F.scaled_dot_product_attention
_sdpa_calls = [0]


def _counting_sdpa(*args, **kwargs):
    _sdpa_calls[0] += 1
    return _ORIGINAL_SDPA(*args, **kwargs)


F.scaled_dot_product_attention = _counting_sdpa


def case(name: str):
    def deco(fn):
        try:
            fn()
        except AssertionError as exc:
            _failures.append(f"{name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            _failures.append(f"{name}: 意外异常 {type(exc).__name__}: {exc}")
        else:
            _passed.append(name)
        return fn

    return deco


def load_user_module():
    if not USER_FILE.exists():
        print(f"找不到 {USER_FILE}")
        print("先照着 exercises/b24/code.md 把实现写在那里。")
        sys.exit(2)
    spec = importlib.util.spec_from_file_location("b24_user", USER_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ref_mha(mha: nn.Module, queries: torch.Tensor, keys: torch.Tensor,
             values: torch.Tensor,
             valid_lens: torch.Tensor | None = None) -> torch.Tensor:
    """独立的 4D 参考实现：不经过 transpose_qkv，直接按头拆开算。"""
    b, n_q, _ = queries.shape
    n_k = keys.shape[1]
    h = mha.num_heads
    p = mha.w_q.out_features
    d_head = p // h
    with torch.no_grad():
        q = mha.w_q(queries).reshape(b, n_q, h, d_head).permute(0, 2, 1, 3)
        k = mha.w_k(keys).reshape(b, n_k, h, d_head).permute(0, 2, 1, 3)
        v = mha.w_v(values).reshape(b, n_k, h, d_head).permute(0, 2, 1, 3)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_head)
        if valid_lens is not None:
            positions = torch.arange(n_k, device=queries.device)
            if valid_lens.dim() == 1:
                mask = positions[None, None, None, :] < valid_lens[:, None, None, None]
            else:
                mask = positions[None, None, None, :] < valid_lens[:, None, :, None]
            scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        out = weights @ v
        out = out.permute(0, 2, 1, 3).reshape(b, n_q, p)
        return mha.w_o(out)


def main() -> int:
    mod = load_user_module()

    # ---------------- T1 ----------------

    @case("T1 transpose_qkv：拆头后的行与列")
    def _t1a():
        X = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        out = mod.transpose_qkv(X, 2)
        assert tuple(out.shape) == (4, 3, 2), (
            f"形状应为 (batch*num_heads, n, p/num_heads)=(4,3,2)，得到 {tuple(out.shape)}"
        )
        want = torch.tensor([
            [[0.0, 1.0], [4.0, 5.0], [8.0, 9.0]],
            [[2.0, 3.0], [6.0, 7.0], [10.0, 11.0]],
            [[12.0, 13.0], [16.0, 17.0], [20.0, 21.0]],
            [[14.0, 15.0], [18.0, 19.0], [22.0, 23.0]],
        ])
        assert torch.allclose(out, want), (
            f"拆头结果不对，得到 {out.tolist()}。检查 reshape、permute、reshape 的顺序"
        )

    @case("T1 transpose_qkv：任意 n 与头数")
    def _t1b():
        torch.manual_seed(0)
        X = torch.randn(2, 5, 6)
        out = mod.transpose_qkv(X, 3)
        assert tuple(out.shape) == (6, 5, 2), (
            f"形状应为 (6,5,2)，得到 {tuple(out.shape)}"
        )
        # 第 b*3+i 行是 X[b, :, i*2:(i+1)*2]
        for b in range(2):
            for i in range(3):
                want = X[b, :, i * 2:(i + 1) * 2]
                got = out[b * 3 + i]
                assert torch.allclose(got, want), (
                    f"第 {b * 3 + i} 行应取 batch {b} 的第 {i} 个头"
                )

    @case("T1 transpose_output：逆操作与批内顺序")
    def _t1c():
        X = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        back = mod.transpose_output(mod.transpose_qkv(X, 2), 2)
        assert tuple(back.shape) == (2, 3, 4), (
            f"还原后形状应为 (2,3,4)，得到 {tuple(back.shape)}"
        )
        assert torch.allclose(back, X), "transpose_output 应当还原 transpose_qkv 的输入"
        Y = torch.arange(16, dtype=torch.float32).reshape(4, 2, 2)
        out = mod.transpose_output(Y, 2)
        want = torch.tensor([
            [[0.0, 1.0, 4.0, 5.0], [2.0, 3.0, 6.0, 7.0]],
            [[8.0, 9.0, 12.0, 13.0], [10.0, 11.0, 14.0, 15.0]],
        ])
        assert tuple(out.shape) == (2, 2, 4), (
            f"形状应为 (2,2,4)，得到 {tuple(out.shape)}"
        )
        assert torch.allclose(out, want), (
            f"合并结果不对，得到 {out.tolist()}。第 b*2+i 行应并到 batch b 的第 i 段"
        )

    @case("T1 不可整除时抛 ValueError")
    def _t1d():
        try:
            mod.transpose_qkv(torch.zeros(2, 3, 5), 2)
        except ValueError:
            pass
        else:
            raise AssertionError("p=5 不能被 num_heads=2 整除时应当抛 ValueError")
        try:
            mod.transpose_output(torch.zeros(5, 3, 2), 2)
        except ValueError:
            pass
        else:
            raise AssertionError("第 0 维为 5 不能被 num_heads=2 整除时应当抛 ValueError")
        for bad_h in (0, -1):
            for fn in (mod.transpose_qkv, mod.transpose_output):
                try:
                    fn(torch.zeros(2, 3, 4), bad_h)
                except ValueError:
                    pass
                else:
                    raise AssertionError(
                        f"num_heads={bad_h} 不是正整数时 {fn.__name__} 应当抛 ValueError"
                    )

    # ---------------- T2 ----------------

    @case("T2 形状与属性")
    def _t2a():
        torch.manual_seed(0)
        mha = mod.MultiHeadAttention(
            key_size=6, query_size=4, value_size=7,
            num_hiddens=8, num_heads=2, dropout=0.0,
        )
        mha.eval()
        assert mha.num_heads == 2, f"num_heads 应为 2，得到 {mha.num_heads}"
        for name in ("w_q", "w_k", "w_v", "w_o"):
            layer = getattr(mha, name, None)
            assert isinstance(layer, nn.Linear), (
                f"self.{name} 应当是 nn.Linear，得到 {type(layer).__name__}"
            )
        assert mha.w_q.in_features == 4 and mha.w_q.out_features == 8, (
            "w_q 应为 Linear(4, 8)"
        )
        assert mha.w_k.in_features == 6 and mha.w_k.out_features == 8, (
            "w_k 应为 Linear(6, 8)"
        )
        assert mha.w_v.in_features == 7 and mha.w_v.out_features == 8, (
            "w_v 应为 Linear(7, 8)"
        )
        assert mha.w_o.in_features == 8 and mha.w_o.out_features == 8, (
            "w_o 应为 Linear(8, 8)"
        )
        assert mha.w_q.bias is None, "bias 的默认值应为 False"
        queries = torch.randn(2, 3, 4)
        keys = torch.randn(2, 5, 6)
        values = torch.randn(2, 5, 7)
        out = mha(queries, keys, values)
        assert tuple(out.shape) == (2, 3, 8), (
            f"输出形状应为 (batch, n_q, num_hiddens)=(2,3,8)，得到 {tuple(out.shape)}"
        )
        out = mha(queries, keys, values, torch.tensor([3, 4]))
        assert tuple(out.shape) == (2, 3, 8), (
            f"带 valid_lens 时输出形状应为 (2,3,8)，得到 {tuple(out.shape)}"
        )

    @case("T2 与参考实现一致：valid_lens=None")
    def _t2b():
        torch.manual_seed(1)
        mha = mod.MultiHeadAttention(
            key_size=6, query_size=4, value_size=7,
            num_hiddens=8, num_heads=2, dropout=0.0,
        )
        mha.eval()
        queries = torch.randn(2, 3, 4)
        keys = torch.randn(2, 5, 6)
        values = torch.randn(2, 5, 7)
        out = mha(queries, keys, values)
        want = _ref_mha(mha, queries, keys, values)
        assert torch.allclose(out, want, atol=1e-5), (
            f"与参考实现最大差 {(out - want).abs().max().item():.6f}。"
            "检查拆头、拼头、缩放与 W_o 的顺序"
        )

    @case("T2 valid_lens 一维：数值、解码步与掩蔽")
    def _t2c():
        torch.manual_seed(2)
        mha = mod.MultiHeadAttention(
            key_size=6, query_size=4, value_size=7,
            num_hiddens=8, num_heads=2, dropout=0.0,
        )
        mha.eval()
        queries = torch.randn(2, 3, 4)
        keys = torch.randn(2, 5, 6)
        values = torch.randn(2, 5, 7)
        valid = torch.tensor([3, 4])
        out = mha(queries, keys, values, valid)
        want = _ref_mha(mha, queries, keys, values, valid)
        assert torch.allclose(out, want, atol=1e-5), (
            f"与参考实现最大差 {(out - want).abs().max().item():.6f}。"
            "检查一维 valid_lens 是否被重复为每个头各一份"
        )
        # n_q=1：解码一步，掩码要能广播
        out1 = mha(queries[:, :1], keys, values, valid)
        want1 = _ref_mha(mha, queries[:, :1], keys, values, valid)
        assert tuple(out1.shape) == (2, 1, 8), (
            f"n_q=1 时输出形状应为 (2,1,8)，得到 {tuple(out1.shape)}"
        )
        assert torch.allclose(out1, want1, atol=1e-5), "n_q=1 时与参考实现不一致"
        # 被掩蔽的键和值无论怎么改都不应影响输出
        keys2 = keys.clone()
        values2 = values.clone()
        for i in range(2):
            keys2[i, valid[i]:] = 100.0
            values2[i, valid[i]:] = -100.0
        out2 = mha(queries, keys2, values2, valid)
        assert torch.allclose(out, out2, atol=1e-5), (
            "改动被掩蔽位置的键与值后输出变了。检查掩码方向：True 才能被看，"
            "下标的无效位置停在 valid_lens 之后"
        )

    @case("T2 valid_lens 二维：数值、头间顺序与掩蔽")
    def _t2d():
        torch.manual_seed(3)
        mha = mod.MultiHeadAttention(
            key_size=6, query_size=4, value_size=7,
            num_hiddens=8, num_heads=4, dropout=0.0,
        )
        mha.eval()
        queries = torch.randn(2, 4, 4)
        keys = torch.randn(2, 6, 6)
        values = torch.randn(2, 6, 7)
        valid = torch.tensor([[1, 3, 6, 2], [2, 4, 5, 1]])
        out = mha(queries, keys, values, valid)
        want = _ref_mha(mha, queries, keys, values, valid)
        assert torch.allclose(out, want, atol=1e-5), (
            f"与参考实现最大差 {(out - want).abs().max().item():.6f}。"
            "检查二维 valid_lens 的行对应查询、并按 repeat_interleave 分给各头"
        )
        # 样本 0 的 query 0 有效长度是 1，改 key/value 的第 2..6 位不应影响它
        keys2 = keys.clone()
        values2 = values.clone()
        keys2[0, 1:] = 100.0
        values2[0, 1:] = -100.0
        out2 = mha(queries, keys2, values2, valid)
        assert torch.allclose(out[0, 0], out2[0, 0], atol=1e-5), (
            "样本 0 的 query 0 有效长度只有 1，未来位置的值不该影响它"
        )
        # 样本 1 的 query 1 有效长度是 4，改第 5 位之后不应影响它
        keys3 = keys.clone()
        values3 = values.clone()
        keys3[1, 4:] = 100.0
        values3[1, 4:] = -100.0
        out3 = mha(queries, keys3, values3, valid)
        assert torch.allclose(out[1, 1], out3[1, 1], atol=1e-5), (
            "样本 1 的 query 1 有效长度是 4，第 5 位之后的值不该影响它"
        )

    @case("T2 因果掩码：二维 dec_valid_lens 不泄漏未来")
    def _t2e():
        torch.manual_seed(4)
        mha = mod.MultiHeadAttention(
            key_size=8, query_size=8, value_size=8,
            num_hiddens=8, num_heads=2, dropout=0.0,
        )
        mha.eval()
        X = torch.randn(2, 4, 8)
        dec_valid = torch.arange(1, 5).repeat(2, 1)
        out = mha(X, X, X, dec_valid)
        assert tuple(out.shape) == (2, 4, 8), (
            f"自注意力输出形状应为 (2,4,8)，得到 {tuple(out.shape)}"
        )
        for t in range(4):
            X2 = X.clone()
            X2[:, t + 1:, :] = 50.0
            out2 = mha(X2, X2, X2, dec_valid)
            assert torch.allclose(out[:, :t + 1], out2[:, :t + 1], atol=1e-5), (
                f"改动位置 {t + 1} 之后的输入后，位置 0..{t} 的输出变了。"
                "因果掩码应让 query t 只看 key 0..t"
            )

    @case("T2 单次 SDPA 调用与 dropout 的训练/推理行为")
    def _t2f():
        torch.manual_seed(5)
        mha = mod.MultiHeadAttention(
            key_size=8, query_size=8, value_size=8,
            num_hiddens=8, num_heads=2, dropout=0.5,
        )
        queries = torch.randn(2, 4, 8)
        keys = torch.randn(2, 6, 8)
        values = torch.randn(2, 6, 8)
        mha.eval()
        before = _sdpa_calls[0]
        out1 = mha(queries, keys, values)
        used = _sdpa_calls[0] - before
        assert used == 1, (
            f"一次前向应只调用一次 F.scaled_dot_product_attention，实际 {used} 次。"
            "所有头应并进批量维后一次算完"
        )
        out2 = mha(queries, keys, values)
        assert torch.allclose(out1, out2, atol=1e-6), (
            "eval 模式下两次前向的输出应当相同。检查 eval 时是否仍把 dropout_p 传给 SDPA"
        )
        mha.train()
        out3 = mha(queries, keys, values)
        out4 = mha(queries, keys, values)
        assert not torch.allclose(out3, out4, atol=1e-6), (
            "train 模式下 dropout=0.5 时两次前向应不同。检查有没有把 dropout_p 传给 SDPA"
        )
        mha0 = mod.MultiHeadAttention(
            key_size=8, query_size=8, value_size=8,
            num_hiddens=8, num_heads=2, dropout=0.0,
        )
        mha0.train()
        a = mha0(queries, keys, values)
        b = mha0(queries, keys, values)
        assert torch.allclose(a, b, atol=1e-6), "dropout=0 时 train 模式也应当确定"

    @case("T2 dropout 作用在注意力权重上：p=1 只留 w_o 的偏置")
    def _t2g():
        torch.manual_seed(6)
        mha = mod.MultiHeadAttention(
            key_size=8, query_size=8, value_size=8,
            num_hiddens=8, num_heads=2, dropout=1.0, bias=True,
        )
        queries = torch.randn(2, 4, 8)
        keys = torch.randn(2, 6, 8)
        values = torch.randn(2, 6, 8)
        mha.train()
        out = mha(queries, keys, values)
        assert mha.w_o.bias is not None, "bias=True 时 w_o 应当有偏置"
        want = mha.w_o.bias.detach().expand_as(out)
        assert torch.allclose(out, want, atol=1e-6), (
            "dropout=1 时注意力权重应全部丢弃，输出应等于 w_o 的偏置。"
            "检查 dropout 是否作用在注意力权重上，以及 w_o 是否在 dropout 之后"
        )
        mha.eval()
        out_eval = mha(queries, keys, values)
        assert not torch.allclose(out_eval, want, atol=1e-6), (
            "eval 模式不该丢注意力权重，输出不应只剩偏置"
        )
        want_eval = _ref_mha(mha, queries, keys, values)
        assert torch.allclose(out_eval, want_eval, atol=1e-5), (
            "eval 模式应与参考实现一致"
        )

    @case("T2 偏置、参数量与不可整除的头数")
    def _t2h():
        torch.manual_seed(7)
        mha = mod.MultiHeadAttention(
            key_size=6, query_size=4, value_size=7,
            num_hiddens=8, num_heads=2, dropout=0.0, bias=False,
        )
        for name in ("w_q", "w_k", "w_v", "w_o"):
            assert getattr(mha, name).bias is None, f"bias=False 时 {name} 不应有偏置"
        n_params = sum(p.numel() for p in mha.parameters())
        want = 8 * (4 + 6 + 7) + 8 * 8
        assert n_params == want, (
            f"bias=False 时参数量应为 {want}，得到 {n_params}"
        )
        mha_b = mod.MultiHeadAttention(
            key_size=6, query_size=4, value_size=7,
            num_hiddens=8, num_heads=2, dropout=0.0, bias=True,
        )
        for name in ("w_q", "w_k", "w_v", "w_o"):
            assert getattr(mha_b, name).bias is not None, (
                f"bias=True 时 {name} 应有偏置"
            )
        n_b = sum(p.numel() for p in mha_b.parameters())
        assert n_b == want + 4 * 8, (
            f"bias=True 时参数量应为 {want + 4 * 8}，得到 {n_b}"
        )
        try:
            mod.MultiHeadAttention(
                key_size=8, query_size=8, value_size=8,
                num_hiddens=6, num_heads=4, dropout=0.0,
            )
        except ValueError:
            pass
        else:
            raise AssertionError("num_hiddens=6 不能被 num_heads=4 整除时应当抛 ValueError")
        for bad_h in (0, -1):
            try:
                mod.MultiHeadAttention(
                    key_size=8, query_size=8, value_size=8,
                    num_hiddens=8, num_heads=bad_h, dropout=0.0,
                )
            except ValueError:
                pass
            else:
                raise AssertionError(
                    f"num_heads={bad_h} 不是正整数时应当抛 ValueError"
                )

    # ---------------- T3 ----------------

    @case("T3 P 是 buffer，不是参数")
    def _t3a():
        pe = mod.PositionalEncoding(4, 0.0, max_len=10)
        assert isinstance(pe.dropout, nn.Dropout), (
            f"self.dropout 应当是 nn.Dropout，得到 {type(pe.dropout).__name__}"
        )
        buffers = dict(pe.named_buffers())
        assert "P" in buffers, (
            "P 应当用 register_buffer 注册成 buffer；named_buffers() 里找不到 P"
        )
        assert "P" not in dict(pe.named_parameters()), "P 不该是可训练参数"
        assert "P" in pe.state_dict(), "P 应当出现在 state_dict() 里"
        assert list(pe.parameters()) == [], "位置编码类不应有可训练参数"
        assert pe.P.requires_grad is False, "P 不应需要梯度"
        assert pe.P.dtype == torch.float32, (
            f"P 的 dtype 应为 torch.float32，得到 {pe.P.dtype}"
        )
        assert tuple(pe.P.shape) == (1, 10, 4), (
            f"P 形状应为 (1, max_len, 4)=(1,10,4)，得到 {tuple(pe.P.shape)}"
        )
        # 默认 max_len=1000
        pe_default = mod.PositionalEncoding(4, 0.0)
        assert tuple(pe_default.P.shape) == (1, 1000, 4), (
            f"max_len 默认 1000 时 P 形状应为 (1,1000,4)，得到 {tuple(pe_default.P.shape)}"
        )
        # 保存再读回
        pe2 = mod.PositionalEncoding(4, 0.0, max_len=10)
        pe2.load_state_dict(pe.state_dict())
        assert torch.allclose(pe2.P, pe.P), "state_dict 读回后 P 应与原来相同"

    @case("T3 P 的数值：d=4 前三个位置与 d=8 的公式")
    def _t3b():
        pe = mod.PositionalEncoding(4, 0.0, max_len=10)
        want = torch.tensor([
            [0.000000, 1.000000, 0.000000, 1.000000],
            [0.841471, 0.540302, 0.010000, 0.999950],
            [0.909297, -0.416147, 0.019999, 0.999800],
        ])
        got = pe.P[0, :3]
        assert torch.allclose(got, want, atol=1e-5), (
            f"d=4 的前三个位置不对，得到 {got.tolist()}"
        )
        d = 8
        pe8 = mod.PositionalEncoding(d, 0.0, max_len=20)
        position = torch.arange(20, dtype=torch.float32).reshape(-1, 1)
        div = torch.pow(10000.0, torch.arange(0, d, 2, dtype=torch.float32) / d)
        grid = position / div
        ref = torch.zeros((1, 20, d))
        ref[:, :, 0::2] = torch.sin(grid)
        ref[:, :, 1::2] = torch.cos(grid)
        assert torch.allclose(pe8.P, ref, atol=1e-5), (
            "d=8 的 P 与公式不一致。检查 0::2 / 1::2 与 div_term 的计算"
        )

    @case("T3 前向：eval 加位置编码与广播")
    def _t3c():
        torch.manual_seed(0)
        pe = mod.PositionalEncoding(4, 0.5, max_len=10)
        pe.eval()
        X = torch.randn(2, 3, 4)
        out = pe(X)
        assert tuple(out.shape) == (2, 3, 4), (
            f"输出形状应为 (2,3,4)，得到 {tuple(out.shape)}"
        )
        want = X + pe.P[:, :3, :]
        assert torch.allclose(out, want, atol=1e-6), (
            "eval 时输出应等于 X + P[:, :n, :]；检查 dropout 是否在 eval 下行为了恒等"
        )
        # 同一位置在不同样本里加的是同一行 P
        X2 = X[:1].repeat(2, 1, 1)
        out2 = pe(X2)
        assert torch.allclose(out2[0], out2[1]), "同一输入在两个样本里的输出应相同"
        assert torch.allclose(out2[0], X[0] + pe.P[0, :3, :], atol=1e-6), (
            "位置编码应广播到批量维"
        )

    @case("T3 dropout：train 随机、p=1 归零、eval 不变")
    def _t3d():
        torch.manual_seed(1)
        X = torch.randn(2, 3, 4)
        pe = mod.PositionalEncoding(4, 0.5, max_len=10)
        pe.train()
        out1 = pe(X)
        out2 = pe(X)
        assert not torch.allclose(out1, out2, atol=1e-6), (
            "train 模式下 dropout=0.5 时两次前向应不同"
        )
        pe1 = mod.PositionalEncoding(4, 1.0, max_len=10)
        pe1.train()
        out_zero = pe1(X)
        assert torch.allclose(out_zero, torch.zeros_like(X), atol=1e-6), (
            "train 且 dropout=1 时输出应为全 0；检查前向是否调用了 self.dropout"
        )
        pe1.eval()
        out_eval = pe1(X)
        want = X + pe1.P[:, :3, :]
        assert torch.allclose(out_eval, want, atol=1e-6), (
            "eval 且 dropout=1 时输出应为 X + P[:, :n, :]"
        )

    @case("T3 超过 max_len 时报错")
    def _t3e():
        pe = mod.PositionalEncoding(4, 0.0, max_len=5)
        pe.eval()
        X = torch.zeros(1, 6, 4)
        try:
            pe(X)
        except (RuntimeError, ValueError):
            pass
        else:
            raise AssertionError("序列长度 6 超过 max_len=5 时应当报错")
        # 正好 max_len 可以
        out = pe(torch.zeros(1, 5, 4))
        assert tuple(out.shape) == (1, 5, 4), "长度为 max_len 时应正常输出"
        try:
            mod.PositionalEncoding(5, 0.0, max_len=10)
        except ValueError:
            pass
        else:
            raise AssertionError("num_hiddens=5 是奇数时应当抛 ValueError")

    # ---------------- T4 ----------------

    @case("T4 AddNorm：eval 公式与属性")
    def _t4a():
        torch.manual_seed(0)
        an = mod.AddNorm(6, 0.5)
        an.eval()
        assert isinstance(an.dropout, nn.Dropout), (
            f"self.dropout 应当是 nn.Dropout，得到 {type(an.dropout).__name__}"
        )
        assert isinstance(an.ln, nn.LayerNorm), (
            f"self.ln 应当是 nn.LayerNorm，得到 {type(an.ln).__name__}"
        )
        assert an.dropout.p == 0.5, (
            f"AddNorm 的 dropout 应使用传入概率 0.5，得到 p={an.dropout.p}。"
            "检查是否把 self.dropout 硬写成了 nn.Dropout(1.0) 或其他常数"
        )
        assert tuple(an.ln.normalized_shape) == (6,), (
            f"LayerNorm 的 normalized_shape 应为 (6,)，得到 {an.ln.normalized_shape}"
        )
        X = torch.randn(2, 3, 6)
        Y = torch.randn(2, 3, 6)
        out = an(X, Y)
        assert tuple(out.shape) == (2, 3, 6), (
            f"输出形状应为 (2,3,6)，得到 {tuple(out.shape)}"
        )
        want = F.layer_norm(Y + X, (6,), eps=1e-5)
        assert torch.allclose(out, want, atol=1e-5), (
            f"eval 时应等于 LayerNorm(Y + X)，最大差 {(out - want).abs().max().item():.6f}"
        )
        # tuple 形式的 normalized_shape 与多维归一化
        an2 = mod.AddNorm((3, 6), 0.0)
        an2.eval()
        X2 = torch.randn(2, 3, 6)
        Y2 = torch.randn(2, 3, 6)
        out2 = an2(X2, Y2)
        want2 = F.layer_norm(Y2 + X2, (3, 6), eps=1e-5)
        assert torch.allclose(out2, want2, atol=1e-5), (
            "normalized_shape 应当原样传给 nn.LayerNorm"
        )

    @case("T4 AddNorm：dropout 只作用在 Y 上")
    def _t4b():
        torch.manual_seed(1)
        X = torch.randn(2, 3, 4)
        Y = torch.randn(2, 3, 4)
        an = mod.AddNorm(4, 1.0)
        an.train()
        out = an(X, Y)
        want = F.layer_norm(X, (4,), eps=1e-5)
        assert torch.allclose(out, want, atol=1e-5), (
            "train 且 dropout=1 时 Dropout(Y)=0，输出应等于 LayerNorm(X)。"
            "检查 dropout 是否只作用在子层输出 Y 上，没有把残差 X 一起丢掉"
        )
        an.eval()
        out_eval = an(X, Y)
        want_eval = F.layer_norm(Y + X, (4,), eps=1e-5)
        assert torch.allclose(out_eval, want_eval, atol=1e-5), (
            "eval 时 dropout 应为恒等，输出应等于 LayerNorm(Y + X)"
        )

    @case("T4 PositionWiseFFN：形状、属性与逐位置")
    def _t4c():
        torch.manual_seed(2)
        ffn = mod.PositionWiseFFN(4, 8, 6)
        ffn.eval()
        assert isinstance(ffn.dense1, nn.Linear), "self.dense1 应当是 nn.Linear"
        assert isinstance(ffn.relu, nn.ReLU), "self.relu 应当是 nn.ReLU"
        assert isinstance(ffn.dense2, nn.Linear), "self.dense2 应当是 nn.Linear"
        assert ffn.dense1.in_features == 4 and ffn.dense1.out_features == 8
        assert ffn.dense2.in_features == 8 and ffn.dense2.out_features == 6
        X = torch.randn(2, 3, 4)
        out = ffn(X)
        assert tuple(out.shape) == (2, 3, 6), (
            f"输出形状应为 (2,3,6)，得到 {tuple(out.shape)}"
        )
        with torch.no_grad():
            want = ffn.dense2(ffn.relu(ffn.dense1(X)))
        assert torch.allclose(out, want, atol=1e-6), "FFN 与 dense2(relu(dense1(X))) 不一致"
        # 同一向量放在不同位置，输出相同
        v = torch.randn(4)
        X_same = v.reshape(1, 1, 4).repeat(2, 5, 1)
        out_same = ffn(X_same)
        for i in range(5):
            assert torch.allclose(out_same[0, i], out_same[0, 0]), (
                "同一个向量在不同位置应得到相同输出；FFN 是逐位置作用的"
            )
        assert torch.allclose(out_same[1, 0], out_same[0, 0]), (
            "不同样本的同一位置应得到相同输出；FFN 不跨样本混合"
        )

    @case("T4 PositionWiseFFN：ReLU 真的生效")
    def _t4d():
        torch.manual_seed(3)
        ffn = mod.PositionWiseFFN(4, 8, 6)
        ffn.eval()
        # 把第一层的权重清零、偏置设为 -1：Linear 输出恒为 -1，ReLU 后应为 0。
        with torch.no_grad():
            ffn.dense1.weight.zero_()
            ffn.dense1.bias.fill_(-1.0)
        X = torch.randn(2, 3, 4)
        out = ffn(X)
        want = ffn.dense2.bias.detach().expand_as(out)
        assert torch.allclose(out, want, atol=1e-6), (
            "第一层输出恒为 -1 时，ReLU 后应为 0，FFN 输出应等于第二层的偏置。"
            "检查前向有没有过 ReLU"
        )

    @case("T4 EncoderBlock：属性、形状与手工串联")
    def _t4e():
        torch.manual_seed(4)
        p, ffn_h, h = 8, 16, 2
        blk = mod.EncoderBlock(p, ffn_h, h, 0.0)
        blk.eval()
        for name, cls in (
            ("attention", mod.MultiHeadAttention),
            ("addnorm1", mod.AddNorm),
            ("ffn", mod.PositionWiseFFN),
            ("addnorm2", mod.AddNorm),
        ):
            got = getattr(blk, name, None)
            assert isinstance(got, cls), (
                f"self.{name} 应当是 {cls.__name__}，得到 {type(got).__name__}"
            )
        assert blk.attention.w_q.bias is None, (
            "EncoderBlock 的 bias 默认值应为 False，并传给自注意力"
        )
        X = torch.randn(2, 5, p)
        X_before = X.clone()
        valid = torch.tensor([3, 4])
        out = blk(X, valid)
        assert tuple(out.shape) == (2, 5, p), (
            f"输出形状应为 (2,5,8)，得到 {tuple(out.shape)}"
        )
        assert torch.allclose(X, X_before), "EncoderBlock 不应原地修改输入 X"
        with torch.no_grad():
            y = blk.addnorm1(X, blk.attention(X, X, X, valid))
            want = blk.addnorm2(y, blk.ffn(y))
        assert torch.allclose(out, want, atol=1e-5), (
            "EncoderBlock 的前向与 AddNorm(Y, FFN(Y)) 串联不一致。"
            "检查两个子层的顺序与残差输入"
        )
        out_none = blk(X, None)
        with torch.no_grad():
            y_none = blk.addnorm1(X, blk.attention(X, X, X, None))
            want_none = blk.addnorm2(y_none, blk.ffn(y_none))
        assert torch.allclose(out_none, want_none, atol=1e-5), (
            "valid_lens=None 时与手工串联不一致"
        )
        # bias=True 要传给自注意力的四个线性层，参数量多 4p
        blk_b = mod.EncoderBlock(p, ffn_h, h, 0.0, bias=True)
        blk_b.eval()
        for name in ("w_q", "w_k", "w_v", "w_o"):
            layer = getattr(blk_b.attention, name)
            assert layer.bias is not None, (
                f"EncoderBlock(..., bias=True) 时 attention.{name} 应当有偏置；"
                "检查构造自注意力时有没有把 bias 传进去"
            )
        n_base = sum(x.numel() for x in blk.parameters())
        n_bias = sum(x.numel() for x in blk_b.parameters())
        assert n_bias == n_base + 4 * p, (
            f"bias=True 的 EncoderBlock 应比默认多 4p={4*p} 个参数，"
            f"实际多 {n_bias - n_base} 个"
        )

    @case("T4 EncoderBlock：valid_lens 真的传进了自注意力")
    def _t4f():
        torch.manual_seed(5)
        p, ffn_h, h = 8, 16, 2
        blk = mod.EncoderBlock(p, ffn_h, h, 0.0)
        blk.eval()
        X = torch.randn(2, 5, p)
        valid = torch.tensor([2, 3])
        out1 = blk(X, valid)
        # 把每个样本中超出有效长度的位置改成大数；有效查询不应受影响。
        X2 = X.clone()
        for i in range(2):
            X2[i, valid[i]:] = 50.0
        out2 = blk(X2, valid)
        for i in range(2):
            n = int(valid[i])
            assert torch.allclose(out1[i, :n], out2[i, :n], atol=1e-5), (
                f"样本 {i} 的有效位置输出被 padding 位置影响了。"
                "检查 EncoderBlock 是否把 valid_lens 传给了自注意力"
            )
        # 二维 valid_lens 也要原样传给自注意力
        valid2 = torch.tensor([[2, 2, 5, 5, 5], [1, 3, 3, 5, 5]])
        out2d = blk(X, valid2)
        with torch.no_grad():
            y2d = blk.addnorm1(X, blk.attention(X, X, X, valid2))
            want2d = blk.addnorm2(y2d, blk.ffn(y2d))
        assert torch.allclose(out2d, want2d, atol=1e-5), (
            "EncoderBlock 收到二维 valid_lens 时，应与手工把同一个二维 valid_lens "
            "传给自注意力的结果一致；检查是否原样传递"
        )

    print(f"通过 {len(_passed)} 项")
    if _failures:
        print(f"\n失败 {len(_failures)} 项：")
        for item in _failures:
            print(f"  - {item}")
        return 1

    print("T1-T4 全部通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

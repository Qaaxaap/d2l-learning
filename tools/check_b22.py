"""B22 验收断言。用法: just check b22

读取 work/b22/b22.py 并验证 exercises/b22/code.md 里的 T1-T4。
"""

import importlib.util
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parent.parent
USER_FILE = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "work" / "b22" / "b22.py"

_failures: list[str] = []
_passed: list[str] = []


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
        print("先照着 exercises/b22/code.md 把实现写在那里。")
        sys.exit(2)
    spec = importlib.util.spec_from_file_location("b22_user", USER_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    mod = load_user_module()

    @case("T1 编码器")
    def _t1():
        torch.manual_seed(0)
        V, e, h, n, T = 10, 8, 16, 3, 5
        enc = mod.Encoder(V, e, h)
        assert hasattr(enc, "embedding"), "编码器应当有 embedding 层"
        X = torch.randint(0, V, (T, n))
        outputs, state = enc(X)
        assert tuple(outputs.shape) == (T, n, h), (
            f"outputs 形状应为 (seq_len, batch, h) = ({T},{n},{h})，"
            f"得到 {tuple(outputs.shape)}。注意默认 seq_len 在前，不加 batch_first"
        )
        assert tuple(state.shape) == (1, n, h), (
            f"state 形状应为 (num_layers, batch, h) = (1,{n},{h})，"
            f"得到 {tuple(state.shape)}"
        )
        # state 应当是最后一步的隐藏状态
        assert torch.allclose(state[-1], outputs[-1], atol=1e-6), (
            "单层时 state 的最后一项应当等于 outputs 的最后一步"
        )
        # 传进去的 state 必须真的被用上
        other = torch.randn(1, n, h)
        outputs2, _ = enc(X, other)
        assert not torch.allclose(outputs, outputs2, atol=1e-5), (
            "传入一个非零 state 后输出没有变化。"
            "说明 forward 忽略了 state 参数，应当把它当 h_0 传给 GRU"
        )

    @case("T2 解码器")
    def _t2a():
        torch.manual_seed(0)
        V, e, h, n, T = 12, 8, 16, 3, 4
        dec = mod.Decoder(V, e, h)
        enc_state = torch.randn(1, n, h)
        logits, state = dec(torch.randint(0, V, (T, n)), dec.init_state(enc_state))
        assert tuple(logits.shape) == (T, n, V), (
            f"logits 形状应为 (seq_len, batch, V) = ({T},{n},{V})，"
            f"得到 {tuple(logits.shape)}"
        )
        assert tuple(state.shape) == (1, n, h), (
            f"state 形状应为 (1,{n},{h})，得到 {tuple(state.shape)}"
        )
        # logits 不能做过 softmax
        sums = logits.sum(dim=-1)
        assert (sums - 1.0).abs().min() > 1e-3, (
            "logits 沿最后一维求和出现了 1，说明内部做了 softmax。"
            "这里要返回未归一化的打分，交给 cross_entropy 自己处理"
        )

    @case("T2 init_state 要 detach")
    def _t2b():
        torch.manual_seed(0)
        dec = mod.Decoder(12, 8, 16)
        enc_state = torch.randn(1, 3, 16, requires_grad=True)
        state = dec.init_state(enc_state)
        assert not state.requires_grad, (
            "init_state 应当返回 detach 过的状态。"
            "不 detach 的话编码器的计算图会连进解码器的训练，显存翻倍"
        )
        assert torch.allclose(state, enc_state, atol=1e-6), (
            "detach 只切梯度，数值应当不变"
        )

    @case("T3 seq2seq 串起来")
    def _t3():
        torch.manual_seed(0)
        Vx, Vy, e, h, n = 10, 12, 8, 16, 3
        enc = mod.Encoder(Vx, e, h)
        dec = mod.Decoder(Vy, e, h)
        model = mod.Seq2Seq(enc, dec)
        enc_X = torch.randint(0, Vx, (5, n))
        dec_X = torch.randint(0, Vy, (4, n))
        logits, state = model(enc_X, dec_X)
        assert tuple(logits.shape) == (4, n, Vy), (
            f"logits 形状应为 (dec_len, batch, Vy) = (4,{n},{Vy})，"
            f"得到 {tuple(logits.shape)}"
        )
        # 与手动串一遍对比
        with torch.no_grad():
            _, s = enc(enc_X)
            ref_logits, _ = dec(dec_X, dec.init_state(s))
        assert torch.allclose(logits, ref_logits, atol=1e-6), (
            "Seq2Seq 的输出应当等于「编码器 → init_state → 解码器」手动串起来的结果"
        )

    @case("T3 推理路径：逐步解码能跑通")
    def _t3b():
        torch.manual_seed(0)
        Vx, Vy, e, h, n = 10, 12, 8, 16, 3
        enc = mod.Encoder(Vx, e, h)
        dec = mod.Decoder(Vy, e, h)
        enc_X = torch.randint(0, Vx, (5, n))
        with torch.no_grad():
            _, enc_state = enc(enc_X)
            state = dec.init_state(enc_state)
            # 每次只喂 1 个时间步，模拟推理
            token = 1
            for _ in range(4):
                x = torch.tensor([[token]] * n).t()      # (1, n)
                logits, state = dec(x, state)
                assert tuple(logits.shape) == (1, n, Vy), (
                    f"逐步解码时 logits 应为 (1,{n},{Vy})，得到 {tuple(logits.shape)}"
                )
                token = int(logits[-1, 0].argmax())
        # 推理时状态要能一轮轮传下去
        assert tuple(state.shape) == (1, n, h), (
            f"逐步解码后 state 应为 (1,{n},{h})，得到 {tuple(state.shape)}"
        )
        # 同一个词喂两次，第二次必须因为 state 不同而给出不同结果
        with torch.no_grad():
            s0 = dec.init_state(torch.zeros(1, n, h))
            x_same = torch.tensor([[5]] * n).t()
            l1, s1 = dec(x_same, s0)
            l2, _ = dec(x_same, s1)
        assert not torch.allclose(l1, l2, atol=1e-6), (
            "同一个词喂两次得到了完全相同的输出。"
            "说明 forward 没有把传入的 state 当 h_0 用，推理时状态传不下去"
        )

    @case("T4 约定 3：eos 的分数要累加")
    def _t4_eos():
        # eos 概率 0.1 时，"A" 与 "A,C" 两条完成序列竞争：
        #   累加 eos：[A]=0.09、[A,C]=0.81×... 见下
        #   不累加  ：[A]=0.9，会错误地赢
        def make(eos_p):
            table = {
                (9,): {0: 0.9, 1: 0.1},
                (9, 0): {3: eos_p, 2: 1 - eos_p},
            }
            def step_fn(token, state):
                hist = state + (token,)
                dist = table.get(hist, {3: 1.0})
                lp = torch.full((4,), -1e9)
                for k, v in dist.items():
                    lp[k] = math.log(v)
                return lp, hist
            return step_fn
        toks, _ = mod.beam_search(make(0.1), (), 1, 3, 9, 3)
        assert toks == [0, 2], (
            f"eos 概率 0.1 时应当选 [A, C]（累加 eos 后分数更高），得到 {toks}。"
            "若选成 [A]，说明 eos 的对数概率没累加进总分"
        )

    @case("T4 约定 5：完成列表非空时优先用它")
    def _t4_pool():
        # 活跃候选 [A,A,A] 的分数最高（0.988），但按约定 5 不能用它
        table = {
            (9,): {3: 0.001, 0: 0.999},
            (9, 0): {0: 0.999, 3: 0.001},
            (9, 0, 0): {0: 0.99, 3: 0.01},
        }
        def step_fn(token, state):
            hist = state + (token,)
            dist = table.get(hist, {3: 1.0})
            lp = torch.full((4,), -1e9)
            for k, v in dist.items():
                lp[k] = math.log(v)
            return lp, hist
        toks, score = mod.beam_search(step_fn, (), 1, 3, 9, 3)
        assert toks == [0, 0], (
            f"完成列表非空时只能从它里面挑，应得 [A, A]，得到 {toks}。"
            "若得 [A, A, A]，说明把跑满 max_len 的活跃候选也拿来比较了"
        )

    @case("T4 返回值是归一化分数，不是累积对数概率")
    def _t4_norm():
        A, B, C, EOS, BOS = 0, 1, 2, 3, 9
        probs = {
            (BOS,): {A: 0.4, C: 0.6},
            (BOS, C): {B: 1.0},
            (BOS, C, B): {EOS: 1.0},
        }
        def step_fn(token, state):
            hist = state + (token,)
            dist = probs.get(hist, {EOS: 1.0})
            lp = torch.full((4,), -1e9)
            for k, v in dist.items():
                lp[k] = math.log(v)
            return lp, hist
        toks, score = mod.beam_search(step_fn, (), 1, 5, BOS, EOS)
        assert toks == [C, B], f"应当解出 [C, B]，得到 {toks}"
        # 累积对数概率 = log(0.6) + log(1.0) + log(1.0)
        cum = math.log(0.6)
        expected = cum / (2 ** 0.75)
        assert abs(score - expected) < 1e-4, (
            f"返回的应当是长度归一化后的分数 {expected:.4f}，得到 {score:.4f}。"
            f"未归一化的累积对数概率是 {cum:.4f}。"
            "长度 2 时两者差 2^0.75 倍，很容易混"
        )

    @case("T4 束搜索：beam=1 等于贪心")
    def _t4a():
        A, B, C, EOS, BOS = 0, 1, 2, 3, 9
        probs = {
            (BOS,): {A: 0.5, C: 0.4, B: 0.1},
            (BOS, A): {B: 0.4, C: 0.3, EOS: 0.3},
            (BOS, C): {B: 0.6, EOS: 0.3, C: 0.1},
            (BOS, A, B): {C: 0.4, EOS: 0.6},
            (BOS, C, B): {EOS: 0.6},
            (BOS, A, B, C): {EOS: 0.6},
        }

        def step_fn(token, state):
            hist = state + (token,)
            dist = probs.get(hist, {EOS: 1.0})
            lp = torch.full((4,), -1e9)
            for k, v in dist.items():
                lp[k] = math.log(v)
            return lp, hist

        toks, score = mod.beam_search(step_fn, (), 1, 6, BOS, EOS)
        assert list(toks) == [A, B], (
            f"束宽 1 应当等价于贪心，得到 [A, B]（即 [0, 1]），实际 {toks}"
        )

    @case("T4 束搜索：beam=2 找到更优序列")
    def _t4b():
        A, B, C, EOS, BOS = 0, 1, 2, 3, 9
        probs = {
            (BOS,): {A: 0.5, C: 0.4, B: 0.1},
            (BOS, A): {B: 0.4, C: 0.3, EOS: 0.3},
            (BOS, C): {B: 0.6, EOS: 0.3, C: 0.1},
            (BOS, A, B): {C: 0.4, EOS: 0.6},
            (BOS, C, B): {EOS: 0.6},
            (BOS, A, B, C): {EOS: 0.6},
        }

        def step_fn(token, state):
            hist = state + (token,)
            dist = probs.get(hist, {EOS: 1.0})
            lp = torch.full((4,), -1e9)
            for k, v in dist.items():
                lp[k] = math.log(v)
            return lp, hist

        greedy_toks, greedy_score = mod.beam_search(step_fn, (), 1, 6, BOS, EOS)
        beam_toks, beam_score = mod.beam_search(step_fn, (), 2, 6, BOS, EOS)
        assert list(beam_toks) == [C, B], (
            f"束宽 2 应当选到 [C, B]（即 [2, 1]），实际 {beam_toks}。"
            "检查：每步是否扩展了全部词表、是否按累积对数概率排序、"
            "是否做了长度惩罚"
        )
        assert beam_score > greedy_score, (
            f"束搜索的分数应当高于贪心。贪心 {greedy_score:.4f}，束搜索 {beam_score:.4f}"
        )

    @case("T4 束搜索：遇到 eos 就停止扩展")
    def _t4c():
        EOS, BOS = 1, 0
        # 每一步 EOS 都是 0.9、普通 token 只有 0.1：立刻结束的那条分数最高
        def step_fn(token, state):
            lp = torch.tensor([math.log(0.1), math.log(0.9)])
            return lp, state + (token,)

        toks, score = mod.beam_search(step_fn, (), 2, 5, BOS, EOS)
        assert list(toks) == [], (
            f"第一步就选 eos 时，返回的序列应当是空列表，实际 {toks}，分数 {score:.4f}"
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

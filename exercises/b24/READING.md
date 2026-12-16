# B24 阅读任务书

对应教材第二版 10.5–10.7；第一版没有这一章。

## 读什么

| 材料 | 位置 | 预估 |
|---|---|---|
| 讲义 | `notes/b24-transformer.md` | 75–90 分钟 |
| 第二版 10.5 多头注意力 | <https://zh-v2.d2l.ai/chapter_attention-mechanisms/multihead-attention.html> | 15 分钟 |
| 第二版 10.6 自注意力和位置编码 | <https://zh-v2.d2l.ai/chapter_attention-mechanisms/self-attention-and-positional-encoding.html> | 20 分钟 |
| 第二版 10.7 Transformer | <https://zh-v2.d2l.ai/chapter_attention-mechanisms/transformer.html> | 20 分钟 |

主站已改版，这里用 zh-v2 快照，编号与讲义一致。

读讲义时重点在 2–9 节：多头怎么投影和拆头、SDPA 的掩码语义、自注意力的手算与因果掩码、位置编码、LayerNorm 与 AddNorm、编码器块与解码器块。10.7 的训练和 BLEU 评估这一章不做，书上那部分略读即可。

## 读的时候想清楚

1. 多头的四组线性投影里，每一组负责把什么维度映射到什么维度？头数变了，参数量为什么不变？
2. `transpose_qkv` 的三步分别改的是哪一维？直接 `reshape` 不 `permute` 时，一行里混进了什么？
3. `valid_lens` 的一维与二维分别表示什么？多头之后 `repeat_interleave` 得到的行顺序是什么？
4. SDPA 的布尔掩码里，`True` 是允许还是禁止？它与 B23 讲义里示范的掩码方向差在哪？
5. 自注意力为什么需要位置编码？因果掩码的行和列分别对应什么？
6. 位置编码的 `P` 用 buffer 存放，与用 `nn.Parameter`、普通属性各有什么差别？
7. `AddNorm(X, Y)` 里 dropout 加在哪一项上？`LayerNorm` 对哪个维度做归一化？
8. 解码器块里交叉注意力的查询来自 `Y` 还是 `X`？`n_q` 与 `n_k` 分别等于什么？

## 读完做什么

按顺序做三件事：

1. 做讲义章末的自测题，答案在讲义最后；做完再对照。
2. 做口试：`exercises/b24/oral.md`。
3. 写代码题：`exercises/b24/code.md`，实现放 `work/b24/b24.py`，用 `just check b24` 跑断言。

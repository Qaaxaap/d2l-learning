# B24 阅读任务书

## 读什么

| 材料 | 位置 | 预估 |
|---|---|---|
| 讲义 | `notes/b24-transformer.md` | 50 分钟 |
| 纸质书 | 无，第一版没有这一章 | — |
| 电子版 | [10.5](https://zh.d2l.ai/chapter_attention-mechanisms/multihead-attention.html)、[10.6](https://zh.d2l.ai/chapter_attention-mechanisms/self-attention-and-positional-encoding.html)、[10.7](https://zh.d2l.ai/chapter_attention-mechanisms/transformer.html) | 60 分钟 |

纸质书完全没有这一章。第一版（2019 年）的注意力只到 B23 的 Bahdanau。这一章按电子版取材。

## 读的顺序

讲义按下面的顺序读。每一节读完就做对应的自检题，答案在讲义第 8 节。

| 顺序 | 小节 | 读完要能做什么 | 自检题 |
|---|---|---|---|
| 1 | 0 符号约定 | 说出 `num_hiddens`、`num_heads`、每头维数的关系 | — |
| 2 | 1 多头注意力 | 算参数量，说明为什么不随头数增加 | 8.1 |
| 3 | 2 形状变换 | 手算每个头装了什么 | 8.2 |
| 4 | 3 自注意力 | 手算一个位置的输出；说出 `valid_lens` 两种形状的区别 | 8.3 |
| 5 | 4 位置编码 | 算某个格子的值，说出为什么要 buffer | 8.4 |
| 6 | 5 Transformer 结构 | 画出编码器块的数据流 | 8.5 |
| 7 | 6 层规范化与 AddNorm | 手算归一化，说出 dropout 位置 | 8.6 |
| 8 | 7 SDPA 接口设计 | 构造 `attn_mask` | 8.7 |

## 自检怎么做

每题分三步：

1. 收起讲义，在纸上写答案。
2. 打开讲义第 8 节对答案。
3. 做错或写不出来，回读第 8 节表格里指向的小节，隔一天重做。

**看着答案能读懂不算会。** 不看书能写出来才算会。

## 三处最容易错

**`attn_mask` 的语义**：`F.scaled_dot_product_attention` 的 bool 掩码里 `True` 表示允许。B23 的 `masked_softmax` 填 `-1e6` 表示遮住。两套语义相反。

**`transpose_qkv` 的顺序**：先 reshape 拆出头维，再 permute 把头挪到批量维。直接 reshape 会按位置切分，形状对、内容错。

**`valid_lens` 的形状**：一维 `(batch,)` 是每个样本一个长度、所有查询共用；因果掩码每个查询长度不同，要用二维 `(batch, n_q)`。

## 读完之后的口试

自检七题都能关书写出来，再做 `exercises/b24/oral.md`。口试题考的是同一批知识换个问法。

口试必会五题全对才算通过。错题进错题本，按间隔复习规则抽考。

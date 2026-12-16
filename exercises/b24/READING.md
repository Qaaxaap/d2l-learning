# B24 阅读任务书

对应教材第二版 10.5、10.6、10.7（[多头注意力](https://zh.d2l.ai/chapter_attention-mechanisms/multihead-attention.html)、[自注意力与位置编码](https://zh.d2l.ai/chapter_attention-mechanisms/self-attention-and-positional-encoding.html)、[Transformer](https://zh.d2l.ai/chapter_attention-mechanisms/transformer.html)）；第一版没有这一章。

## 读什么

- 讲义 `notes/b24-transformer.md`，约 50 分钟。
- 电子版 10.5、10.6、10.7，约 60 分钟。

先读讲义。讲义自足；电子版可以看同一批内容在原书里怎么组织，以及 PyTorch 版的实现细节。

## 读的时候想清楚

- B23 的注意力没有可训练参数。B24 的投影加在注意力的哪一步；多头为什么不必增加参数。
- `transpose_qkv` 为什么不能直接 reshape；三步各做了什么。
- 因果掩码为什么用二维 `valid_lens`；传一维会错在哪。
- `scaled_dot_product_attention` 的 bool 掩码与 B23 的 `masked_softmax` 在语义上有什么不同。

## 读完做什么

讲义末尾有七道自测题，答案附在后面。先合上讲义做完，再对答案；做错的题回到对应小节重读，隔一天再做一次。

七题都能关书写出来之后，做 `exercises/b24/oral.md`。口试通过后再写 `exercises/b24/code.md` 的 T1 到 T5，跑 `just check b24`。

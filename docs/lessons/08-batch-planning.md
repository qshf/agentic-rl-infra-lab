# 第 8 课：global batch 怎样变成多卡 microbatch

## 这课解决什么

算法侧给 learner 一批已完成 reward/advantage 计算的样本。infra 要决定每张 DP GPU 处理哪些样本、
每张卡做几次 backward 才执行一次 optimizer step。这个问题不改变算法目标，却会改变显存、空转和
吞吐。

本课讨论固定样本数 batch。令：

```text
G = global batch size（本轮 learner 消费的 sample 数）
D = data-parallel world size
M = 每个 rank 的 micro batch size
L = G / D（每个 rank 的 local batch size）
A = L / M（gradient accumulation steps）
```

有效配置必须满足 `G % D == 0` 且 `L % M == 0`。所有 DP rank 必须执行相同的 `A` 次
microbatch；否则某些 rank 会提前进入下一次 collective，训练会挂起。

## 梯度累积不改变固定 batch 的目标

第 1 课定义每条样本先做 masked mean，再对样本求 mean。固定 batch 中，每个 microbatch 有相同的
`M` 条样本时，rank 的一次 optimizer step 等价于：

```text
for each microbatch:
    backward(mean(sample_losses_in_microbatch) / A)
optimizer.step()
```

先把一条样本内部的 token loss 写成 masked mean。对第 `i` 条样本，令第 `t` 个 token 的负对数似然
为 $nll_{i,t}$，训练掩码为 $m_{i,t}$，则样本 loss 是：

$$
\ell_i =
\frac{\sum_t m_{i,t}\,\mathrm{nll}_{i,t}}
     {\max\left(\sum_t m_{i,t},\,1\right)}
$$

把这个公式代入一条具体样本。假设一条 trajectory 有 4 个 token，前两个是 prompt，后两个是
answer：

```text
token:       prompt-1  prompt-2  answer-1  answer-2
nll:             100       100         2         4
mask m:           0         0         1         1
```

prompt 的 `nll` 虽然算出来了，但因为 `mask=0`，不会进入分子：

$$
\begin{aligned}
\text{分子}
&=0\times100+0\times100+1\times2+1\times4\\
&=6\\[4pt]
\text{分母}
&=0+0+1+1=2\\[4pt]
\ell_i
&=\frac{6}{2}=3
\end{aligned}
$$

所以这条样本的 loss 是 answer token 的平均 loss `3`，而不是 4 个 token 的平均，也不是把 prompt
的 loss 算进去。$\max(\sum_t m_{i,t},1)$ 的作用只是防止一条样本没有任何可训练 token 时除以 0；
这种样本的 loss 会变成 0。

### 为什么不能把所有 token 直接平均

再看两条样本：

```text
sample A: answer nll = [2, 4]       -> 样本 loss = 3
sample B: answer nll = [1, 1, 1, 1] -> 样本 loss = 1
```

第 1 课的“每条 trajectory 等权”目标，是先算每条样本的 loss，再对样本平均：

$$
J_{\text{sample}}
=\frac{\ell_A+\ell_B}{2}
=\frac{3+1}{2}
=2
$$

如果直接把所有有效 token 放在一起平均，则变成：

$$
J_{\text{token}}
=\frac{2+4+1+1+1+1}{2+4}
=\frac{10}{6}
\approx1.67
$$

也可以把它拆成“样本权重 × 样本平均 loss”：

$$
J_{\text{token}}
=\frac{2}{6}\times\frac{2+4}{2}
 +\frac{4}{6}\times\frac{1+1+1+1}{4}
=\frac{2}{6}\times3+\frac{4}{6}\times1
=\frac{10}{6}
$$

这里的 `2/6` 和 `4/6` 是样本 A、B 的**权重**，不是它们对最终数值的直接贡献；实际的数值贡献分别是
`(2/6)×3=1` 和 `(4/6)×1≈0.67`。直接 token 平均让 answer 更长的样本 B 权重更大；样本平均则让
A、B 各占 `1/2`，不因为回答长度不同而改变 trajectory 的权重。

对应代码可以写成：

```python
# token_nll[i] 和 mask[i] 都是第 i 条样本内部的 token 序列
sample_losses = [
    (token_nll[i] * mask[i]).sum() / mask[i].sum().clamp_min(1)
    for i in range(batch_size)
]
batch_loss = torch.stack(sample_losses).mean()
```

然后才对样本求平均。假设 `A = 2`、`M = 2`，两个 microbatch 中的样本 loss 为：

```text
microbatch 1: [2, 4]
microbatch 2: [6, 8]
```

不拆分时，固定 batch 的目标是：

$$
J = \frac{2+4+6+8}{4}=5
$$

拆分后，每个 microbatch 先求样本 mean：

$$
L_1=\frac{2+4}{2}=3,
\qquad
L_2=\frac{6+8}{2}=7
$$

每次 backward 时除以累积步数 `A`：

$$
\widetilde{L}_1=\frac{L_1}{A}=1.5,
\qquad
\widetilde{L}_2=\frac{L_2}{A}=3.5
$$

累计后：

$$
\widetilde{L}_1+\widetilde{L}_2
=\frac{3}{2}+\frac{7}{2}
=5
=J
$$

梯度也满足同样的关系。一般地，固定 batch 有 `A` 个 microbatch、每个有 `M` 条样本时：

$$
J=\frac{1}{AM}\sum_{a=1}^{A}\sum_{j=1}^{M}\ell_{a,j}
$$

第 `a` 个 microbatch 的 loss 是：

$$
L_a=\frac{1}{M}\sum_{j=1}^{M}\ell_{a,j}
$$

因此执行 `L_a / A` 的 backward 并累积梯度，得到：

$$
\sum_{a=1}^{A}\nabla\left(\frac{L_a}{A}\right)
=\nabla J
$$

如果漏掉 `/ A`，上面的例子会累积出 `3 + 7 = 10`，梯度变成固定 batch 梯度的 `A` 倍，等价于把学习率放大了 `A` 倍。

DP 的梯度平均后，得到全局 `G` 条样本的 mean。漏掉 `/ A` 会让梯度随累积次数放大；改成按全部 token
直接平均则会违背第 1 课的“每条 trajectory 等权”契约。

## 长度均衡与 packing 是两层操作

`pack_sequences` 解决的是：一张卡内如何拼接变长序列、减少 padding。

DP 长度均衡解决的是：不同 GPU 的 token 工作量不能差太多，否则快卡会在 collective 前等待慢卡。
本课的 planner 先保证每个 rank 得到相同 sample 数，再按序列长度贪心均衡 token load；随后才为每个
rank 生成同数目的 microbatch。它只重排索引，不改 `LearnerSample` 内的字段。

### 一个具体的长度均衡例子

假设本轮有 8 条样本，长度如下；长度表示该 trajectory 的总 token 数：

```text
sample:  0   1   2   3   4   5   6   7
length:  5  11   4   9   3   8   6   7
```

配置为：

```text
G = 8       global batch size
D = 2       DP rank 数
L = G / D = 4       每个 rank 4 条样本
M = 2       每个 microbatch 2 条样本
A = L / M = 2       每个 rank 做 2 次 accumulation
```

如果简单地把前 4 条给 rank 0、后 4 条给 rank 1：

```text
rank 0: samples [0, 1, 2, 3] -> 5 + 11 + 4 + 9 = 29 tokens
rank 1: samples [4, 5, 6, 7] -> 3 +  8 + 6 + 7 = 24 tokens
```

两个 rank 虽然都有 4 条样本、也都会做 2 个 microbatch，但 rank 1 可能先算完，随后只能在
collective 处等待 rank 0。长度差是 `29-24=5` tokens。

planner 采用一个简单的贪心策略：先处理最长样本，每次把它放入当前 token load 最小的 rank。
得到的分配是：

```text
rank 0: samples [0, 1, 2, 7] -> 5 + 11 + 4 + 7 = 27 tokens
rank 1: samples [3, 4, 5, 6] -> 9 +  3 + 8 + 6 = 26 tokens
```

现在两个 rank 仍然各有 4 条样本、各做 2 个 microbatch，但 token load 差距变成 `27-26=1`。
之后再在 rank 内拆 microbatch，例如 rank 0 可以消费 `[1, 2]` 和 `[0, 7]`，rank 1 可以消费
`[3, 4]` 和 `[5, 6]`。planner 只改变索引分配，不改变任何样本的 token、mask、reward 或
policy version。

```text
算法 batch -> DP partition（跨卡均衡） -> rank-local microbatches -> packing（卡内）
```

## 动态 token batch 是下一步扩展

当启用 `max_tokens_per_gpu` 时，每个 microbatch 的 sample 数可以不同。此时不能继续套用本课的
`micro_loss / A`，必须显式定义：

- 每个 microbatch 对全局样本 mean 的权重；
- 负载较少的 rank 如何补空 microbatch 以对齐 collective 次数；
- 真实 token 数与 trainable token 数分别如何记录。

因此动态 batch 应在 V11 的固定路径通过后单独接入；“GPU 没 OOM”不是分母正确的证据。

## 实验：生成固定 batch 的 DP 计划

先打开 [交互式 Batch Planning 演示](08-batch-planning-demo.html)，点击“下一步”观察样本如何先分到
DP rank、再在 rank 内拆成 microbatch。页面默认使用本课脚本中的长度数据，也可以修改样本长度、DP rank
数和 microbatch size 来观察整除约束与 token load 变化。

```bash
cd /Users/qshf/my-project/agentic-rl-infra-lab
python3 scripts/08_batch_plan_contract.py
```

实验验证：

1. 每个 rank 得到相同数量的 sample；
2. 每个 rank 执行相同数量的 gradient accumulation step；
3. 每个 sample 恰好被一个 rank 的一个 microbatch 消费；
4. 长序列被分散到不同 rank，DP token load 保持接近。

## 失败说明什么

| 失败 | 优先检查 |
|---|---|
| `G` 不能整除 `D` | 全局 batch 与 world size 配置不兼容 |
| `L` 不能整除 `M` | 需要调整 micro batch 或 global batch |
| 某 sample 重复或丢失 | 分区/微批索引映射错误 |
| rank token load 差异很大 | 长度均衡策略或输入排序错误 |

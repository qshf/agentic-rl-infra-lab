# 第 7 课：算法数据怎样成为 learner 输入

## 这课解决什么

算法侧决定一条 trajectory 的 reward、advantage 和是否应被使用；learner 基础设施不应重算这些量。
它只接收字段并保证在 causal-LM 对齐、packing、分片和 batch 划分后，它们仍指向同一批预测。

本课定义的边界是：

```text
算法侧：tokens / loss_mask / old_log_probs / advantages / returns / policy_version
                                      |
                                      v
infra：target 对齐 -> 验证 -> packing / DP 划分 -> forward / backward / update
```

## 先统一坐标：prompt 是 x，answer 是 y

一条轨迹 = prompt（user 输入）后接 answer（LLM 回答）。记 prompt 为 `x0 … x(m-1)`（m 个），
answer 为 `y0 … y(n-1)`（n 个），拼成长度 `T = m + n` 的 token 序列。`loss_mask` 只训练 answer：

```text
tokens:     x0  x1  …  x(m-1)   y0  y1  …  y(n-1)      长度 T
loss_mask:   0   0  …    0        1   1  …    1         prompt=0, answer=1
```

causal-LM 里位置 `i` 的 logit `l_i` 读完 `tokens[i]` 后预测**下一个** token `tokens[i+1]`。整条序列
位置从 0 到 `T-1`（`T = m + n`），logit 也是 `l0 … l(T-1)`：

```text
position:  0    1   …  m-1     m      m+1   …  T-1 (= m+n-1)
tokens:    x0   x1  …  x(m-1)  y0     y1    …  y(n-1)
logits:    l0   l1  …  l(m-1)  l(m)   l(m+1) … l(T-1)
预测下一个: x1   x2  …  y0      y1     y2    …  （无）
```

- **`l0` 预测的就是 `x1`**；一路到 `l(m-1)` 读完最后一个 prompt token `x(m-1)`、预测第一个 answer
  token `y0`——这是 prompt→answer 的边界，**要训练**。
- **最后一个 logit `l(T-1)`（坐在 `y(n-1)` 上）无效**：它要预测 `y(n-1)` 之后的 token，但序列到此
  结束、没有 target。所以取 `logits[:-1]` 把它砍掉。它的下标是 `T-1 = m+n-1`，不是 `n-1`——logit
  按整条序列的绝对位置编号。

两条于是都收成 `T-1` 且逐项对齐（`l_i` 预测 `targets[i]`）：

```python
next_token_logits = logits[:, :-1]  # l0 … l(T-2)，砍掉无效的 l(T-1)
targets           = tokens[:, 1:]   # x1 … y(n-1)，砍掉无前驱的 x0
```

> 记忆规则：`logits[:, :-1]` 是**模型输出坐标**，删掉最后一个“没有下一个 target”的 logit；
> `old_log_probs[1:]` 是**token 对齐坐标**，删掉第 0 个“没有前驱、只有占位意义”的分数。前者保留
> `l0`，后者丢掉占位 `0.0`，两者不能互换。

按“被预测出来的 token 是否可训练”来 mask，target 侧训练的正是全部 n 个 answer token。

### 这两个量的真实出处

上面的 `next_token_logits` 不是伪代码，就是**学习器 forward**。见
[`scripts/02_fsdp_one_step.py`](../../scripts/02_fsdp_one_step.py) 的 `_compute_response_only_loss`：

```python
logits  = model(input_ids).logits.squeeze(0)[:-1].float()  # 砍无效末位 → l0 … l(T-2)
targets = input_ids.squeeze(0)[1:]                          # x1 … x(m-1) y0 … y(n-1)（含 prompt 尾巴）
token_nll = -torch.log_softmax(logits, dim=-1).gather(-1, targets[:, None]).squeeze(-1)
loss = (token_nll * target_mask).sum() / target_mask.sum()  # x 位置 mask=0，只留 y
```

`log_softmax(logits).gather(targets)` 就是**当前策略**给每个 target 的 log-prob（`current_log_probs`）。

> ⚠️ `targets = tokens[1:]` 仍带着 prompt 尾巴 `x1 … x(m-1)`——它们也照样算了 nll，但 `target_mask`
> 在这些位置是 0，一乘就没了；loss 只落在 answer `y` 上。“response-only”靠 **mask**，不是靠把 `x`
> 从 `targets` 里删掉。一次 forward 覆盖整条序列、再用 mask 选 `y`，比先切出 `y` 再 forward 更常规。

`old_log_probs` 在**另一侧**：由 rollout 引擎在采样时给出（上文的 SGLang `output_token_logprobs`），
不是这次 forward 算的。二者在重要性比里相遇——见
[`src/agentic_rl_infra_lab/packing.py`](../../src/agentic_rl_infra_lab/packing.py) 的 `sample_policy_objective`：

```python
for current, old, mask in zip(current_log_probs[1:], old_log_probs[1:], loss_mask[1:]):
    if not mask:
        continue
    ratio = math.exp(current - old)   # PPO/GRPO 重要性采样比 π_now / π_rollout
```

- `current_log_probs` = 这一步 forward 的 `π_now`；`old_log_probs` = 采集时的 `π_rollout`。
- 两者都 `[1:]` 右移到 target 坐标、只在 `mask=1`（answer）处进 objective——这正是本课要保住的对齐。

### 所有字段一起右移，删掉第 0 项

learner 的 `target_mask[i]`、`old_log_probs[i]`、`advantages[i]`、`returns[i]` 都描述
`targets[i] = tokens[i+1]`，长度必须都是 `T-1`。token 对齐布局（长度 T、第 0 项占位）进入 learner
前统一做一次 `[1:]`：

```text
                 token 对齐 (长度 T)              ──[1:]──►   target 对齐 (长度 T-1)
tokens:        x0  x1 … x(m-1) y0 … y(n-1)
loss_mask:      0   0 …   0     1  …  1                       0 … 0  1 … 1
old_log_probs: 0.0  0 …   0  lp(y0) … lp(y(n-1))             0 … lp(y0) … lp(y(n-1))
```

- prompt token 不是策略采样的，`old_log_probs` 在这些位置占 0（反正会被 mask）；answer token 带上
  采样时记录的 `lp(y_j) = log P(y_j | 前缀)`。
- 第 0 项 `x0` 没有前驱 logit，切掉的只是它的占位值，**不是**有用的 logits——`l0` 仍用来预测 `x1`，
  它保留在 `logits[:-1]` 里。四个字段必须一起切，不能只移一个。

## LearnerSample 的最小 ABI

| 字段 | 坐标 | infra 的职责 |
|---|---|---|
| `tokens` | token，长度 `T` | 保留顺序与每条序列边界 |
| `target_mask` | causal target，长度 `T-1` | 只在值为 1 的位置聚合 learner loss |
| `old_log_probs` | causal target，长度 `T-1` | 与当前 log-prob 对齐；其算法含义由上游定义 |
| `advantages` / `returns` | causal target，长度 `T-1` | 作为不透明训练信号随布局移动，不在 infra 重算 |
| `rollout_policy_version` | sample metadata | 记录行为策略版本，支持版本一致性检查 |

`old_log_probs`、`advantages` 和 `returns` 可按算法选择缺省；但只要存在，就不能以错误长度悄悄通过。
同一个 learner batch 默认要求来自单一 rollout policy version。若算法显式允许混合旧数据，必须先在
算法层定义校正与审计规则，不能让 infra 自动猜测。

## 这不属于 infra

- reward 如何得到；
- GRPO/PPO 如何把 reward 变成 advantage；
- 是否接受异步产生的旧策略样本。

这些内容由 `slime-agentic-zero-repro` 的 GRPO 与 rollout 课程定义。infra 只需要保证数据在进入
`forward -> backward -> optimizer step` 前仍然对齐。

## 配套代码：上游采集 → learner 输入

上面的 x/y 布局在 [`src/agentic_rl_infra_lab/prompt_trajectory.py`](../../src/agentic_rl_infra_lab/prompt_trajectory.py)
里落成一条 **user 输入（x）+ LLM 回答（y）** 的轨迹。

`build_prompt_answer_trajectory` 把 messages（system + user）经 chat template 编码成 prompt 段
（x，mask 0），再把生成的 answer 追加为第二段（y，mask 1）；`EncodedTrajectory` 同时携带采集侧字段
`old_log_probs / advantages / returns / rollout_policy_version / reward`——infra 不生产、也不重算。
`trajectory.to_learner_sample()` 调
[`LearnerSample.from_token_aligned`](../../src/agentic_rl_infra_lab/learner_contract.py) 做上面那次 `[1:]` 右移。

**`old_log_probs` 从 rollout 引擎采集**，不是事后算。
[`scripts/07_formal_prompt_trajectory.py`](../../scripts/07_formal_prompt_trajectory.py) 用 SGLang 原生
`/generate`（`return_logprob=True`，对齐 `slime-agentic-zero-repro` 的 `toolorchestra/rollout.py`）：

```python
payload = {"text": prompt_text, "sampling_params": {...}, "return_logprob": True}
pairs = resp["meta_info"]["output_token_logprobs"]  # [(lp(y_j), y_j 的 id, ...), ...]
answer_log_probs = [p[0] for p in pairs]            # lp(y_j) = 采样那一刻的 log P(y_j | 前缀)
answer_ids       = [p[1] for p in pairs]            # 生成的 y token（不含 prompt）
```

- `answer_token_ids=answer_ids` 让 answer 段直接用 SGLang 生成的 id，`old_log_probs` 与 y token 一一对应，
  不会因“把文本重新编码一遍”而错位。
- `advantages / returns` 仍是占位：单条轨迹给不出，需 GRPO/PPO 在一组样本上算 baseline/GAE（见「这不属于 infra」）。
- ⚠️ 用当前/任意权重**重算** `old_log_probs` 是错的：它必须是采集该轨迹的那个策略版本
  （`rollout_policy_version`）的采样值，否则 PPO/GRPO 的重要性采样比 `exp(new − old)` 会退化为 1。

## 实验：验证 target 对齐和版本

```bash
cd /Users/qshf/my-project/agentic-rl-infra-lab
python3 scripts/07_learner_batch_contract.py
```

实验构造一段含 context、可训练生成 token 和非训练 token 的序列，并验证：

1. 所有 target-aligned 字段都从 token 位置 1 开始；
2. `target_mask=1` 的位置与 old log-prob 逐项对应；
3. 训练 token 数和 masked mean 只计入这些位置；
4. batch 的行为策略版本可被验证。

### 上游采集侧：prompt → answer 轨迹

[`scripts/07_formal_prompt_trajectory.py`](../../scripts/07_formal_prompt_trajectory.py) 构造一条
user 输入 + LLM 回答的轨迹，验证段归属、采集字段对齐与 packing 往返：

```bash
# CPU：无模型，占位 log-prob（DemoTokenizer）——可在本机直接跑
python3 scripts/07_formal_prompt_trajectory.py

# 真实 rollout：SGLang 采集 old_log_probs（在 5090 容器内，需先起 SGLang，见 docs/ops/sync-5090.md）
python scripts/07_formal_prompt_trajectory.py \
  --model-path /models/Qwen3-0.6B --sglang-url http://172.17.0.1:30000/generate
```

它打印两段 `prompt(mask 0) / answer(mask 1)`、`total_tokens=T` 与 `learner_targets=T-1`，并断言
`old_log_probs` 等采集字段在 `[1:]` 右移后仍与 causal target 逐项对应；`old_log_probs_source` 区分
占位与 SGLang 真实采集。

## 失败说明什么

| 失败 | 优先检查 |
|---|---|
| 长度是 `T` 而非 `T-1` | 某个字段仍停留在 token 坐标 |
| old log-prob 与当前 log-prob 不同 token | mask 或 log-prob 右移不一致 |
| batch 混入多个 policy version | 异步队列、缓存或发布边界没有明确记录 |

通过本课后再进入 V11：如何在不改变这些样本语义的前提下，按 DP rank、micro batch 和 token
budget 划分工作量。

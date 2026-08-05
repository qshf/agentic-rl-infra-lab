# infra ↔ slime-agentic-zero-repro 对齐说明

本文说明 `agentic-rl-infra-lab`(以下简称 **infra**)的各契约如何对齐参考项目
`slime-agentic-zero-repro`(以下简称 **repo**)的学习器输入,用于后期直接在 repo 里搭建 infra。

## 职责边界

```text
repo   : Agent rollout、reward、GRPO/PPO、训练循环语义
infra  : learner 输入、batch/分片/通信、权重发布、checkpoint、性能观测
```

infra 不重推 reward 或 policy objective;它把算法侧产生的字段视为**输入**,只保证这些字段在
causal target 对齐、变长重排、多卡执行和状态恢复后仍保持原有含义。

## 两侧的数据契约

**repo 侧**:`Sample`(`toy_rl/sample.py`)→ `rollout_data` dict → `Trainer.train()` /
`TorchActor.train_step()`。学习器实际消费的"输入参数"是这个 dict:

```python
{
    "tokens":            [[int]],    # [B, T_i] 变长，prompt + response
    "loss_masks":        [[int]],    # [B, T_i] token 对齐: 1=训练, 0=不训练
    "rewards":           [float],    # [B] GRPO 组归一后的标量
    "response_lengths":  [int],      # [B] = sum(loss_mask)
    "rollout_log_probs": [[float]],  # [B, T_i] token 对齐, prompt 段补 0
}
```

**infra 侧**:`LearnerSample`(`src/agentic_rl_infra_lab/learner_contract.py`)是同一批字段的
"显式 causal 坐标"版本,后接 batch planning / packing / 权重发布 / checkpoint / trace。

## 输入参数逐字段对齐

| repo 字段 | 长度/形态 | infra 侧 | 对齐 |
|---|---|---|---|
| `tokens[i]` | T(变长) | `LearnerSample.tokens` | ✅ 直接 |
| `loss_masks[i]` | T,token 对齐 | `from_token_aligned(loss_mask=…)` → `target_mask`(T-1) | ✅ 同一操作 |
| `rollout_log_probs[i]` | T,prompt 补 0 | `old_log_probs` → 移位到 T-1 | ✅ 直接 |
| `rewards[i]` | GRPO 标量 | `advantages`(逐 token,T-1) | ⚠️ 形态不同(见缺口 2) |
| `response_lengths[i]` | 标量 | `trainable_tokens`(= `sum(target_mask)`) | ✅ 派生 |
| *(无)* | — | `rollout_policy_version`(必填) | ❌ 算法侧缺(见缺口 1) |

## 三处天然已对齐(可直接搭的基础)

1. **mask 右移完全一致。** infra `token_layout_to_target_layout` 的 `values[1:]`
   (`learner_contract.py`)就是 repo `_pad_batch` 里的 `loss_masks[i][1:]`
   (`mini_slime/torch_actor.py`)。两边都是"token 对齐长度 T → causal target 长度 T-1"。
   `LearnerSample.from_token_aligned` 是 repo `_pad_batch` 前那一步的 drop-in 替代。

2. **trainable token 分母恒等。** repo `n_trainable = sum(loss_mask)`;infra
   `sum(target_mask) = sum(loss_mask[1:])`。首 token 恒为 prompt(mask=0),故两者数值恒等——
   `LearnerTrace` / `IterationMetrics` 的 token/s 分母与 repo 的 metric 可直接对上。

3. **权重版本语义一致。** repo `WeightUpdater.version` 从 0 起、每次同步 +1、单调
   (`mini_slime/weight_sync.py`);infra `WeightPublisher.next_version = active + 1`、
   `stage(version == active + 1)` 是同一条单调不变量。repo 的单 SGLang engine 就是 infra
   多 replica 的 1-replica 退化情形。

## 两个必须补的缺口(对齐的真正工作量)

### 缺口 1:给每条 Sample 戳 rollout 版本号

repo 现在没有 per-sample 版本,只有全局 `trainer.weight_version` + 隐式 `rollout_id`。而 infra
`rollout_policy_version` 必填,且 `require_single_rollout_policy_version` 会拒绝混版本 batch。

- **动作**:rollout 生成时把当时的 `weight_version` 写进 `Sample`,由
  `_convert_samples_to_train_data` 带出。
- **收益**:off-policy staleness(`trainer_policy_version - rollout_policy_version`,即
  `LearnerTrace.policy_version_gap`)有真实来源,而非隐式推断。

### 缺口 2:标量 advantage vs 逐 token advantage

repo GRPO 是每序列一个标量 reward,`_pad_batch` 里广播 `[B,1] → [B,L-1]`。infra
`LearnerSample.advantages` 是逐 target-token(长度 T-1)。

- **选项 a**:标量广播成 T-1 份填入 `advantages`——零改动、与 repo 广播语义等价,但打包/分片时多搬数据。
- **选项 b(建议)**:给 `LearnerSample` 加一个 sample-level 标量 advantage 字段——更省、更贴 GRPO
  逐序列信用分配。逐 token 字段留给将来的 GAE / 过程奖励。

## 各 infra 模块在 repo 里的落点(seam map)

| infra 模块 | repo 落点 | 时机 |
|---|---|---|
| learner_contract (V10) | 插在 `_convert_samples_to_train_data` 之后、`_pad_batch` 之前 | **最先接,收益最大** |
| learner_metrics (V14) | 替换 `Trainer` 的 metric dict(超集 + 分相位计时) | 零风险,尽早接 |
| packing (既有) | repo 明言 packing 留 V7;从 padding 迁 packing 时顶上 | repo 上 packing 时 |
| weight_publishing (V12) | 泛化 `WeightUpdater`:单 engine 是 1-replica,多 replica 用分桶 + 全或无激活 | 多 rollout replica 时 |
| batch_planning (V11) | repo 目前单 learner 用不上;多卡 DP 时管"每 rank 等样本数/等累积步" | learner 上多卡 DP 时 |
| checkpointing (V13) | repo 现为 `save_pretrained` 单份;多卡 FSDP 时换 DCP + manifest | learner 上 FSDP 时 |

## 建议落地顺序

1. **补缺口 1(版本戳)**——infra 一切版本/staleness 语义的前提,改动最小。
2. **接 learner_contract** 做输入适配层,顺带定缺口 2 的 advantage 表示。
3. **learner_metrics 换上 trace**——零风险,先拿到分相位数据。
4. 之后按需要上 packing / FSDP,再启用 batch_planning / weight_publishing / checkpointing 的
   真实多卡路径。三者的语义已由 `scripts/09_fsdp_weight_publish_gpu.py`、
   `scripts/10_dcp_checkpoint_gpu.py`、`scripts/11_fsdp_traced_step_gpu.py` 在 4×5090 上验证通过。

## 参考位置

infra 侧(本仓库):

- 输入契约:[learner_contract.py](../src/agentic_rl_infra_lab/learner_contract.py)
- 相位 trace:[learner_metrics.py](../src/agentic_rl_infra_lab/learner_metrics.py)
- 权重发布:[weight_publishing.py](../src/agentic_rl_infra_lab/weight_publishing.py)
- checkpoint:[checkpointing.py](../src/agentic_rl_infra_lab/checkpointing.py)
- batch 规划:[batch_planning.py](../src/agentic_rl_infra_lab/batch_planning.py)

repo 侧(`slime-agentic-zero-repro`,另一仓库):

- Sample 定义:`toy_rl/sample.py`
- 训练一步 / mask 右移:`mini_slime/torch_actor.py`
- dict 契约:`mini_slime/rollout_manager.py`、`mini_slime/custom_convert.py`
- 权重同步:`mini_slime/weight_sync.py`

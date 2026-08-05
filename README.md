# Agentic RL Infra Lab

这个项目把 Agentic RL 的训练基础设施拆成可验证的 GPU 实验。它不复现完整框架，也不替代 `slime-agentic-zero-repro`；它专门回答：一条变长 Agent trajectory 如何正确进入多卡 learner，以及吞吐损失在哪里发生。

课程从三个相互独立的对象开始：

```text
trajectory data contract -> distributed process groups -> measured throughput
```

然后才接 FSDP、Megatron 与真实 Agent rollout。每一节都先给出可判定的不变量，再运行实验。

## 项目地图

```text
docs/01-training-infra-textbook.md     # 中文教材与实验顺序
docs/lessons/                          # 按理论和实验拆分的零基础小课
docs/infra-roadmap.md                  # V10-V14 learner 基础设施迭代计划
docs/v10-v14-worklog.md                # 本次 V10-V14 工作记录与后续 GPU 集成项
docs/03-blackwell-megatron-packing-decision.md # Blackwell/FA/Megatron 路线决策
src/agentic_rl_infra_lab/packing.py    # V7: 变长样本的 packing 数据契约
src/agentic_rl_infra_lab/topology.py   # V8: DP/TP/PP/CP/EP rank group
src/agentic_rl_infra_lab/metrics.py    # V9: 实验记录与吞吐计算
scripts/01_packing_contract.py            # 第 1 课：无 GPU 的语义实验
scripts/02_fsdp_one_step.py               # 第 2 课：torchrun/FSDP2/真实 Qwen 一步训练
scripts/03_rank_topology.py               # 第 3 课：torchrun/NCCL 集体通信实验
scripts/04_flash_attn_preflight.py        # 第 4 课：FA2 varlen GPU 环境预检
scripts/04_megatron_te_thd_spike.py       # 第 4 课：THD + cu_seqlens attention correctness spike
scripts/05_throughput_baseline.py         # 单卡真实训练吞吐基线
scripts/07_formal_prompt_trajectory.py    # V15: chat template -> user 输入/LLM 回答轨迹（第 7 课上游输入侧）
scripts/07_learner_batch_contract.py      # V10: causal learner 输入 ABI 契约
scripts/08_batch_plan_contract.py         # V11: DP batch 与梯度累积契约
scripts/09_weight_publish_contract.py     # V12: 分桶与原子权重发布契约
scripts/09_fsdp_weight_publish_gpu.py     # 第 9 课：真实 FSDP2 权重汇聚与发布实验
scripts/10_checkpoint_manifest_contract.py # V13: checkpoint 恢复元数据契约
scripts/10_dcp_checkpoint_gpu.py          # 第 10 课：真实 DCP 分片保存与变拓扑恢复
scripts/11_learner_trace_contract.py      # V14: learner 阶段性能观测契约
scripts/11_fsdp_traced_step_gpu.py        # 第 11 课：真实 FSDP2 learner 分阶段计时
scripts/server_setup.sh                # 5090 独立环境初始化
scripts/run_5090_labs.sh               # 5090 实验顺序
docker/                                # source-aligned FlashAttention GPU sandbox
```

## 先跑什么

先阅读 `docs/01-training-infra-textbook.md`，按第 0 到第 6 课逐步运行对应实验。不要从
Blackwell 后端决策开始读；它是完成 packed attention 小课后的故障排查记录。

本地只跑不依赖 GPU 的契约实验：

```bash
cd /Users/qshf/my-project/agentic-rl-infra-lab
python3 scripts/01_packing_contract.py
python3 scripts/07_formal_prompt_trajectory.py
python3 scripts/03_rank_topology.py --dry-run --dp 2 --tp 2
uv run --extra dev pytest -q
```

5090 上跑真实 GPU 实验。默认 Qwen 路径与现有服务器一致，模型、CUDA、PyTorch 都在实验开始前检查：

```bash
bash scripts/server_setup.sh
bash scripts/run_5090_labs.sh /home/ubuntu/models/Qwen/Qwen3-0.6B
```

GPU 运行顺序与教材一致：先 NCCL group，再 FSDP 单步，最后吞吐基线。packing 只有在 varlen attention preflight 通过后才进入真实性能对比。

5090 Blackwell 的 THD attention 使用系统 cuDNN 9.25 派生镜像，并禁用当前失败的 FA4 varlen
自动路径：

```bash
bash docker/build_te_spike.sh
bash docker/build_te_cudnn_system_spike.sh
bash docker/start_te_cudnn_system_lab.sh
docker exec -it agentic-rl-te-cudnn-lab bash
```

THD spike 不需要模型目录；FSDP/Qwen 实验才应将模型目录作为启动脚本的第一个参数。该常驻容器通过
`--gpus all` 看见全部 GPU，但不会在启动时占用显存。单卡实验在运行时选择
一张空闲卡；容器内的 `cuda:0` 会映射为这个选择的物理卡：

```bash
docker exec \
  -e CUDA_VISIBLE_DEVICES=0 \
  -e NVTE_FLASH_ATTN=0 \
  -e NVTE_DEBUG=1 \
  -e NVTE_DEBUG_LEVEL=2 \
  agentic-rl-te-cudnn-lab \
  python scripts/04_megatron_te_thd_spike.py --lengths 128,96 --heads 4 --head-dim 64
```

Qwen/FSDP 或吞吐实验需要足够的空闲显存；当前有服务占用的 GPU 不能因为容器可见而自动用于
训练。

完整依据见 `docs/03-blackwell-megatron-packing-decision.md`。该实验只证明 attention 的正确性，
不是完整 Qwen learner 或吞吐结论。

## Docker GPU Sandbox

优先使用 [Docker 与 FlashAttention 决策](docs/02-docker-flash-attention.md)。它基于 source 项目推荐的 `slimerl/slime:latest`，但会先真实执行 FA2 varlen forward/backward；容器启动或 `import flash_attn` 成功都不算通过。

## 边界

- FSDP 脚本用真实 Qwen、NCCL、FSDP2、AdamW 和 response-only loss，但不包含 rollout 或 GRPO reward 计算；这两部分已在 `slime-agentic-zero-repro` 的 V6 完成。
- topology 脚本构造的是概念性 rank layout，不声称等同于 Megatron 的内部 rank 编号；它用于理解和验证 collectives。
- 真实 Megatron 训练只在 FSDP 数据/损失不变量成立后接入。不要把拼平 token 当成已经完成 packing。
- `prompt_trajectory.py` 是上游样本边界：结构化 messages（user 输入 + LLM 回答）由 tokenizer 的 chat
  template 编码，prompt/answer 的 `loss_mask` 分段可检查；`old_log_probs/advantages/returns` 作为采集时
  随样本携带的字段，`to_learner_sample()` 按第 7 课统一右移到 causal target，并交给 packing/learner 契约。
  它不替代真实 rollout 引擎。

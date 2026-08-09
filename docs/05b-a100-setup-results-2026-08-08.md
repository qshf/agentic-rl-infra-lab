# A100 环境配置与验证报告（2026-08-08）

> 机器：A100-SXM4-40GB（sm_80 Ampere），64 核，94G RAM，196G 磁盘
> 目的：为 5090+A100 双端训练搭好 A100 环境基线

---

## 一、环境配置

### 1.1 基础层

- nvidia-container-toolkit 1.19.1，`nvidia-ctk runtime configure + systemctl restart docker` 配置持久化
- SSH 免密（本地 + 9934 两端 pubkey 加入 authorized_keys），别名 `ssh a100`
- 代码：`/root/agentic-rl-infra-lab`、`/root/slime-agentic-zero-repro`（rsync 同步）
- 模型：`/root/models/Qwen/Qwen3-0.6B`（modelscope 直下，A100 网络全可达）

### 1.2 镜像层次

```
lmsysorg/sglang:latest（60GB，从 9934 分块 rsync 转发，~20 分钟）
  └─ agentic-rl-infra-lab:te-spike          # TE 2.17 + megatron-core 0.18.2
       └─ agentic-rl-infra-lab:te-cudnn-system-spike   # + cuDNN 9.25（apt 包）
```

两层均为预编译 wheel/apt，不含源码编译（sshd 对 load>15 极敏感，此 VPS `docker --cpus` cgroup quota 损坏，不能限核）。

sglang 镜像传输方案（因跨运营商管道流在 95% 处断链，最终采用）：
```
9934 分块 split -b 2G → rsync --partial --inplace 逐块断点续传 → cat 合并 → docker load
```

### 1.3 flash_attn wheel

安装在：`te-cudnn-system-spike` 容器内 `/usr/local/lib/python3.12/dist-packages/flash_attn/`

```
flash_attn-2.8.3+cu13torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl（244MB）
```

备份：`/Volumes/NO NAME/AgentRL-docker/`（本地硬盘）+ `/home/ubuntu/DiskData/`（9934）

容器重建后 `pip install --no-deps /backup/flash_attn-*.whl` 重装。

### 1.4 运行容器

```bash
# SGLang 推理容器（rollout，占 ~18GB 显存）
docker run -d --name sglang-qwen3 --gpus all --network host \
  -v /root/models/Qwen/Qwen3-0.6B:/models/Qwen3-0.6B:ro \
  lmsysorg/sglang:latest python -m sglang.launch_server \
  --model-path /models/Qwen3-0.6B --served-model-name Qwen/Qwen3-0.6B \
  --port 30000 --host 0.0.0.0 --trust-remote-code \
  --mem-fraction-static 0.45 --context-length 4096

# 训练容器（TE/FSDP 实验，余 ~20GB 显存）
docker run -d --name agentic-rl-te-cudnn-lab \
  --gpus device=0 --network host --shm-size=10g \
  -v /root/agentic-rl-infra-lab:/workspace/agentic-rl-infra-lab \
  -v /root/models/Qwen/Qwen3-0.6B:/models/Qwen3-0.6B:ro \
  -v /root/slime-agentic-zero-repro:/workspace/nano \
  agentic-rl-infra-lab:te-cudnn-system-spike \
  bash -lc "exec sleep infinity"

# 容器内装 nano 依赖
docker exec agentic-rl-te-cudnn-lab bash -c "
  pip install --no-deps /workspace/agentic-rl-infra-lab/flash_attn-*.whl
  pip install openai ray python-dotenv datasets accelerate -q
"
```

> SGLang + 训练共享 GPU 0（40GB）：`--mem-fraction-static 0.45` 占 ~18GB，训练侧余 ~20GB。纯训练测试可先停 SGLang 获完整 40GB。

---

## 二、后端验证结果

详见 `04-flash-attn-blackwell-recheck-plan.md` §2，三路结论：

| 路 | 结果 | 说明 |
|---|---|---|
| Path A · FA2 | ✅ PASSED | sm_80 有成熟预编译 wheel，forward+backward 完成 |
| Path B · FA4 | ❌ 架构拒绝 | FA4 要求 sm_90+，sm_80 直接拒绝（与 5090 的 CuTe bug 是不同失败原因）|
| Path C · TE cuDNN | ✅ PASSED | `output_max_abs_error=0.00390625`，parity 通过 |

---

## 三、nano 训练端到端验证

V7.x 测试脚本通过 `NANO_MODEL_PATH` 环境变量适配 A100 路径（`/models/Qwen3-0.6B`）。

### 3.1 验证结果

| 测试 | 结果 |
|------|------|
| `test_v7.3_fsdp_ray.py --world 1`（FSDP 单卡）| ✅ PASSED，weight_v 递增到 4，真 backward，sync≈29s |
| `test_v7.5_packing.py --world 1`（packing 等价）| ✅ PASSED，fp32 loss diff 2.4e-7，cosine 0.99999999 |
| 离线回归（`--offline`）| ✅ 全绿 |

### 3.2 注意事项

- **flash_attn 与 TE 不可同进程**：TE 2.17 `backends.py` 模块 load 时无条件 import `flash_attn.cute`，FA2 wheel 装进后覆盖命名空间导致 TE crash。两路测试须用独立容器（recreate 容器恢复 FA4 镜像层）。
- **训练测试前停 SGLang**：SGLang `--mem-fraction-static 0.45` 占 ~18GB，纯训练（V7.x）显存需求 ~20GB+，需先 `docker stop sglang-qwen3`。
- **容器网络**：训练容器须 `--network host`，否则 `localhost:30000` 指向容器自身 loopback，连不上 SGLang。

---

## 四、全局吞吐基线（纯训练，无 SGLang）

脚本：`scripts/05_throughput_baseline.py`，Qwen3-0.6B，bf16，合成 batch，40GB 全空

| batch_size | seq_len | model tok/s | peak 显存 |
|:---:|:---:|:---:|:---:|
| 1 | 512 | 1,273 | 5.6 GiB |
| 4 | 512 | 4,263 | 11.3 GiB |
| 1 | 1024 | 2,267 | 7.3 GiB |
| 4 | 1024 | **6,437**（最优）| 19.2 GiB |
| 1 | 2048 | 3,973 | 11.3 GiB |
| 2 | 2048 | 6,325 | 19.2 GiB |

**关键规律**：batch_size 是最大杠杆；~19 GiB 显存时达到算力瓶颈（bs=4/seq=1024 ≈ bs=2/seq=2048）；长序列 GEMM 效率更高（相同显存 seq=2048 比 seq=512 快 3×）。40GB 单卡训练余量充足，bs=8/seq=1024 约 35 GiB 可进一步测试。

---

## 五、重建 runbook

详见 `ops/a100-rebuild-runbook.md`（8 步：nvidia-container-toolkit → sglang 镜像 → repo rsync → 两层镜像构建 → flash_attn wheel → 模型下载 → 容器启动 → 验收）。

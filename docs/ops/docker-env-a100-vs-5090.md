# Docker 环境配置：A100 vs 5090（packed attention 后端）

> 目的：把两台机器的镜像层次、各 attention 后端的可用性与安装方式讲清楚，避免"在错误的镜像里跑错误的后端"。
> 关联：后端可用性与吞吐见 [`docs/04-flash-attn-blackwell-recheck-plan.md`](../04-flash-attn-blackwell-recheck-plan.md)；A100 从零重建见 [`docs/ops/a100-rebuild-runbook.md`](a100-rebuild-runbook.md)。

---

## 0. 一句话结论

| | A100（sm_80 Ampere） | 5090（sm_120 Blackwell） |
|---|---|---|
| **首选 packed 后端** | FA2 varlen（唯一有效） | FA2 varlen（最快） |
| **FA4** | ❌ 架构拒绝（需 sm_90+） | ✅ b25 可用（0.86–0.98× FA2） |
| **TE cuDNN THD** | ❌ `No_Backend` → 回退 O(N²) Unfused | ✅ 可用（cuDNN≥9.18.1），但比 FA2 慢 |
| **镜像基底** | 同一套 te-spike 链 | 同一套 te-spike 链 + fa4-spike |

**FA4 不适用于 A100**：`04b` 探针在 A100 直接 `RuntimeError: FA4 architecture not supported: sm_80`（FA4 kernel 面向 Hopper/Blackwell，需 sm_90+）。所以 A100 侧根本不需要 fa4-spike 镜像。

---

## 1. 镜像层次（两机共用的基底链）

两台机器共享同一条镜像继承链，只有最上层按需分叉：

```
lmsysorg/sglang:latest                       # CUDA 13 / PyTorch 2.11 / system cuDNN 9.13
  └─ agentic-rl-infra-lab:te-spike           # + TE 2.17 + megatron-core 0.18.2（预编译 wheel）
       ├─ agentic-rl-infra-lab:te-cudnn-system-spike   # + system cuDNN 9.25（apt 包，held）
       └─ agentic-rl-infra-lab:fa4-spike               # + flash-attn-4[cu13]==4.0.0b25（仅 5090 需要）
```

- `te-spike`（[`docker/Dockerfile.te-spike`](../../docker/Dockerfile.te-spike)）：在 sglang 基底上装 TE，**必须** `--no-build-isolation` 让 TE 的 torch 扩展对齐基底的 PyTorch 2.11，否则 import 时 C++ 符号不兼容。
- `te-cudnn-system-spike`（[`Dockerfile.te-cudnn-system-spike`](../../docker/Dockerfile.te-cudnn-system-spike)）：把 system cuDNN 从 9.13 升到 9.25（`apt install libcudnn9-cuda-13=9.25.0.15-1` + `apt-mark hold`）。**这是 TE cuDNN FusedAttention 能跑的前提**——5090 的 THD 路径要 cuDNN≥9.18.1。
- `fa4-spike`（[`Dockerfile.fa4-spike`](../../docker/Dockerfile.fa4-spike)）：`FROM te-spike` 再 `pip install --upgrade "flash-attn-4[cu13]==4.0.0b25"`。**注意它 `FROM te-spike` 而非 system-cudnn 版**，所以里面**跑不了 TE 的 cuDNN**（缺 system cuDNN，报 `libcudnn_heuristic.so.9: undefined symbol`）。

> `docker/Dockerfile`（`FROM slimerl/slime:latest`）是另一条独立的 rollout/训练主镜像，与上面的 spike 链无关，本文不涉及。

---

## 2. A100 环境配置

### 2.1 用哪些镜像

只需 `te-spike` → `te-cudnn-system-spike` 两层，**不需要 fa4-spike**（FA4 在 sm_80 架构拒绝）。

### 2.2 各后端怎么跑

| 后端 | 镜像 | A100 结果 | 说明 |
|---|---|---|---|
| **FA2 varlen** | te-cudnn-system-spike 内 `pip install --no-deps flash_attn-2.8.3+cu13...whl` | ✅ 唯一有效 packed | 装 FA2 后 TE import 会崩，两路分进程 |
| **TE cuDNN THD** | te-cudnn-system-spike（`NVTE_FLASH_ATTN=0`） | ⚠️ 回退 Unfused | `tex.get_fused_attn_backend` 对 THD_THD_THD 返回 `No_Backend`，走 O(N²) UnfusedDotProductAttention，长序列指数变慢 |
| **FA4** | —— | ❌ 不适用 | `sm_80` 架构拒绝，不装 |

**A100 结论**：packed attention 只能靠 FA2 varlen；TE 虽能 import 但走的是 O(N²) 慢路径，仅作对照。

### 2.3 FA2 wheel（A100 关键）

```
flash_attn-2.8.3+cu13torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl（244MB）
```
`cu13` 大版本一致 + `cxx11abi=TRUE` 一致即可，torch minor（2.10↔2.11）差异不影响。容器重建后 `pip install --no-deps /backup/flash_attn-*.whl` 秒装。**这个 wheel 同时含 sm_80 和 sm_120 kernel image，两机通用。**

---

## 3. 5090 环境配置

### 3.1 用哪些镜像

三层都要：`te-spike` → `te-cudnn-system-spike`（TE 路）+ `fa4-spike`（FA4 路）。

### 3.2 各后端怎么跑

| 后端 | 镜像 | 5090 结果 | 相对 FA2 |
|---|---|---|---|
| **FA2 varlen** | fa4-spike/te-cudnn-system 内装 FA2 wheel | ✅ 最快 | 1.0×（基准） |
| **FA4 varlen** | **fa4-spike**（b25） | ✅ 可用，数值正确 | 0.86–0.98× |
| **TE cuDNN THD** | **te-cudnn-system-spike**（`NVTE_FLASH_ATTN=0`） | ✅ 可用 | 0.54–0.88×（比 FA2 慢 1.1–1.9×）|
| **SDPA** | 任意 | 对照（无 packed 语义） | 慢 |

### 3.3 5090 的三条运行路径（互斥，分容器）

```bash
# 路 A：FA4（+ SDPA）—— fa4-spike，两路可同进程
docker run --rm --gpus all -v $REPO:/workspace/agentic-rl-infra-lab -w /workspace/agentic-rl-infra-lab \
  agentic-rl-infra-lab:fa4-spike \
  python scripts/06_attn_backend_throughput.py --backend fa4 --lengths 1024,768,512 --heads 8 --head-dim 128 --output tmp/attn_bench.jsonl

# 路 B：TE cuDNN —— 必须 te-cudnn-system-spike（fa4-spike 缺 system cuDNN 跑不了 TE）
docker run --rm --gpus all -v $REPO:/workspace/agentic-rl-infra-lab -w /workspace/agentic-rl-infra-lab \
  agentic-rl-infra-lab:te-cudnn-system-spike \
  bash -c "NVTE_FLASH_ATTN=0 python scripts/06_attn_backend_throughput.py --backend te --lengths 1024,768,512 --heads 8 --head-dim 128 --output tmp/attn_bench.jsonl"

# 路 C：FA2 —— 任一镜像内临时装 FA2 wheel（覆盖 flash_attn namespace，隔离最后跑）
docker run --rm --gpus all -v $REPO:/workspace/agentic-rl-infra-lab -w /workspace/agentic-rl-infra-lab \
  agentic-rl-infra-lab:fa4-spike \
  bash -c "pip install --no-deps -q tmp/flash_attn-2.8.3*.whl && python scripts/06_attn_backend_throughput.py --backend fa2 --lengths 1024,768,512 --heads 8 --head-dim 128 --output tmp/attn_bench.jsonl"
```

---

## 4. 冲突矩阵（为什么必须分容器）

| 组合 | 同进程可行？ | 原因 |
|---|:---:|---|
| **FA4 + TE（import）** | ✅ | b25 自带 `flash_attn/cute/interface.py`，TE `backends.py:169` 期望的符号存在，无需 stub |
| **FA4 + TE cuDNN（实跑）** | ❌ | fa4-spike `FROM te-spike` 缺 system cuDNN，TE FusedAttention `libcudnn_heuristic.so.9: undefined symbol`。要实跑 TE 换 te-cudnn-system-spike |
| **FA2 + TE** | ❌ | FA2 wheel 覆盖 `flash_attn` namespace，TE import 期望 FA4 结构 → 崩 |
| **FA2 + FA4** | ❌ | 都占 `flash_attn` 包名，装一个覆盖另一个 |

**关键区分**：FA4 与 TE 是**兼容**的（同 `flash_attn.cute` namespace，b25 补齐 interface）；FA2 与谁都**互斥**（wheel 覆盖整个 namespace）。cuDNN 层面 FA4 与 TE 分属不同镜像基底，实跑仍分容器。

---

## 5. FA2 wheel 备份位置

```
本地硬盘：/Volumes/NO NAME/AgentRL-docker/
9934：    /home/ubuntu/DiskData/
5090租机：/root/flash_attn-2.8.3+cu13torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
```

容器/实例重建后从任一处 `pip install --no-deps` 重装即可，无需重新编译。

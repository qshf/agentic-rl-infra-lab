# Flash-Attention 三路后端方案 —— 设计与实验结果

> 背景：`03-blackwell-megatron-packing-decision.md`（2026-07-29）下结论：FA varlen 在 Blackwell 不可用、TE+cuDNN 是正路。本文在约 10 天后重检三路方案，并在 A100（sm_80）完整验证。5090（sm_120）部分待补。

---

## 1. 三路方案设计

| 路 | 后端 | 核心特性 | A100 sm_80 预期 | 5090 sm_120 预期 |
|---|---|---|---|---|
| **A · FA2** | flash-attn 2.x varlen | IO-aware O(N) HBM，长序列高效 | sm_80 成熟，有预编译 wheel | 需源码编译 `TORCH_CUDA_ARCH_LIST=12.0`，产物未知 |
| **B · FA4** | flash-attn 4.x beta | 新 Blackwell kernel | 大概率架构拒绝（需 sm_90+）| 架构合要求，但 `4.0.0b15` varlen 有 CuTe bug |
| **C · TE cuDNN** | TransformerEngine + cuDNN 9.25 | 生产级稳定 | PASSED（成熟基线）| 已 PASSED（正路）|

**验收原则**（对齐 03 §5）：必须完成 varlen/THD **forward + backward**，只 import 成功不算通过。

---

## 2. A100（sm_80）实验结果

环境：`agentic-rl-infra-lab:te-cudnn-system-spike`，A100-SXM4-40GB，torch 2.11+cu130，bf16

| 路 | 脚本 | 结果 | 关键输出 |
|---|---|---|---|
| **A · FA2** | `04_flash_attn_preflight.py` | ✅ **PASSED** | `out.shape=[2,64,8,64]`，forward+backward 完成 |
| **B · FA4** | `04b_flash_attn4_varlen_preflight.py` | ❌ **架构拒绝** | `RuntimeError: FA4 architecture not supported: sm_80`（需 sm_90+）|
| **C · TE cuDNN** | `04_megatron_te_thd_spike.py --lengths 128,96` | ✅ **PASSED** | `output_max_abs_error=0.00390625`，grad error<0.0074，parity 通过 |

**FA2 安装方案（血泪后的正解）**：源码编译 → load 飙至 89 → sshd 锁死（此 VPS `docker --cpus` cgroup 损坏）。正解：官方 GitHub Release 预编译 wheel：
```
flash_attn-2.8.3+cu13torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
```
cu13 大版本一致 + cxx11abi=TRUE 一致，torch minor（2.10→2.11）差异不影响。`pip install --no-deps` 秒装。

**TE 与 FA2 不可同进程**：TE 2.17 `backends.py:169` 在模块 load 时无条件 `from flash_attn.cute.interface import ...`，FA2 wheel 覆盖 `flash_attn` 命名空间后 TE import 崩溃。两路必须分进程运行。

---

## 3. 5090（sm_120）实验结果（2026-08-09）

环境：`agentic-rl-infra-lab:te-cudnn-system-spike`，RTX 5090 sm_120，torch 2.11+cu130，bf16

| 路 | 脚本 | 结果 | 关键输出 |
|---|---|---|---|
| **A · FA2** | `04_flash_attn_preflight.py` | ✅ **PASSED** | `gpu=NVIDIA GeForce RTX 5090 capability=sm_120`，`grad_norm=0.0619`，forward+backward 完成 |
| **B · FA4** | `04b_flash_attn4_varlen_preflight.py` | ❌ **CuTe 编译错**（同旧机）| `flash_fwd.py:392 ValueError: Operation creation failed`——与 2026-07-29 旧机结论一致，`4.0.0b15` varlen bug 未修 |
| **C · TE cuDNN** | `04_megatron_te_thd_spike.py --lengths 128,96` | ✅ **PASSED** | `output_max_abs_error=0.00390625`，grad error<0.0074，parity 通过 |

**FA2 关键发现**：官方 `cu13torch2.10` 预编译 wheel（同 A100 所用的那个）**包含 sm_120 kernel image**，无需源码编译，`pip install --no-deps` 秒装即可在 5090 上跑 FA2 varlen。旧机上源码编译是走了弯路。

**FA4 失败分析**：新机（sm_120）与旧机同一版本同一报错，确认 `4.0.0b15` 的 varlen CuTe bug 尚未修复。重检条件不变：版本超过 `4.0.0b15` 且 release note 明确提到 Blackwell varlen fix。

---

## 3b. FA4 `4.0.0b25` 重检——**PASSED**（2026-08-09，bench5090）

环境：`agentic-rl-infra-lab:fa4-spike`（`FROM te-spike` + `pip install --upgrade "flash-attn-4[cu13]==4.0.0b25"`），RTX 5090 sm_120，torch 2.11+cu130，bf16。机器 `ssh root@223.109.239.36 -p 15016`。

| 路 | 脚本 | 结果 | 关键输出 |
|---|---|---|---|
| **B · FA4** | `04b_flash_attn4_varlen_preflight.py` | ✅ **PASSED** | 入口 `flash_attn.cute.flash_attn_varlen_func`；`lengths=[5,3] grad_finite=True`、`lengths=[128,96] grad_norm=0.002989 grad_finite=True`，forward+backward 完成 |

**为什么这次通了**：changelog **b21** 明确修了 sm_120——`Fix CuTe SM120 compile-time argument handling`（#2671）+ `Implement Pack-GQA on SM120`（#2656），正对 b15 varlen 在 CuTe 编译期 `Operation creation failed` 那类失败。b25（2026-08-05）已含此修复。满足 §3 记录的重检条件（版本 > b15 且 sm_120 相关 fix）。

**安装陷阱**：`te-spike` 基础镜像自带 b15，Dockerfile 若只写 `pip install "flash-attn-4[cu13]"`（无 `--upgrade`）pip 会认为需求已满足、停在 b15。必须 `--upgrade` 或 pin `==4.0.0b25`。

### 3b.0 实验方法（四路吞吐/parity 怎么做的）

**代码**：`scripts/06_attn_backend_throughput.py`（吞吐）、`scripts/06b_attn_backend_parity.py`（数值）。一次运行只测一路（`--backend te/fa2/fa4/sdpa`），结果 append 到同一个 jsonl / pt，最后 `--compare` 汇总。

**计时逻辑**（`measure()`）：warmup 5 步触发 CuTe/cuDNN JIT 编译与 kernel cache；正式 50 步，计时前后各 `torch.cuda.synchronize()`（GPU 异步，不同步会测成"发射时间"而非"执行完成时间"）。每步都跑 **forward + backward**（`out.square().mean().backward()`），测的是训练一步的完整时延。四路共用 `_make_qkv` 与 `measure`，唯一差异是那一行 attention 调用，保证公平。

**环境冲突与解决**：三后端装一起会互相打架，根因是抢 `flash_attn` 包名 + 底层 cuDNN 库。

| 冲突 | 现象 | 解决 |
|---|---|---|
| **FA2 ↔ TE** | FA2 wheel 覆盖 `flash_attn` namespace，TE `backends.py:169` 无条件 `from flash_attn.cute.interface import...`（期望 FA4 结构）→ import 崩 | 分进程/分容器；FA2 隔离最后跑 |
| **FA4 ↔ TE cuDNN** | fa4-spike（`FROM te-spike`）缺 system cuDNN，TE `libcudnn_heuristic.so.9: undefined symbol` | TE 只在 `te-cudnn-system-spike` 跑 |
| **FA4 ✔ TE import** | b25 自带 `cute/interface.py`，TE import 层不再冲突（见 §3b.3） | 无需 stub |

因此四路**不是一个环境跑完**，而是拆三个容器，各写进宿主机共享的 `tmp/attn_bench.jsonl`（bind mount），退出后统一 compare：

```
FA4 + SDPA  →  fa4-spike                 (b25，两路同进程)
TE          →  te-cudnn-system-spike     (NVTE_FLASH_ATTN=0 强制走 cuDNN)
FA2         →  fa4-spike 内临时 pip 装 FA2 wheel  (装完 flash_attn 即变 FA2，隔离最后跑)
```

**配置含义**：`--lengths` 是一个 packed batch 内**每条变长序列的 token 数**。`[1024,768,512]` = 3 条序列(长 1024/768/512)拼成 flat `[T,H,D]`，`total_T=2304`，`cu_seqlens=[0,1024,1792,2304]` 标边界；varlen kernel 靠它隔离样本、跳过 padding。SDPA 不认 `cu_seqlens`，必须 padding 到 `max_seqlen`（把 768/512 补到 1024），故更慢、显存更高。四路故意让 token 数与 `H×D` 一起从小(224 tok,4×64)长到大(4608 tok,16×128)：小配置暴露 kernel launch 固定开销，大配置暴露 kernel 计算速度——这解释了为何 FA4/FA2 对 TE 的优势在小配置最大(1.85×)、大配置收窄(1.14×，TE ~1ms 固定 dispatch 被大 batch 摊薄)。

### 3b.1 数值 parity（2026-08-09）

`06b_attn_backend_parity.py --backends fa4,sdpa`（fa4-spike，bf16，lengths=128,96，H=8 D=128）。SDPA 走纯 math 后端作 reference。

| 对比 | out cosine | q_grad cosine | k_grad cosine | v_grad cosine |
|---|---|---|---|---|
| **FA4 vs SDPA** | 0.99999821 | 0.99999589 | 0.99999642 | 0.99392211 |

FA4 forward+backward 与数学 reference 吻合到 bf16 精度（max_abs ~1.6e-2 = bf16 量化级）。**FA4 数值正确**。

> 附带发现（与 FA4 无关）：`06b` 的 TE runner backward 梯度异常（`q_grad_norm=2477` vs FA4/SDPA 的 ~102，cosine 仅 0.31），forward 正常。已 PASSED 的 TE parity 用的是 `04_megatron_te_thd_spike.py`，此处 `06b` 的 TE 反向路径另有 bug，待单独查，不影响 FA4 结论。

### 3b.2 四路吞吐对比（2026-08-09，RTX 5090 sm_120）

`06_attn_backend_throughput.py`，warmup=5 steps=50，bf16。FA4/SDPA 在 fa4-spike、TE 在 te-cudnn-system-spike、FA2 装 2.8.3 wheel 分进程跑。

| config | total_T | H×D | fa2 ms | **fa4 ms** | te ms | sdpa ms | FA4/FA2 | FA4/TE |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|
| [128,96] | 224 | 4×64 | 0.500 | **0.513** | 0.950 | 0.801 | 0.98× | 1.85× |
| [512,384] | 896 | 8×64 | 0.508 | **0.588** | 0.961 | 0.835 | 0.86× | 1.64× |
| [1024,768,512] | 2304 | 8×128 | 0.512 | **0.540** | 0.971 | 1.047 | 0.95× | 1.80× |
| [2048,1536,1024] | 4608 | 16×128 | 0.924 | **0.985** | 1.117 | 1.979 | 0.94× | 1.14× |

**结论**：FA4 b25 吞吐 = FA2 的 **0.86–0.98×**（略慢，beta 未极致调优），但比 TE 快 **1.14–1.85×**、比 SDPA 快更多。显存与 FA2 完全一致。**FA4 现阶段还没打败 FA2 varlen**，作为 beta 已相当接近；后续版本可能反超。

### 3b.3 FA4 与 TE 同进程共存（2026-08-09）

b15 时代 TE 2.17 `backends.py:169` 无条件 `from flash_attn.cute.interface import ...`，而 b15 缺 `cute/interface.py` → 需注入 stub（见 doc 08 §3.2）。**b25 已原生提供 `flash_attn/cute/interface.py`**：`import transformer_engine.pytorch` + `from flash_attn.cute.interface import flash_attn_varlen_func` 在同一进程内均成功，**stub 不再需要**。

> 注意区分：**FA4 与 TE 兼容**（同 namespace，b25 补齐了 interface）；**FA2 与 TE 才互斥**（FA2 wheel 覆盖 `flash_attn` namespace，TE import 崩）。另：`fa4-spike` 镜像里 TE 的 cuDNN FusedAttention 无法运行（`FROM te-spike` 缺 system cuDNN，`libcudnn_heuristic.so.9: undefined symbol`）——TE 实跑仍需 `te-cudnn-system-spike`。共存指的是 import 层面不冲突。

---

## 4. 决策含义（更新后）

| 结论 | 说明 |
|---|---|
| **FA2 双机均可用** | A100 sm_80 ✅ + 5090 sm_120 ✅，同一个预编译 wheel 覆盖两架构 |
| **FA2 是新首选**（取代 TE cuDNN）| A100 上 TE cuDNN 根本不支持 THD（packed）格式（`tex.get_fused_attn_backend` 对 THD_THD_THD 返回 `No_Backend`），回退 UnfusedDotProductAttention（O(N²)）；FA2 varlen 是 A100 上唯一有效的 packed attention 后端。5090 上 TE cuDNN 支持 THD（cuDNN>=9.18.1），但 FA2 仍快 1.9×。详见 `06-attn-backend-throughput-a100-2026-08-09.md` |
| **TE cuDNN 降为对照基线** | 两机均 PASSED，保留作回退路径；FA2 可用时不作首选 |
| **FA4 5090 可用（b25）但暂不作首选** | `4.0.0b25` 在 sm_120 上 varlen forward+backward PASSED（b21 #2671 修了 CuTe SM120 编译期处理）、数值与 SDPA reference 吻合到 bf16、吞吐比 TE 快 1.1–1.85×——但仍是 FA2 的 0.86–0.98×，未反超 FA2。A100 sm_80 仍架构门槛拒绝。**FA4 与 TE import 兼容（b25 补齐 cute/interface，无需 stub）**，与 FA2/TE 互斥不同。详见 §3b |
| **v8-5090 分支可改走 FA2 路径** | 原计划保留块对角 mask 偏离 #7 作为 5090 暂缓方案；现 FA2 预编译 wheel 已验证，**偏离 #1+#7 在 5090 上也可退休**，与 v8-a100 方案对齐 |

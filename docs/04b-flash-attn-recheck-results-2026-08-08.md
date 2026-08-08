# RTX 5090 Flash-Attention 三路重检 —— 结果与决策

> 日期：2026-08-08
> 状态：路 C 已跑（PASSED）、路 B 已跑（失败，同 03）、路 A 部分（FA2 源码编译在 5090
> 掉线时中断，产物待补）。本文是 `04-flash-attn-blackwell-recheck-plan.md` 的 §5 输出。
> 执行环境：5090 服务器容器 `agentic-rl-te-cudnn-lab`（id `0786652737b2`），
> 镜像 `agentic-rl-infra-lab:te-cudnn-system-spike`，sm_120 / torch 2.11.0+cu130 / CUDA 13.0。

## 0. 一句话结论

三路重检**未推翻 03**：TE cuDNN 仍是唯一实测可用的 packed 训练后端；FA4（同一 `4.0.0b15`）
varlen 仍在 CuTe 编译阶段失败；FA2 在本镜像里**根本没装**（不是"装了但缺 sm_120 kernel"）。
命中计划 §5 决策表第 2 行：**确认 03 结论未变，nano 保持显式块对角 mask**。另有两处
表述需更正（见 §4），一处产物待补（5090 FA2 源码编译，见 §3）。

## 1. 三路结果

### 路 C · TE cuDNN —— ✅ PASSED（基线，用户在容器内直接跑）

`scripts/04_megatron_te_thd_spike.py`，`lengths=[128,96]`：

```
output_max_abs_error = 0.00390625
q/k/v grad max abs error = 0.0074 / 0.0066 / 0.0033
te_grad_norm = 0.0361  peak_mem = 2.53 MiB
PASSED: TE THD forward/backward and per-sequence parity
```

与 03 §8.2 试验 F 数值一致（`output 0.00390625`、grad error 0.00737）。环境健康，作对照基线。

### 路 A · FA2 —— ❌ 不可用，但失败机制与 03/计划的先验不同

**计划先验**（§2 / §4）："预期失败（无 sm_120 kernel image）"。**实测真相更基础：FA2 根本没安装。**

- `import flash_attn` 得到的是一个**空命名空间包**：`__file__=None`、无 `__version__`、
  顶层 symbols 全空；目录 `/usr/local/lib/python3.12/dist-packages/flash_attn/` 里只有一个
  `cute/` 子文件夹（那是 FA4 的，见路 B）。
- `pip show flash-attn` → `Package(s) not found`。旁边却有 `flash_attn_4-4.0.0b15.dist-info`。
- 报错（`04_flash_attn_preflight.py`）：
  ```
  gpu=NVIDIA GeForce RTX 5090 capability=sm_120
  ImportError: cannot import name 'flash_attn_varlen_qkvpacked_func' from
    'flash_attn' (unknown location)
  RuntimeError: flash-attn v2 varlen API is absent; the optional direct-FA2 path cannot run.
  ```
  即：不是"kernel 缺 sm_120 架构"，而是**这个符号从来不存在于本环境**（te-cudnn 镜像自带
  的是 FA4，不是 FA2）。

**要真正测"FA2 编译出来能否在 sm_120 跑"，必须单独源码编译 FA2**（本环境 torch 2.11+cu13 /
py3.12 / Blackwell 无任何预编译 wheel，PyPI 的 `flash-attn` 只有 sdist）。已在 5090 容器内
启动源码编译（`MAX_JOBS=16 TORCH_CUDA_ARCH_LIST=12.0 FLASH_ATTENTION_FORCE_BUILD=TRUE
pip install flash-attn==2.8.3.post1`，`docker exec -d`，日志 `/tmp/fa2_build.log`）：

- 已越过 `setup.py` / arch 检测——**FA2 的构建系统接受了 `sm_120`**，进入 `build_ext`，
  151 个 nvcc/cicc 进程编译 `flash_attn_2_cuda` 模板（已比 03 §3.3 假设的"官方不支持"走得更远）；
- 编译进行中 **5090 服务器整机掉线**（ICMP 100% 丢包 + 端口 refused，provider/网络层，
  非编译压垮——编译只用 CPU、`MAX_JOBS=16` 峰值内存远低于 98G free）；
- 编译是 `docker exec -d` 后台跑，产物/日志留在容器，**服务器恢复后可直接续看**。

> **待补（§3）**：5090 恢复后读 `/tmp/fa2_build.log` 定编译结果（成功/编译失败），若成功
> 再跑 `04_flash_attn_preflight.py` 看**运行时**是否报 `no kernel image for sm_120`——那才是
> 03 §3.3 真正要验的点（编译通过 ≠ 运行时有 sm_120 内核）。

### 路 B · FA4 —— ❌ varlen 仍失败（03 结论未变，用同一版本证实）

**意外**：te-cudnn 镜像里**已装 `flash_attn_4-4.0.0b15`**（正是 03 §8.2 测的版本；容器离线
拿不到更新 beta，`pip index versions flash-attn-4` → 不可达，故 build 新 `fa4-spike` 镜像也是
同一版，无增量信息）。直接用**正确入口**实测：

- 真实 API **不是**计划猜的 `flash_attn_varlen_qkvpacked_func`，而是
  **`flash_attn.cute.flash_attn_varlen_func(q, k, v, cu_seqlens_q=…, cu_seqlens_k=…,
  max_seqlen_q=…, max_seqlen_k=…, causal=True)`**——分离 q/k/v（非 qkvpacked）。
  （dense 入口是 `flash_attn.cute.flash_attn_func`。）
- `[5,3]` 冒烟即挂，**forward 未到**，CuTe 编译阶段 layout/coordinate 错，与 03 §8.2 逐字一致：
  ```
  error: expects `coord` and shape of view are weakly congruent, but got
    '!cute.layout<"(?,?):(?{i64 div=8},1)">', '!cute.coord<"(_,_,?)">'
  at flash_attn/cute/flash_fwd.py:392  mO_cur = seqlen.offset_batch_Q(mO, batch_idx, dim=3, ragged=ragged)...
  → cute.compile(...) → generate_mlir → kernel launch 失败
  ```

结论：FA4 `4.0.0b15` varlen THD 在 sm_120 仍不可用，10 天内无变化（同版本、同症状）。

## 2. §5 四项证据汇总

| 路 | 镜像 tag + 版本 + capability | 实际后端 | forward/backward + grad 有限 | 失败报错 |
|---|---|---|---|---|
| C · TE | te-cudnn-system-spike / cuDNN 9.25 / sm_120 | cuDNN FusedAttention sub-backend 1 | 都完成，grad 有限、parity<0.08 | — |
| A · FA2 | te-cudnn-system-spike / **FA2 未安装** / sm_120 | 无（import 即失败）| 未到 | `ImportError: cannot import name flash_attn_varlen_qkvpacked_func ... (unknown location)`；源码编译产物待补 |
| B · FA4 | te-cudnn-system-spike / flash_attn_4 **4.0.0b15** / sm_120 | FA4 CuTe（`flash_attn.cute.flash_attn_varlen_func`）| 未到（forward 前 CuTe 编译失败）| `expects coord and shape ... weakly congruent`（flash_fwd.py:392）|

## 3. 待补：5090 FA2 源码编译产物

5090 恢复后执行（一条命令定编译结果）：
```bash
ssh 5090 'docker exec 0786652737b2 sh -c "grep EXIT_CODE /tmp/fa2_build.log; \
  grep -iE \"error:|no kernel image|fatal\" /tmp/fa2_build.log | head; tail -5 /tmp/fa2_build.log"'
```
若 `EXIT_CODE=0`（编译成功），再验**运行时**是否有 sm_120 内核：
```bash
ssh 5090 'docker exec 0786652737b2 python /workspace/agentic-rl-infra-lab/scripts/04_flash_attn_preflight.py'
```
三种可能：①编译失败（记录报错，坐实 03 §3.3）；②编译成功但运行时 `no kernel image for sm_120`
（03 §3.3 的真正预测得实测确认）；③意外全过（需重跑 parity 才可信，import≠数值对）。

## 4. 需更正的既有表述（对齐 §5 决策表第 2 行）

1. **03 / 计划对 FA2 失败机制的描述要更正**：不是"装了 FA2 但缺 sm_120 kernel image"，而是
   **te-cudnn 镜像根本没装 FA2**（`import flash_attn` 是空命名空间包）。03 §2 表述"SGLang 镜像
   不导出 FA2 varlen API"方向对，但计划 §2/§4 的"预期失败（无 sm_120 kernel image）"给错了
   机制——否则以后有人会去找一个根本不存在的 kernel image。真正的"无 sm_120 kernel"命题要靠
   §3 的源码编译产物来验。
2. **nano `slime-agentic-zero-repro` v7.5 里"5090 无 TE"的表述要更正**：TE cuDNN 路**其实可用**
   （路 C PASSED），只是本项目 venv 没装那套 te-cudnn 镜像；v7.5 选显式块对角 mask 是因为
   nano 训练走自己的 FSDP2 venv（无 TE、无 flash-attn），不是"5090 装不了 TE"。
3. **记录正确的 FA4 varlen 入口**（供将来 b16+ 修好后接入用，免再从零摸 API）：
   `flash_attn.cute.flash_attn_varlen_func`，分离 q/k/v + `cu_seqlens_q/k` + `max_seqlen_q/k`。

## 5. 决策（§5 决策表第 2 行）

- **确认 03 结论未变**：TE cuDNN 是 5090 上唯一实测可用的 packed 训练后端；FA4 varlen 仍不可用。
- **nano 保持显式块对角 mask** 作零依赖正确性路径（v7.5 偏离 #7 不变）；不接入 FA4。
- **不做**：不接入 nano、不改 `_packed_backward`、不做端到端 GRPO、不做吞吐 benchmark
  （对齐计划 §6 范围护栏）。
- **待办**：①5090 恢复后补 FA2 源码编译产物（§3）；②按 §4 更正 03/计划/v7.5 三处表述
  （更正 v7.5 属 nano repo，需单独确认后再动）。

## 6. 新增文件说明（本次重检）

- `docker/Dockerfile.fa4-spike` + `docker/build_fa4_spike.sh`：FA4 隔离镜像。**实测发现
  te-cudnn 镜像已含 FA4 b15**，故本次未用该镜像（直接在 te-cudnn 容器内测 FA4）。保留供将来
  需隔离**更新** beta 时用。
- `scripts/04b_flash_attn4_varlen_preflight.py`：FA4 探针。初版猜的入口名
  `flash_attn_varlen_qkvpacked_func` 与实测的 `flash_attn.cute.flash_attn_varlen_func` 不符；
  脚本已用"自动发现 varlen 入口"兜底，但**建议后续改成直接用实测入口**（self-contained，
  升级 beta 一跑即知修没修）。

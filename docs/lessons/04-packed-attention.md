# 第 4 课：packing 为什么必须由 attention 知道边界

## 这课解决什么

padding 很简单，但浪费计算。比如长度 `[5,3]` 的两条轨迹做成 dense batch，需要按两条长度 5
的序列计算，其中第二条有 2 个 padding token。

packing 把真实 token 连起来：

```text
A: A0 A1 A2 A3 A4
B: B0 B1 B2
flat: A0 A1 A2 A3 A4 B0 B1 B2
cu_seqlens: [0, 5, 8]
```

`cu_seqlens` 是边界表：A 从 0 到 5，B 从 5 到 8。attention 必须读取它，否则 B 会看到 A，
训练语义会变错。

## 先记住 THD

`thd` 是 Q/K/V 的形状约定：

```text
T = 所有轨迹拼起来的 token 总数
H = attention heads
D = 每个 head 的维度
Q/K/V input = [T, H, D]
```

不要把 `thd` 当作某个算法；它只是 packed attention 使用的数据排布名称。

## 实验：在 5090 上验证 fused packed attention

首次构建：

```bash
cd /home/ubuntu/agentic-rl-infra-lab
bash docker/build_te_spike.sh
bash docker/build_te_cudnn_system_spike.sh
bash docker/start_te_cudnn_system_lab.sh
```

运行：

```bash
docker exec \
  -e CUDA_VISIBLE_DEVICES=0 \
  -e NVTE_FLASH_ATTN=0 \
  -e NVTE_DEBUG=1 \
  -e NVTE_DEBUG_LEVEL=2 \
  agentic-rl-te-cudnn-lab \
  python \
  scripts/megatron_te_thd_spike.py --lengths 128,96 --heads 4 --head-dim 64
```

`--gpus all` 只让容器看见全部 GPU，不会为训练腾出显存。运行前用 `nvidia-smi` 找到实际空闲
的物理卡，再替换 `CUDA_VISIBLE_DEVICES=0`。

## 观察什么

- 日志有 `Selected backend = FusedAttention`。
- `qkv_layout` 是 `thd_thd_thd`。
- `PASSED: TE THD forward/backward and per-sequence parity` 出现。

脚本会把 packed 输出与“每条序列单独做 causal attention”的 reference 比较。通过表示 A/B
边界、forward、backward 都一致。

为什么关闭 FA4：当前服务器已实际复现 FA4 varlen THD 失败。详细原因在
[后端决策记录](../03-blackwell-megatron-packing-decision.md)。

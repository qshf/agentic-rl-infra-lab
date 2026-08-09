# A100 重新配置 runbook

> 适用场景：A100 实例到期后重租新实例，或重装系统，从零恢复训练环境。
> 预计耗时：30–40 分钟（镜像传输 20 分钟 + 构建 10 分钟 + 验证 5 分钟）
> 前提：本地 SSH 别名 `a100` 已配，免密 pubkey 已装。

---

## Step 1 · 装 nvidia-container-toolkit

```bash
ssh a100 '
apt-get update -q && apt-get install -y nvidia-container-toolkit
nvidia-ctk runtime configure --runtime=docker
systemctl restart docker
docker run --rm --gpus all nvidia/cuda:12.0-base-ubuntu22.04 nvidia-smi
'
```

验收：`nvidia-smi` 能看到 A100 即可。

---

## Step 2 · 传 sglang 基础镜像（从 9934 → A100）

9934 已有 `lmsysorg/sglang:latest`（29.6GB 压缩，解压 60GB），比从 DockerHub 拉快很多。

```bash
# 在本地执行；9934 机房出口比家宽快，只用 9934 单发
ssh 9934 '
cd /home/ubuntu/DiskData
# 若还没有分块文件则重新 split（已有则跳过）
if [ ! -f sglang.tar.gz.part-000 ]; then
  docker save lmsysorg/sglang:latest | pigz > sglang.tar.gz
  split -b 2G sglang.tar.gz sglang.tar.gz.part-
fi
# 逐块断点续传
for f in sglang.tar.gz.part-*; do
  while ! rsync --partial --inplace -P $f root@<A100_IP>:/root/$f -e "ssh -p 24116"; do
    echo "retry $f"; sleep 5
  done
done
'

# A100 上合并 + 载入
ssh a100 '
cd /root
cat sglang.tar.gz.part-* | pigz -d | docker load
rm sglang.tar.gz.part-*
docker images | grep sglang
'
```

> A100 IP 换成当次实例的实际 IP（移动或电信线路均可，端口 24116）。
> 9934 → A100 实测速率 ~10–13 MB/s；约 20 分钟。

---

## Step 3 · 同步 infra-lab repo

```bash
rsync -az --exclude '.git' --exclude '__pycache__' \
  /Users/qshf/my-project/agentic-rl-infra-lab/ \
  a100:/root/agentic-rl-infra-lab/
```

---

## Step 4 · 构建训练镜像

两层叠加，全部是 pip/apt 预编译包，**不源码编译任何东西**，不压 sshd。

```bash
ssh a100 '
cd /root/agentic-rl-infra-lab

# Layer 1: te-spike（TE 2.17 + megatron-core 0.18.2，约 5 分钟）
docker build -f docker/Dockerfile.te-spike \
  -t agentic-rl-infra-lab:te-spike . 2>&1 | tail -5

# Layer 2: te-cudnn-system-spike（升 cuDNN 9.25，约 1 分钟）
docker build -f docker/Dockerfile.te-cudnn-system-spike \
  -t agentic-rl-infra-lab:te-cudnn-system-spike . 2>&1 | tail -5

docker images | grep agentic-rl
'
```

---

## Step 5 · 装 flash_attn wheel

**备份位置**（两份，任选）：
- 本地外置硬盘：`/Volumes/NO NAME/AgentRL-docker/flash_attn-2.8.3+cu13torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl`
- 9934：`/home/ubuntu/DiskData/flash_attn-2.8.3+cu13torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl`（需先从本地推过去，见下）

A100 网络可达 GitHub 时直接下：
```bash
ssh a100 'wget -q "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu13torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl" -O /root/flash_attn-2.8.3+cu13torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'
```

不可达时从本地硬盘发：
```bash
# 本地 → A100（直接 rsync）
rsync -az '/Volumes/NO NAME/AgentRL-docker/flash_attn-2.8.3+cu13torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl' \
  a100:/root/

# 或从 9934 转发（先确认 9934 有备份）：本地 → 9934 → A100 需中转，不如直接用本地硬盘
```

```bash
# 容器内安装（装进运行中的训练容器，不重建镜像）
ssh a100 'docker exec agentic-rl-te-cudnn-lab \
  pip install --no-deps /root/flash_attn-2.8.3+cu13torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'

# 容器内安装
ssh a100 'docker run --rm \
  -v /root:/backup \
  agentic-rl-infra-lab:te-cudnn-system-spike \
  pip install --no-deps /backup/flash_attn-2.8.3+cu13torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'
```

> ⚠️ 每次 `docker run --rm` 安装后不保留。若要持久化：
> 1. 用 `docker exec` 装进长期容器（推荐，见 Step 7）；或
> 2. 在 Dockerfile.te-cudnn-system-spike 里加一行 `COPY + pip install`（固化进镜像）。

---

## Step 6 · 下载模型

A100 网络全可达（不像 5090 需离线搬运），直接拉：

```bash
ssh a100 '
mkdir -p /root/models/Qwen
pip install modelscope -q
python3 -c "
from modelscope import snapshot_download
snapshot_download(\"Qwen/Qwen3-0.6B\", cache_dir=\"/root/models\")
"
'
```

---

## Step 7 · 启动容器

```bash
# SGLang 推理容器（rollout 用）
ssh a100 'docker run -d --name sglang-qwen3 \
  --gpus all --network host \
  -v /root/models/Qwen/Qwen3-0.6B:/models/Qwen3-0.6B:ro \
  lmsysorg/sglang:latest python -m sglang.launch_server \
  --model-path /models/Qwen3-0.6B --served-model-name Qwen/Qwen3-0.6B \
  --port 30000 --host 0.0.0.0 --trust-remote-code \
  --mem-fraction-static 0.45 --context-length 4096'

# 训练容器（FSDP + TE 实验用）
ssh a100 'docker run -d --name agentic-rl-te-cudnn-lab \
  --gpus device=0 --network host --shm-size=10g \
  -v /root/agentic-rl-infra-lab:/workspace/agentic-rl-infra-lab \
  -v /root/models/Qwen/Qwen3-0.6B:/models/Qwen3-0.6B:ro \
  -v /root/slime-agentic-zero-repro:/workspace/nano \
  agentic-rl-infra-lab:te-cudnn-system-spike \
  bash -lc "exec sleep infinity"'

# 训练容器内装 flash_attn + nano 依赖
ssh a100 'docker exec agentic-rl-te-cudnn-lab bash -c "
  pip install --no-deps /root/flash_attn-*.whl
  pip install openai ray python-dotenv datasets accelerate -q
"'
```

> SGLang 与训练容器共享 GPU 0（40GB）：SGLang 占 `--mem-fraction-static 0.45`（~18 GB），
> 训练侧剩 ~20 GB，V7.3 端到端测试实测够用。
> 若只做纯训练测试（不需要 SGLang rollout），停 SGLang 可获完整 40GB。

---

## Step 8 · 验收

```bash
# SGLang 探活（/health warmup 期 503，用真实推理探活）
ssh a100 'curl -s http://127.0.0.1:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"Qwen/Qwen3-0.6B\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4}" \
  | python3 -c "import sys,json; print(json.load(sys.stdin)[\"choices\"][0][\"message\"][\"content\"])"'

# TE 基线验证
ssh a100 'docker exec agentic-rl-te-cudnn-lab \
  python3 /workspace/agentic-rl-infra-lab/scripts/04_megatron_te_thd_spike.py --lengths 128,96'
# 期望：PASSED: TE THD forward/backward and per-sequence parity

# FA2 验证
ssh a100 'docker exec agentic-rl-te-cudnn-lab \
  python3 /workspace/agentic-rl-infra-lab/scripts/04_flash_attn_preflight.py'
# 期望：FA2 varlen forward+backward PASSED

# nano V7.3 端到端
ssh a100 'docker exec agentic-rl-te-cudnn-lab bash -c "
  cd /workspace/nano && \
  PYTHONPATH=/workspace/nano NANO_MODEL_PATH=/models/Qwen3-0.6B \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python3 scripts/test_v7.3_fsdp_ray.py --world 1
"'
# 期望：[V7.3] PASSED，weight_v 递增到 4
```

---

## 注意事项

- **sshd 极脆弱（load>~15 即 banner timeout）**：`docker --cpus` 在这台 VPS 上不生效（cgroup quota 损坏），`--cpuset-cpus` 也只能部分缓解。**绝不在 A100 上源码编译任何重东西**（flash-attn、TE 等），只用预编译 wheel/apt 包。
- **SGLang 启动需 60–90 秒 warmup**，warmup 期间 `/health` 持续返回 503，用真实推理请求探活。
- **训练容器重建后需重装 flash_attn + nano 依赖**（Step 7 最后两行），因为 wheel 装在容器层而非镜像层。若频繁重建，考虑把 flash_attn 固化进 Dockerfile.te-cudnn-system-spike。

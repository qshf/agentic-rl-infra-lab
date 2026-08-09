"""torchrun 调试启动器：在 torchrun 多进程下，仅让 rank 0 打开 debugpy 端口并等待
VS Code attach，其余 rank 正常执行、会在第一个集合通信处阻塞等待 rank 0 加入。

容器内用法（4 卡 FSDP，挤 vLLM 之外的剩余显存）：
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    torchrun --standalone --nproc_per_node=4 scripts/debug_torchrun.py \
        --port 5678 scripts/02_fsdp_one_step.py --model-path /models/Qwen3-0.6B

参数：
    --port N            rank 0 监听的 debugpy 端口（默认 5678）
    <target> <args...>  被调试的目标脚本及其自身参数（原样透传）
"""

from __future__ import annotations

import os
import runpy
import sys


def main() -> None:
    argv = sys.argv[1:]

    port = 5678
    if argv and argv[0] == "--port":
        port = int(argv[1])
        argv = argv[2:]

    if not argv:
        raise SystemExit("usage: debug_torchrun.py [--port N] <target.py> [target args...]")

    target, target_args = argv[0], argv[1:]

    # 只有 rank 0 打开调试端口；其余 rank 立刻进入目标脚本，在 NCCL 初始化处等 rank 0。
    if os.environ.get("RANK", "0") == "0":
        import debugpy

        debugpy.listen(("0.0.0.0", port))
        print(f"[debug] rank0 等待调试器 attach，端口 :{port} ...", flush=True)
        debugpy.wait_for_client()
        print("[debug] 调试器已连接，继续执行", flush=True)

    # 以目标脚本自身的 argv 和 __main__ 语义运行它，使其 argparse / __name__ 判断照常工作。
    sys.argv = [target, *target_args]
    runpy.run_path(target, run_name="__main__")


if __name__ == "__main__":
    main()

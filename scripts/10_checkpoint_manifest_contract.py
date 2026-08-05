"""用 CPU 演示分布式训练 checkpoint 的 manifest 契约。

初学者可以先把 checkpoint 理解成“训练暂停点”，而不只是模型权重：如果只保存
model，恢复后 optimizer 的动量、学习率 scheduler、随机数状态和数据游标可能已经
对不上，训练就不一定是在原来的轨迹上继续。因此这里的 manifest 同时记录：

* ``global_step``：模型更新到了第几步；
* ``next_rollout_id``：下一批 RL rollout 从哪里继续；
* ``components``：恢复训练必须存在的 model/optimizer/scheduler/rng；
* ``world_size``：保存时参与分布式训练的 rank 数量。

大模型通常不能让每个 rank 都保存一份完整权重，而是把参数和 optimizer state 切成
shard。保存时的 ``world_size=2`` 意味着这些 shard 按 2 个 rank 的布局写出；如果
恢复时改成 4 个 rank，目标 rank 需要的切片边界可能不同，这个过程叫 reshard。
PyTorch Distributed Checkpoint（DCP）可以在加载时根据目标布局规划读取，但本文件
只测试 manifest 的元数据和策略检查，不执行真实的张量重分片；GPU 端的完整路径见
``scripts/10_dcp_checkpoint_gpu.py``。
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl_infra_lab.checkpointing import (
    CheckpointManifest,
    read_manifest,
    validate_restore_world_size,
    write_manifest,
)


def main() -> None:
    manifest = CheckpointManifest(
        schema_version=1,
        global_step=42,
        next_rollout_id=9,
        world_size=2,
        components=("model", "optimizer", "scheduler", "rng"),
    )
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "iter_0000042" / "manifest.json"
        # 这里模拟一次 checkpoint 的“发布”过程。write_manifest 的实现会先把 JSON
        # 写到 manifest.json.tmp，再用 Path.replace() 替换正式文件；因此读者不会看到
        # 一个只写了一半的正式 manifest。它只保证文件切换的原子可见性，不等于已经
        # 验证所有模型 shard 存在；真实系统还需要在所有 rank 写完后再发布它。
        write_manifest(path, manifest)

        # read_manifest 会把 JSON 的 list 还原成 components tuple，并重新调用
        # CheckpointManifest 的构造校验：schema、训练游标、world_size、重复组件和
        # 必需组件缺一不可。也就是说，manifest 不是随便能读回来的配置字典。
        restored = read_manifest(path)

    # dataclass 的相等比较会同时检查所有字段，确认写入/读取没有丢掉训练进度或组件
    # 信息；这里只是元数据 round trip，不代表 model/optimizer 张量已经被保存。
    assert restored == manifest

    # world_size 是“保存布局”的摘要。相同布局无需重分片；布局变化则必须显式授权，
    # 因为错误地把旧 shard 当成新 shard 读取，可能不会立刻报错，却会得到错误权重。
    validate_restore_world_size(restored, target_world_size=2, allow_reshard=False)
    try:
        # 预期失败：allow_reshard=False 是安全默认值，函数只做门禁，不搬运任何 tensor。
        validate_restore_world_size(restored, target_world_size=4, allow_reshard=False)
    except ValueError:
        pass
    else:
        raise AssertionError("topology changes require an explicit reshard policy")

    # 允许策略后这里只表示“可以交给 reshard-capable backend 尝试恢复”，并不表示
    # manifest 自己完成了 2 -> 4 的切片重排；DCP 的 load 才会按目标 rank 的 local
    # chunks 计算需要从哪些旧 shard 读取哪些区间。
    validate_restore_world_size(restored, target_world_size=4, allow_reshard=True)
    print("PASSED: checkpoint manifest preserves progress and guards topology changes.")


if __name__ == "__main__":
    main()

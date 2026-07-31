"""Run the V7 packing data-contract experiment without a GPU."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl_infra_lab.packing import batch_policy_objective, pack_sequences, packing_stats, unpack_sequences


def main() -> None:
    samples = [
        {
            "tokens": [11, 12, 13, 14, 15],
            "loss_mask": [0, 0, 1, 1, 1],
            "old_log_probs": [0.0, -1.2, -0.7, -0.8, -0.6],
            "reward": 1.0,
        },
        {
            "tokens": [21, 22, 23],
            "loss_mask": [0, 1, 1],
            "old_log_probs": [0.0, -0.4, -0.5],
            "reward": -0.5,
        },
        {
            "tokens": [31, 32, 33, 34, 35, 36, 37],
            "loss_mask": [0, 0, 0, 1, 1, 1, 1],
            "old_log_probs": [0.0, -1.0, -0.9, -0.7, -0.8, -0.6, -0.5],
            "reward": 0.25,
        },
    ]
    current_scores = [
        [0.0, -1.1, -0.6, -0.9, -0.55],
        [0.0, -0.45, -0.55],
        [0.0, -1.1, -0.95, -0.65, -0.7, -0.65, -0.45],
    ]

    # 按每包最多约 8 个 token 的预算，将原始轨迹打包成若干扁平批次。
    packed_batches = pack_sequences(samples, token_budget=8)

    # 逐包解包，并按原始样本索引排序以恢复输入顺序。
    restored = sorted(
        (sample for packed in packed_batches for sample in unpack_sequences(packed)),
        key=lambda sample: sample["source_index"],
    )

    # 从原始样本和还原样本中提取需要逐项比较的轨迹字段。
    expected = [
        {key: sample[key] for key in ("tokens", "loss_mask", "old_log_probs", "reward")}
        for sample in samples
    ]
    actual = [
        {key: sample[key] for key in ("tokens", "loss_mask", "old_log_probs", "reward")}
        for sample in restored
    ]
    # 验证打包再解包后，轨迹内容没有被修改或丢失。
    assert actual == expected, "pack -> unpack changed trajectory data"

    # 解包后的样本已按原始索引排序，因此取回与其对应的当前策略分数。
    unpacked_scores = [current_scores[sample["source_index"]] for sample in restored]

    # 对比打包前后的逐样本策略目标，确保数据布局变化不影响损失计算。
    dense_objective = batch_policy_objective(samples, current_scores)
    restored_objective = batch_policy_objective(restored, unpacked_scores)
    assert abs(dense_objective - restored_objective) < 1e-12, "packing changed per-sample objective"

    # 逐个检查每个打包批次的变长序列元数据是否自洽。
    for index, packed in enumerate(packed_batches):
        # 累计序列边界从 0 开始，最后一个边界必须等于扁平 token 总长度。
        assert packed.cu_seqlens[0] == 0
        assert packed.cu_seqlens[-1] == len(packed.tokens)
        for slot in range(len(packed.source_indices)):
            # 取出当前序列的扁平区间，验证位置编号在每条序列处重新从 0 开始。
            start, end = packed.cu_seqlens[slot : slot + 2]
            assert packed.position_ids[start:end] == list(range(end - start)), "position ids must reset"

        # 输出本包包含的样本、token 数和各序列边界，便于人工检查分包效果。
        print(
            f"pack {index}: samples={packed.source_indices} tokens={len(packed.tokens)} "
            f"cu_seqlens={packed.cu_seqlens}"
        )

    # 输出整体打包统计和已验证的逐样本策略目标。
    print("stats:", packing_stats(samples, packed_batches))
    print(f"per-sample policy objective: {dense_objective:.8f}")
    print("PASSED: data and loss invariants hold. This does not yet validate varlen attention.")


if __name__ == "__main__":
    main()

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

    packed_batches = pack_sequences(samples, token_budget=8)
    restored = sorted(
        (sample for packed in packed_batches for sample in unpack_sequences(packed)),
        key=lambda sample: sample["source_index"],
    )
    expected = [
        {key: sample[key] for key in ("tokens", "loss_mask", "old_log_probs", "reward")}
        for sample in samples
    ]
    actual = [
        {key: sample[key] for key in ("tokens", "loss_mask", "old_log_probs", "reward")}
        for sample in restored
    ]
    assert actual == expected, "pack -> unpack changed trajectory data"

    unpacked_scores = [current_scores[sample["source_index"]] for sample in restored]
    dense_objective = batch_policy_objective(samples, current_scores)
    restored_objective = batch_policy_objective(restored, unpacked_scores)
    assert abs(dense_objective - restored_objective) < 1e-12, "packing changed per-sample objective"

    for index, packed in enumerate(packed_batches):
        assert packed.cu_seqlens[0] == 0
        assert packed.cu_seqlens[-1] == len(packed.tokens)
        for slot in range(len(packed.source_indices)):
            start, end = packed.cu_seqlens[slot : slot + 2]
            assert packed.position_ids[start:end] == list(range(end - start)), "position ids must reset"
        print(
            f"pack {index}: samples={packed.source_indices} tokens={len(packed.tokens)} "
            f"cu_seqlens={packed.cu_seqlens}"
        )

    print("stats:", packing_stats(samples, packed_batches))
    print(f"per-sample policy objective: {dense_objective:.8f}")
    print("PASSED: data and loss invariants hold. This does not yet validate varlen attention.")


if __name__ == "__main__":
    main()

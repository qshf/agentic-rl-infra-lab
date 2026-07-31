"""Run the V11 fixed-size DP batch-plan contract experiment without a GPU."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl_infra_lab.batch_planning import plan_fixed_size_data_parallel_batch


def main() -> None:
    lengths = [5, 11, 4, 9, 3, 8, 6, 7]
    plan = plan_fixed_size_data_parallel_batch(lengths, dp_size=2, micro_batch_size=2)

    assert plan.local_batch_size == 4
    assert plan.gradient_accumulation_steps == 2
    assert sorted(index for rank in plan.microbatches for batch in rank for index in batch) == list(range(8))
    assert max(plan.dp_token_loads) - min(plan.dp_token_loads) <= max(lengths)

    for rank, (partition, rank_microbatches, token_load) in enumerate(
        zip(plan.dp_partitions, plan.microbatches, plan.dp_token_loads, strict=True)
    ):
        print(
            f"rank={rank} samples={partition} tokens={token_load} "
            f"microbatches={rank_microbatches}"
        )
    print(
        "PASSED: DP ranks have equal sample counts and accumulation steps; "
        "all samples have one owner."
    )


if __name__ == "__main__":
    main()

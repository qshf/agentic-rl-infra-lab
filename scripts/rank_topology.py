"""Print a parallel topology, optionally create its real NCCL process groups."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl_infra_lab.topology import DIMENSIONS, ParallelTopology


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    for dimension in DIMENSIONS:
        parser.add_argument(f"--{dimension}", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true", help="only print the conceptual layout")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    topology = ParallelTopology(**{dimension: getattr(args, dimension) for dimension in DIMENSIONS})
    if args.dry_run:
        print(topology.describe())
        return

    import torch
    import torch.distributed as dist

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=local_rank)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    if topology.world_size != world_size:
        raise ValueError(f"topology needs {topology.world_size} ranks, torchrun created {world_size}")
    if rank == 0:
        print(topology.describe())

    # Every rank must create every group in the identical order.
    own_groups = {}
    for dimension in DIMENSIONS:
        for members in topology.groups(dimension):
            group = dist.new_group(ranks=members, backend="nccl")
            if rank in members:
                own_groups[dimension] = (members, group)

    for dimension, (members, group) in own_groups.items():
        value = torch.tensor(float(rank), device="cuda")
        dist.all_reduce(value, group=group)
        expected = sum(members)
        assert value.item() == expected, f"{dimension} collective mismatch: {value.item()} != {expected}"
        print(f"rank {rank}: {dimension.upper()} group={members}, all_reduce(rank)={value.item():.0f}")

    dist.barrier()
    if rank == 0:
        print("PASSED: all conceptual groups were materialized as NCCL collectives.")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

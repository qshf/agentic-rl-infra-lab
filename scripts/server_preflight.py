"""Report the GPU/runtime facts required before interpreting an experiment."""

from __future__ import annotations

import importlib.util


def main() -> None:
    import torch

    print(f"torch={torch.__version__}")
    print(f"cuda_runtime={torch.version.cuda}")
    print(f"cuda_available={torch.cuda.is_available()}")
    print(f"gpu_count={torch.cuda.device_count()}")
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            print(f"gpu[{index}]={props.name}, memory_gib={props.total_memory / 2**30:.1f}")
    from torch.distributed.fsdp import fully_shard

    print(f"fsdp2_fully_shard={fully_shard is not None}")
    print(f"flash_attn_available={importlib.util.find_spec('flash_attn') is not None}")
    try:
        import transformers

        print(f"transformers={transformers.__version__}")
    except ImportError:
        print("transformers=unavailable")


if __name__ == "__main__":
    main()

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "05_throughput_baseline.py"
SPEC = importlib.util.spec_from_file_location("throughput_baseline", SCRIPT_PATH)
assert SPEC is not None
assert SPEC.loader is not None
throughput_baseline = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = throughput_baseline
SPEC.loader.exec_module(throughput_baseline)


def test_record_metrics_and_jsonl_output(tmp_path: Path, capsys) -> None:
    config = throughput_baseline.BenchmarkConfig(
        model_path="local/model",
        batch_size=2,
        seq_len=16,
        steps=4,
    )
    record = throughput_baseline.build_record(
        config,
        seconds=2.0,
        trainable_tokens=32,
        peak_memory_bytes=2**30,
    )

    output = tmp_path / "runs" / "baseline.jsonl"
    throughput_baseline.write_record(record, output)

    assert record["model_tokens_per_second"] == 64.0
    assert record["trainable_tokens_per_second"] == 16.0
    assert record["peak_memory_gib"] == 1.0
    assert json.loads(output.read_text(encoding="utf-8")) == record
    assert json.loads(capsys.readouterr().out) == record

"""Run the V14 learner-trace denominator contract experiment without a GPU."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl_infra_lab.learner_metrics import LearnerTrace, summarize_learner_traces


def main() -> None:
    traces = [
        LearnerTrace(0, 7, 8, 4, 200, 80, 0.2, 0.1, 1.0, 0.2, 0.5),
        LearnerTrace(1, 8, 9, 4, 160, 64, 0.1, 0.1, 0.8, 0.2, 0.4),
    ]
    summary = summarize_learner_traces(traces)
    assert traces[0].learner_update_seconds == 1.5
    assert traces[0].learner_end_to_end_seconds == 2.0
    assert summary["updates"] == 2
    assert summary["model_tokens_per_update_second"] == 360 / 2.7
    assert summary["trainable_tokens_per_compute_second"] == 144 / 2.2
    print(summary)
    print("PASSED: learner trace phases and token denominators are explicit.")


if __name__ == "__main__":
    main()

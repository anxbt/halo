"""Regression checks for scoring paired SmallMath outputs."""

import pytest
from smallmath_report import SEEDS, summarize


@pytest.fixture
def paired_rows():
    base = {
        seed: [
            {
                "source": "smallmath",
                "problem_id": str(index),
                "level": index // 100 + 1,
                "seed": seed * 1000 + index,
                "prompt_tokens": 21,
                "tokens": 1_000,
                "correct": False,
                "finish_reason": "length",
            }
            for index in range(600)
        ]
        for seed in SEEDS
    }
    checkpoint = {
        seed: [{**row, "tokens": 700, "correct": True, "finish_reason": "stop"} for row in reversed(rows)]
        for seed, rows in base.items()
    }
    return base, checkpoint


def test_summarize_pooled_pairs(paired_rows):
    report = summarize(*paired_rows)
    assert report["token_budget"] == 1_100
    assert report["base"]["questions"] == 600
    assert report["base"]["attempts"] == 1_800
    assert report["base"]["truncated"] == 1_800
    assert report["checkpoint"]["accuracy_within_budget"] == 1.0
    assert report["checkpoint"]["p95_tokens"] == 700
    assert report["by_seed"][202]["checkpoint"]["attempts"] == 600
    assert report["by_level"][6]["checkpoint"]["attempts"] == 300
    assert report["paired_intervals"] == {
        "accuracy": [1.0, 1.0],
        "mean_tokens": [-300.0, -300.0],
        "accuracy_within_budget": [1.0, 1.0],
    }


@pytest.mark.parametrize(
    ("field", "mismatch", "message"),
    [
        ("seed", 17, "Pairing metadata differs"),
        ("prompt_tokens", 22, "Pairing metadata differs"),
        ("problem_id", "wrong-problem", "Question IDs differ"),
        ("problem_id", "598", "Invalid or duplicate SmallMath ID"),
    ],
)
def test_summarize_rejects_mismatched_pairs(paired_rows, field, mismatch, message):
    base, checkpoint = paired_rows
    checkpoint[202][0][field] = mismatch
    with pytest.raises(ValueError, match=message):
        summarize(base, checkpoint)

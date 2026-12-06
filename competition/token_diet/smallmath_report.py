"""Summarize matched base and checkpoint answers on the frozen SmallMath test."""

from collections import Counter
from math import ceil
from random import Random
from statistics import fmean

SEEDS = (101, 202, 303)
LEVELS = range(1, 7)


def _index(rows, seed, model):
    by_id = {}
    for row in rows:
        problem = row["problem_id"]
        if row["source"] != "smallmath" or not isinstance(problem, str) or not problem or problem in by_id:
            raise ValueError(f"Invalid or duplicate SmallMath ID at seed {seed} for {model}: {problem!r}")
        if (
            not isinstance(row["correct"], bool)
            or row["finish_reason"] not in ("stop", "length")
            or (row["correct"] and row["finish_reason"] == "length")
        ):
            raise ValueError(f"Invalid SmallMath result for problem {problem} at seed {seed} for {model}")
        if any(not isinstance(row[field], int) or row[field] < 0 for field in ("seed", "prompt_tokens", "tokens")):
            raise ValueError(
                f"Invalid SmallMath token counts or seed for problem {problem} at seed {seed} for {model}"
            )
        by_id[problem] = row
    levels = Counter(row["level"] for row in by_id.values())
    if levels != dict.fromkeys(LEVELS, 100):
        raise ValueError(f"Expected 100 questions at each SmallMath difficulty at seed {seed} for {model}")
    return by_id


def _metrics(rows, budget):
    lengths = sorted(row["tokens"] for row in rows)
    correct = sum(row["correct"] for row in rows)
    within = sum(row["correct"] and row["tokens"] <= budget for row in rows)
    return {
        "questions": len({row["problem_id"] for row in rows}),
        "attempts": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows),
        "mean_tokens": fmean(lengths),
        "p95_tokens": lengths[ceil(0.95 * len(rows)) - 1],
        "correct_within_budget": within,
        "accuracy_within_budget": within / len(rows),
        "truncated": sum(row["finish_reason"] == "length" for row in rows),
    }


def _paired_intervals(pairs_by_question, budget):
    # Average the three paired observations within each question before resampling questions.
    deltas = [
        (
            fmean(after["correct"] - before["correct"] for before, after in pairs),
            fmean(after["tokens"] - before["tokens"] for before, after in pairs),
            fmean(
                (after["correct"] and after["tokens"] <= budget) - (before["correct"] and before["tokens"] <= budget)
                for before, after in pairs
            ),
        )
        for pairs in pairs_by_question
    ]
    repeats = 5_000
    rng = Random(250)
    estimates = [
        [fmean(values) for values in zip(*rng.choices(deltas, k=len(deltas)), strict=True)] for _ in range(repeats)
    ]
    fields = ("accuracy", "mean_tokens", "accuracy_within_budget")
    intervals = {}
    for field, samples in zip(fields, zip(*estimates, strict=True), strict=True):
        ordered = sorted(samples)
        intervals[field] = [ordered[ceil(0.025 * repeats) - 1], ordered[ceil(0.975 * repeats) - 1]]
    return intervals


def summarize(base_by_seed, checkpoint_by_seed):
    """Return pooled, per-seed and per-level metrics, plus intervals for checkpoint minus base."""
    if set(base_by_seed) != set(SEEDS) or set(checkpoint_by_seed) != set(SEEDS):
        raise ValueError(f"Expected SmallMath seeds {SEEDS} for each model")
    base = {seed: _index(base_by_seed[seed], seed, "base") for seed in SEEDS}
    checkpoint = {seed: _index(checkpoint_by_seed[seed], seed, "checkpoint") for seed in SEEDS}
    reference = base[SEEDS[0]]
    problems = sorted(reference)
    for seed in SEEDS:
        if base[seed].keys() != reference.keys() or checkpoint[seed].keys() != reference.keys():
            raise ValueError(f"Question IDs differ at seed {seed}")
        for problem in problems:
            before, after = base[seed][problem], checkpoint[seed][problem]
            if (
                before["level"] != reference[problem]["level"]
                or after["level"] != before["level"]
                or after["seed"] != before["seed"]
                or after["prompt_tokens"] != before["prompt_tokens"]
            ):
                raise ValueError(f"Pairing metadata differs for problem {problem} at seed {seed}")

    base_rows = [row for rows in base.values() for row in rows.values()]
    checkpoint_rows = [row for rows in checkpoint.values() for row in rows.values()]
    budget = (11 * sum(row["tokens"] for row in base_rows)) // (10 * len(base_rows))
    return {
        "seed_values": list(SEEDS),
        "token_budget": budget,
        "base": _metrics(base_rows, budget),
        "checkpoint": _metrics(checkpoint_rows, budget),
        "by_seed": {
            seed: {
                "base": _metrics(base[seed].values(), budget),
                "checkpoint": _metrics(checkpoint[seed].values(), budget),
            }
            for seed in SEEDS
        },
        "by_level": {
            level: {
                "base": _metrics([row for row in base_rows if row["level"] == level], budget),
                "checkpoint": _metrics([row for row in checkpoint_rows if row["level"] == level], budget),
            }
            for level in LEVELS
        },
        "paired_intervals": _paired_intervals(
            [[(base[seed][problem], checkpoint[seed][problem]) for seed in SEEDS] for problem in problems],
            budget,
        ),
    }

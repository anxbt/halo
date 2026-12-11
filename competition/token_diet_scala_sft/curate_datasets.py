"""Curate rollouts_and_repairs.jsonl, sft_curated.jsonl, dpo_pairs.jsonl, rl_pool.jsonl, and offline_grpo.jsonl."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

_LEAK_RE = re.compile(
    r"\b(python|reference\s+(?:algorithm|snippet|solution|code|implementation)|provided\s+(?:code|solution|reference)|translat(?:e|ing|ion))\b",
    re.IGNORECASE,
)
# Answer-conditioned stages: their thinking saw a compiler error or a Python solution, so it is never trained on.
POISONED_STAGES = {"compiler_repair", "python_bridge"}
# The grader compares output exactly, so problems that accept several answers or are interactive mark correct code wrong.
_UNGRADABLE_RE = re.compile(
    r"multiple (?:solutions|answers|possible|valid|such)|any of them|print any|you may print|interactive"
    r"|is accepted|are accepted|any one of",
    re.IGNORECASE,
)
_UNGRADABLE_IDS = {"lcb:abc363_f"}  # accepts any valid expression; the statement wording escapes the regex
# Offline GRPO reward: a pass loses up to LENGTH_PENALTY for length against its group's shortest pass, so correctness
# always dominates. Passes within LENGTH_FREE_RATIO of the shortest tie, so sampling noise in length carries no signal.
LENGTH_PENALTY = 0.2
LENGTH_FREE_RATIO = 1.2
LENGTH_FULL_RATIO = 2.0
COMPILE_FAIL_STATUSES = {"compile_error", "no_code", "truncated"}
COMPILE_FAIL_REWARD = -0.2


def _keep_easy_brevity_anchor(pid: str, keep_ratio: float = 0.20) -> bool:
    h = int.from_bytes(hashlib.sha256(f"anchor:{pid}".encode("utf-8")).digest()[:4], "big")
    return (h % 1000) < int(keep_ratio * 1000)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _changed_line_spans(rejected_code: str, chosen_code: str) -> list[dict[str, Any]]:
    r_lines = rejected_code.splitlines()
    c_lines = chosen_code.splitlines()
    sm = difflib.SequenceMatcher(None, r_lines, c_lines)
    spans: list[dict[str, Any]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            spans.append({"op": tag, "rejected_lines": [i1 + 1, i2], "chosen_lines": [j1 + 1, j2]})
    return spans


def tests_visible_in_prompt(prompt: str, tests: list[dict[str, str]]) -> bool:
    """True when every test input appears in the statement, so printing the sample answers would pass the grader."""
    text = " ".join(prompt.split())
    return bool(tests) and all(" ".join(t["input"].split()) in text for t in tests)


def offline_grpo_rewards(attempts: list[dict[str, Any]], length_penalty: float = LENGTH_PENALTY) -> list[float]:
    """Per-attempt reward: pass 1.0, falling linearly to 1 - length_penalty between LENGTH_FREE_RATIO and
    LENGTH_FULL_RATIO times the group's shortest pass; logic fail 0; compile fail COMPILE_FAIL_REWARD."""
    shortest = min((a["total_output_tokens"] for a in attempts if a["status"] == "pass"), default=0)
    rewards = []
    for a in attempts:
        if a["status"] == "pass":
            ratio = a["total_output_tokens"] / max(1, shortest)
            excess = (ratio - LENGTH_FREE_RATIO) / (LENGTH_FULL_RATIO - LENGTH_FREE_RATIO)
            rewards.append(1.0 - length_penalty * min(1.0, max(0.0, excess)))
        else:
            rewards.append(COMPILE_FAIL_REWARD if a["status"] in COMPILE_FAIL_STATUSES else 0.0)
    return rewards


def _with_halo_messages(row: dict[str, Any]) -> dict[str, Any]:
    """Add Halo's preference columns: ``prompt`` turns and one assistant turn (thinking + final) per side."""
    def side(kind: str) -> list[dict[str, str]]:
        return [{"role": "assistant", "thinking": row[f"{kind}_analysis"], "content": row[f"{kind}_final"]}]

    return {**row, "prompt": row["prompt_messages"], "chosen": side("chosen"), "rejected": side("rejected")}


def curate(
    pool_path: Path,
    tests_path: Path,
    graded_paths: list[Path],
    out_dir: Path,
    only_dryrun: bool = False,
    exclude_dryrun: bool = False,
    include_masked_sft: bool = False,
    length_penalty: float = LENGTH_PENALTY,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pool = {
        r["problem_id"]: r
        for r in _load_jsonl(pool_path)
        if (not only_dryrun or r.get("is_dryrun_50"))
        and (not exclude_dryrun or not r.get("is_dryrun_50"))
    }
    tests_by_pid = {r["problem_id"]: r for r in _load_jsonl(tests_path)}

    all_rollouts: list[dict[str, Any]] = []
    for gp in graded_paths:
        for r in _load_jsonl(gp):
            if r["problem_id"] in pool:
                all_rollouts.append(r)

    by_id = {r["attempt_id"]: r for r in all_rollouts}
    by_pid: dict[str, list[dict[str, Any]]] = {}
    for r in all_rollouts:
        by_pid.setdefault(r["problem_id"], []).append(r)

    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    rl_rows: list[dict[str, Any]] = []
    grpo_rows: list[dict[str, Any]] = []
    grpo_dropped = Counter()

    solved_by_stage = Counter()
    pair_types = Counter()
    initial_solved = 0

    for pid, prob in sorted(pool.items()):
        attempts = by_pid.get(pid, [])
        init_attempts = [a for a in attempts if a["stage_kind"] == "direct_draft"]
        init_passes = [a for a in init_attempts if a.get("all_passed")]
        if init_passes:
            initial_solved += 1

        all_passes = [a for a in attempts if a.get("all_passed") and a.get("valid_harmony") and a.get("extracted_scala_code")]
        if all_passes:
            # Prefer clean first-try passes (low, then high) over repaired and bridged ones
            rank_stage = {"direct_draft": 0, "high_fallback": 1, "compiler_repair": 2, "python_bridge": 3}
            all_passes.sort(key=lambda a: (rank_stage.get(a["stage_kind"], 9), a["total_output_tokens"]))
            best = all_passes[0]
            solved_by_stage[best["stage_kind"]] += 1

            # Include direct_draft, compiler_repair, and python_bridge passes while preserving Harmony thinking traces:
            # - Downsample trivial 7/8..8/8 easy solves (keeping ~20% short <600-tok brevity anchors so easy prompts stay concise).
            # - Mask loss on `analysis` (`mask_analysis_in_sft=True`) ONLY if it was a turn-2 compiler_repair or if a bridge trace mentioned Python/reference.
            is_trivial_easy = len(init_passes) >= 7
            include_in_sft = True
            if is_trivial_easy:
                include_in_sft = (best["total_output_tokens"] <= 600) and _keep_easy_brevity_anchor(pid, keep_ratio=0.20)

            final_text = best.get("harmony_final", "")
            analysis_text = best.get("harmony_analysis", "")
            if best["stage_kind"] == "python_bridge" and _LEAK_RE.search(final_text):
                include_in_sft = False

            mask_analysis_sft = best["stage_kind"] in POISONED_STAGES
            # Halo SFT has no per-row thinking mask, so masked rows are opt-in for a trainer that honors the flag.
            if mask_analysis_sft and not include_masked_sft:
                include_in_sft = False

            if include_in_sft:
                sft_rows.append({
                    "row_id": f"sft:{pid}",
                    "domain": "scala3",
                    "problem_id": pid,
                    "source_attempt_id": best["attempt_id"],
                    "acquisition_mode": best["stage_kind"],
                    "reasoning_effort": best["reasoning_effort"],
                    "mask_analysis_in_sft": mask_analysis_sft,
                    "trace_policy": "mask_thinking" if mask_analysis_sft else "full",
                    "messages": [
                        {"role": "system", "content": prob["system_prompt"]},
                        {"role": "user", "content": prob["user_prompt"]},
                        {"role": "assistant", "thinking": analysis_text, "content": final_text},
                    ],
                    "analysis_tokens": best["analysis_tokens"],
                    "final_tokens": best["final_tokens"],
                    "total_tokens": best["total_output_tokens"],
                    "problem_pass_at_8": len(init_passes),
                })

        # Build up to 3 DPO pairs per problem
        added_pairs = 0
        # A. Compile-repair pairs (highest priority)
        for a in attempts:
            if added_pairs >= 3:
                break
            if a["stage_kind"] == "compiler_repair" and a.get("all_passed") and a.get("valid_harmony"):
                parent = by_id.get(a.get("parent_attempt_id") or "")
                # The parent's thinking was written before any compiler error, so it is clean unless the parent
                # itself saw a Python solution (a bridge draft): those pairs have no clean thinking and are skipped.
                if (
                    parent
                    and parent.get("status") in ("compile_error", "tle")
                    and parent.get("extracted_scala_code")
                    and parent.get("stage_kind") not in POISONED_STAGES
                    and parent.get("harmony_analysis")
                ):
                    is_tle = parent.get("status") == "tle"
                    ptype = "tle_loop_repair" if is_tle else "compile_repair"
                    shared_thinking = parent["harmony_analysis"]
                    dpo_rows.append({
                        "pair_id": f"dpo:{pid}:{ptype}:{added_pairs}",
                        "problem_id": pid,
                        "pair_type": ptype,
                        "chosen_is_bridge": False,
                        "mask_analysis_in_dpo": False,
                        "shared_thinking": True,
                        "primary_error_code": "TLE_LOOP" if is_tle else (parent.get("scalac_error_codes") or ["UNKNOWN"])[0],
                        "error_category": "tle_infinite_loop" if is_tle else (parent.get("error_categories") or ["other_compile"])[0],
                        "reasoning_effort": a["reasoning_effort"],
                        "prompt_messages": [
                            {"role": "system", "content": prob["system_prompt"]},
                            {"role": "user", "content": prob["user_prompt"]},
                        ],
                        "chosen_attempt_id": a["attempt_id"],
                        "chosen_analysis": shared_thinking,
                        "chosen_final": a.get("harmony_final", ""),
                        "chosen_tokens": a["total_output_tokens"],
                        "rejected_attempt_id": parent["attempt_id"],
                        "rejected_analysis": shared_thinking,
                        "rejected_final": parent.get("harmony_final", ""),
                        "rejected_tokens": parent["total_output_tokens"],
                        "changed_code_line_spans": _changed_line_spans(parent["extracted_scala_code"], a["extracted_scala_code"]),
                    })
                    pair_types[ptype] += 1
                    added_pairs += 1

        # B. Natural compile_error or wrong_answer vs passing draft. Chosen comes only from clean passes (their thinking
        # saw no error or Python), each pair taking a different one when it is at most 1.5x the shortest's length.
        clean_passes = sorted(
            (a for a in all_passes if a["stage_kind"] not in POISONED_STAGES), key=lambda x: x["total_output_tokens"]
        )
        if clean_passes and added_pairs < 2:
            negatives = [
                x for x in init_attempts
                if x.get("status") in ("compile_error", "tle", "wrong_answer", "runtime_error")
                and x.get("valid_harmony")
                and x.get("extracted_scala_code")
            ]
            negatives.sort(key=lambda x: (0 if x["status"] == "compile_error" else 1, x["total_output_tokens"]))
            length_cap = 1.5 * clean_passes[0]["total_output_tokens"]
            for i, neg in enumerate(negatives[: 2 - added_pairs]):
                chosen = clean_passes[i] if i < len(clean_passes) and clean_passes[i]["total_output_tokens"] <= length_cap else clean_passes[0]
                ptype = "natural_compile_vs_pass" if neg["status"] == "compile_error" else "logic_vs_pass"
                dpo_rows.append({
                    "pair_id": f"dpo:{pid}:{ptype}:{added_pairs}",
                    "problem_id": pid,
                    "pair_type": ptype,
                    "chosen_is_bridge": False,
                    "mask_analysis_in_dpo": False,
                    "shared_thinking": False,
                    "primary_error_code": (neg.get("scalac_error_codes") or [neg["status"].upper()])[0],
                    "error_category": (neg.get("error_categories") or [neg["status"]])[0],
                    "reasoning_effort": chosen["reasoning_effort"],
                    "prompt_messages": [
                        {"role": "system", "content": prob["system_prompt"]},
                        {"role": "user", "content": prob["user_prompt"]},
                    ],
                    "chosen_attempt_id": chosen["attempt_id"],
                    "chosen_analysis": chosen.get("harmony_analysis", ""),
                    "chosen_final": chosen.get("harmony_final", ""),
                    "chosen_tokens": chosen["total_output_tokens"],
                    "rejected_attempt_id": neg["attempt_id"],
                    "rejected_analysis": neg.get("harmony_analysis", ""),
                    "rejected_final": neg.get("harmony_final", ""),
                    "rejected_tokens": neg["total_output_tokens"],
                    "changed_code_line_spans": _changed_line_spans(neg["extracted_scala_code"], chosen["extracted_scala_code"]),
                })
                pair_types[ptype] += 1
                added_pairs += 1

        # C. Token-diet short vs long passing pair (when >=2 passing drafts with >=1.5x length ratio)
        if len(clean_passes) >= 2 and added_pairs < 3:
            shortest = min(clean_passes, key=lambda x: x["total_output_tokens"])
            longest = max(clean_passes, key=lambda x: x["total_output_tokens"])
            if longest["total_output_tokens"] >= max(600, int(1.5 * shortest["total_output_tokens"])):
                dpo_rows.append({
                    "pair_id": f"dpo:{pid}:diet:{added_pairs}",
                    "problem_id": pid,
                    "pair_type": "token_diet_short_vs_long",
                    "primary_error_code": "OVERTHINK",
                    "error_category": "length",
                    "reasoning_effort": shortest["reasoning_effort"],
                    "prompt_messages": [
                        {"role": "system", "content": prob["system_prompt"]},
                        {"role": "user", "content": prob["user_prompt"]},
                    ],
                    "chosen_attempt_id": shortest["attempt_id"],
                    "chosen_analysis": shortest.get("harmony_analysis", ""),
                    "chosen_final": shortest.get("harmony_final", ""),
                    "chosen_tokens": shortest["total_output_tokens"],
                    "rejected_attempt_id": longest["attempt_id"],
                    "rejected_analysis": longest.get("harmony_analysis", ""),
                    "rejected_final": longest.get("harmony_final", ""),
                    "rejected_tokens": longest["total_output_tokens"],
                    "changed_code_line_spans": [],
                })
                pair_types["token_diet_short_vs_long"] += 1

        # Offline GRPO: the base model's own first-try group, scored per attempt; malformed Harmony is dropped
        # because its rendered text would not be what the model generated.
        group = [a for a in init_attempts if a.get("valid_harmony")]
        hardcodable = tests_visible_in_prompt(prob["user_prompt"], tests_by_pid.get(pid, {}).get("tests", []))
        if pid in _UNGRADABLE_IDS or _UNGRADABLE_RE.search(prob["user_prompt"]):
            grpo_dropped["ungradable"] += 1
        elif hardcodable:
            grpo_dropped["tests_visible_in_prompt"] += 1
        elif not any(a["status"] == "pass" for a in group):
            grpo_dropped["no_pass"] += 1
        else:
            grpo_rows.append({
                "problem_id": pid,
                "prompt": [
                    {"role": "system", "content": prob["system_prompt"]},
                    {"role": "user", "content": prob["user_prompt"]},
                ],
                "completions": [
                    [{"role": "assistant", "thinking": a["harmony_analysis"], "content": a["harmony_final"]}] for a in group
                ],
                "rewards": offline_grpo_rewards(group, length_penalty),
                "reasoning_effort": group[0]["reasoning_effort"],
            })

        # RL pool: mid-difficulty (1..6 out of 8) or rescued problems
        if hardcodable:
            grpo_dropped["rl_pool_tests_visible_in_prompt"] += 1
        elif 1 <= len(init_passes) <= 6 or (len(init_passes) == 0 and len(all_passes) > 0):
            tsuite = tests_by_pid.get(pid, {})
            rl_rows.append({
                "problem_id": pid,
                "domain": "scala3",
                "prompt": prob["user_prompt"],
                "answer": json.dumps({"tests": tsuite.get("tests", []), "checker": tsuite.get("checker"), "time_limit": tsuite.get("time_limit_s", 15.0)}),
                "base_pass_at_8": len(init_passes),
                # Verified Scala kept for later off-policy guidance; not shown to the policy by default.
                "verified_scala": all_passes[0]["extracted_scala_code"] if all_passes else None,
                "verified_scala_stage": all_passes[0]["stage_kind"] if all_passes else None,
            })

    (out_dir / "rollouts_and_repairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in all_rollouts), encoding="utf-8")
    (out_dir / "sft_curated.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sft_rows), encoding="utf-8")
    (out_dir / "dpo_pairs.jsonl").write_text("".join(json.dumps(_with_halo_messages(r)) + "\n" for r in dpo_rows), encoding="utf-8")
    (out_dir / "rl_pool.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rl_rows), encoding="utf-8")
    (out_dir / "offline_grpo.jsonl").write_text("".join(json.dumps(r) + "\n" for r in grpo_rows), encoding="utf-8")

    summary = {
        "pool_problems": len(pool),
        "total_rollouts": len(all_rollouts),
        "initial_n8_problems_with_pass": initial_solved,
        "final_problems_with_pass": sum(solved_by_stage.values()),
        "solved_by_stage": dict(solved_by_stage),
        "sft_curated_count": len(sft_rows),
        "dpo_pairs_count": len(dpo_rows),
        "dpo_pair_types": dict(pair_types),
        "rl_pool_count": len(rl_rows),
        "offline_grpo_groups": len(grpo_rows),
        "offline_grpo_completions": sum(len(r["completions"]) for r in grpo_rows),
        "offline_grpo_dropped": dict(grpo_dropped),
    }
    (out_dir / "yield_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pool-jsonl", type=Path, required=True)
    p.add_argument("--tests-jsonl", type=Path, required=True)
    p.add_argument("--graded-jsonl", type=Path, nargs="+", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--only-dryrun", action="store_true")
    p.add_argument("--exclude-dryrun", action="store_true")
    p.add_argument("--include-masked-sft", action="store_true",
                   help="Add repaired/bridged rows to SFT with mask_analysis_in_sft=True; the trainer must mask their thinking.")
    p.add_argument("--length-penalty", type=float, default=LENGTH_PENALTY,
                   help="Offline GRPO reward a pass loses at LENGTH_FULL_RATIO x its group's shortest pass.")
    args = p.parse_args()
    curate(
        args.pool_jsonl,
        args.tests_jsonl,
        args.graded_jsonl,
        args.out_dir,
        only_dryrun=args.only_dryrun,
        exclude_dryrun=args.exclude_dryrun,
        include_masked_sft=args.include_masked_sft,
        length_penalty=args.length_penalty,
    )


if __name__ == "__main__":
    main()

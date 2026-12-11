"""Multi-LCB Scala generation protocol shared by the Modal and local runners, with no Modal dependency.

Pins the base model, the chat template date, length limits, per-request seeds and the Harmony parsing.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

MODEL = "unsloth/gpt-oss-20b-BF16"
REVISION = "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"
MAX_CONTEXT = 32768
MAX_PROMPT = 4096
MAX_COMPLETION = 28672
PINNED_DATE = "2026-12-07"


def parse_harmony_channels(tokenizer: Any, token_ids: list[int]) -> dict[str, Any]:
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False)
    analysis_hdr = encode("<|channel|>analysis<|message|>")
    direct_hdr = encode("<|channel|>final<|message|>")
    transition = encode("<|end|><|start|>assistant<|channel|>final<|message|>")
    end_id = tokenizer.convert_tokens_to_ids("<|return|>")
    special = set(tokenizer.all_special_ids)
    special.update(idx for idx, tok in tokenizer.added_tokens_decoder.items() if tok.special)

    total_tokens = len(token_ids)
    end_idx = total_tokens - 1 if token_ids and token_ids[-1] == end_id else total_tokens

    if token_ids[: len(direct_hdr)] == direct_hdr:
        final_ids = token_ids[len(direct_hdr) : end_idx]
        valid_final = bool(final_ids) and not any(t in special for t in final_ids)
        return {
            "total_tokens": total_tokens,
            "reasoning_tokens": 0,
            "final_tokens": len(final_ids),
            "reasoning_text": "",
            "final_text": tokenizer.decode(final_ids, skip_special_tokens=False) if valid_final else "",
            "valid_harmony": valid_final,
        }

    if token_ids[: len(analysis_hdr)] == analysis_hdr:
        a_start = len(analysis_hdr)
        stop = next((i for i in range(a_start, total_tokens) if token_ids[i] in special), total_tokens)
        analysis_ids = token_ids[a_start:stop]
        reasoning_text = tokenizer.decode(analysis_ids, skip_special_tokens=False)
        if token_ids[stop : stop + len(transition)] != transition:
            return {
                "total_tokens": total_tokens,
                "reasoning_tokens": len(analysis_ids),
                "final_tokens": 0,
                "reasoning_text": reasoning_text,
                "final_text": "",
                "valid_harmony": False,
            }
        f_start = stop + len(transition)
        final_ids = token_ids[f_start:end_idx]
        valid_final = bool(final_ids) and not any(t in special for t in final_ids)
        return {
            "total_tokens": total_tokens,
            "reasoning_tokens": len(analysis_ids),
            "final_tokens": len(final_ids),
            "reasoning_text": reasoning_text,
            "final_text": tokenizer.decode(final_ids, skip_special_tokens=False) if valid_final else "",
            "valid_harmony": valid_final,
        }

    return {
        "total_tokens": total_tokens,
        "reasoning_tokens": 0,
        "final_tokens": 0,
        "reasoning_text": "",
        "final_text": "",
        "valid_harmony": False,
    }


def load_pinned_tokenizer(snapshot: Path) -> Any:
    """Base tokenizer with the chat template's date pinned, so every run renders identical prompts."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    dynamic_date = 'strftime_now("%Y-%m-%d")'
    if dynamic_date in (tokenizer.chat_template or ""):
        tokenizer.chat_template = tokenizer.chat_template.replace(dynamic_date, f'"{PINNED_DATE}"')
    return tokenizer


def build_jobs(
    tokenizer: Any, prompts: list[dict[str, Any]], efforts: list[str], seeds: list[int]
) -> tuple[list[dict[str, Any]], int]:
    """One job per (effort, seed, problem) with its rendered prompt ids and a per-request sampling seed."""
    jobs: list[dict[str, Any]] = []
    skipped_overlong = 0
    for effort in efforts:
        for seed in seeds:
            for row in prompts:
                messages = [
                    {"role": "system", "content": row["system_prompt"]},
                    {"role": "user", "content": row["user_prompt"]},
                ]
                rendered = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, reasoning_effort=effort
                )
                if f"Reasoning: {effort}" not in rendered:
                    raise RuntimeError(f"Missing 'Reasoning: {effort}' in rendered prompt for {row['problem_id']}")
                ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
                if len(ids) > MAX_PROMPT:
                    skipped_overlong += 1
                    continue
                req_seed = int.from_bytes(
                    hashlib.sha256(f"{seed}|{effort}|{row['problem_id']}".encode()).digest()[:4], "big"
                )
                jobs.append(
                    {
                        "problem_id": row["problem_id"],
                        "platform": row["platform"],
                        "difficulty": row["difficulty"],
                        "contest_date": row["contest_date"],
                        "effort": effort,
                        "experiment_seed": seed,
                        "request_seed": req_seed,
                        "prompt_tokens": len(ids),
                        "prompt_ids": ids,
                    }
                )
    return jobs, skipped_overlong

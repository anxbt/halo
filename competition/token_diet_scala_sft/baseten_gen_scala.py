"""Batched Baseten Dedicated GPU (`RTX-PRO-6000`, $4.00/hr) vLLM Harmony generator for Scala 3.

Offloads ``gpt-oss-20b`` rollout generation off Modal onto Baseten credits:
  - Pushes / activates ``baseten_vllm_truss/config.yaml`` (Halo ``vllm-0.32.0-1.3.0`` + BDN ``unsloth/gpt-oss-20b-BF16``).
  - Tokenizes locally with ``o200k_harmony`` (pinned date ``2026-12-08``) and calls ``/v1/completions``
    with ``return_token_ids=True`` via authenticated ``baseten model predict`` CLI OAuth (auto-refreshing tokens).
  - Flushes completed rows incrementally to ``--out-jsonl`` (100% resumable).
  - Exits with code ``42`` if Baseten org GPU provisioning is blocked/unavailable so ``run_scala_datagen.sh``
    can fall back automatically to ``modal run --detach modal_gen_scala.py`` without waking the LLM.
  - Supports ``--deactivate-only`` to shut down all active deployments to 0 replicas ($0.00/min).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

MODEL = "unsloth/gpt-oss-20b-BF16"
REVISION = "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"
SERVED_NAME = "gpt-oss-20b-base"
BASETEN_MODEL_NAME = "token-diet-gpt-oss-20b-vllm"
HOURLY_USD = 4.0002  # $0.06667/min from `baseten model instance-types` for RTX-PRO-6000
MAX_CONTEXT = 32768
MAX_PROMPT = 12288
PINNED_DATE = "2026-12-08"
PROVISION_BLOCKED_EXIT = 42


def _parse_harmony_channels(tokenizer: Any, token_ids: list[int]) -> dict[str, Any]:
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


def _find_baseten_model() -> dict[str, Any] | None:
    res = subprocess.run(["baseten", "model", "list", "-o", "json"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        return None
    try:
        data = json.loads(res.stdout)
        models = data.get("models", data) if isinstance(data, dict) else data
        for m in models or []:
            if m.get("name") == BASETEN_MODEL_NAME:
                return m
    except Exception:
        pass
    return None


def _list_deployments(model_id: str) -> list[dict[str, Any]]:
    res = subprocess.run(
        ["baseten", "model", "deployment", "list", "--model-id", model_id, "-o", "json"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    if res.returncode != 0:
        return []
    try:
        data = json.loads(res.stdout)
        return list(data.get("deployments", data) if isinstance(data, dict) else (data or []))
    except Exception:
        return []


def deactivate_all_vllm_deployments() -> int:
    m = _find_baseten_model()
    if not m:
        return 0
    mid = str(m.get("id") or m.get("model_id") or "")
    if not mid:
        return 0
    deactivated = 0
    for dep in _list_deployments(mid):
        did = str(dep.get("id") or dep.get("deployment_id") or "")
        st = str(dep.get("status") or "").upper()
        if did and st not in ("DEACTIVATED", "INACTIVE", "FAILED", "BUILD_FAILED"):
            r = subprocess.run(
                ["baseten", "model", "deployment", "deactivate", "--model-id", mid, "--deployment-id", did, "--yes"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            if r.returncode == 0:
                deactivated += 1
    return deactivated


def _ensure_active_deployment(truss_dir: Path, instance_type: str = "RTX-PRO-6000") -> tuple[str, str]:
    """Return (model_id, deployment_id) of an ACTIVE deployment, activating or pushing if needed."""
    m = _find_baseten_model()
    if m:
        mid = str(m.get("id") or m.get("model_id") or "")
        deps = _list_deployments(mid)
        for dep in deps:
            did = str(dep.get("id") or dep.get("deployment_id") or "")
            st = str(dep.get("status") or "").upper()
            if st in ("ACTIVE", "DEPLOYED", "READY"):
                print(f"[baseten-vllm] Reusing active deployment model={mid} deployment={did}", flush=True)
                return mid, did
        for dep in deps:
            did = str(dep.get("id") or dep.get("deployment_id") or "")
            st = str(dep.get("status") or "").upper()
            if st in ("DEACTIVATED", "INACTIVE", "SCALED_TO_ZERO"):
                print(f"[baseten-vllm] Activating existing deployment model={mid} deployment={did}...", flush=True)
                act = subprocess.run(
                    ["baseten", "model", "deployment", "activate", "--model-id", mid, "--deployment-id", did, "--yes"],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                )
                if act.returncode == 0:
                    if _wait_deployment_ready(mid, did, timeout_s=900):
                        return mid, did

    print(f"[baseten-vllm] Pushing {truss_dir} on {instance_type} (waiting for readiness)...", flush=True)
    cmd = [
        "baseten", "model", "push",
        "--dir", str(truss_dir),
        "--environment", "production",
        "--instance-type", instance_type,
        "--min-replica", "1",
        "--max-replica", "1",
        "--wait",
        "-o", "json",
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=1500)
    except subprocess.TimeoutExpired:
        print(f"[baseten-vllm] Push on {instance_type} not ready after 1500s; deactivating.", flush=True)
        deactivate_all_vllm_deployments()
        sys.exit(PROVISION_BLOCKED_EXIT)
    if res.returncode != 0:
        err_msg = (res.stderr or res.stdout or "").strip()
        print(f"[baseten-vllm] Push failed on {instance_type}: {err_msg[:500]}", flush=True)
        deactivate_all_vllm_deployments()
        sys.exit(PROVISION_BLOCKED_EXIT)

    try:
        info = json.loads(res.stdout)
    except Exception:
        info = {}
    mid = str(info.get("model_id") or (info.get("model") or {}).get("id") or "")
    did = str(info.get("deployment_id") or (info.get("deployment") or {}).get("id") or "")
    if not mid or not did:
        m2 = _find_baseten_model()
        if m2:
            mid = str(m2.get("id") or m2.get("model_id") or "")
            deps = _list_deployments(mid)
            if deps:
                did = str(deps[0].get("id") or deps[0].get("deployment_id") or "")
    if not mid or not did:
        print(f"[baseten-vllm] Could not resolve model/deployment IDs from push output: {res.stdout[:300]}", flush=True)
        deactivate_all_vllm_deployments()
        sys.exit(PROVISION_BLOCKED_EXIT)
    print(f"[baseten-vllm] Deployment READY: model_id={mid} deployment_id={did}", flush=True)
    return mid, did


def _wait_deployment_ready(model_id: str, deployment_id: str, timeout_s: int = 900) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = subprocess.run(
            ["baseten", "model", "deployment", "describe", "--model-id", model_id, "--deployment-id", deployment_id, "-o", "json"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        if res.returncode == 0:
            try:
                st = str(json.loads(res.stdout).get("status") or "").upper()
                if st in ("ACTIVE", "DEPLOYED", "READY"):
                    return True
                if "FAIL" in st:
                    return False
            except Exception:
                pass
        time.sleep(10)
    return False


def _predict_one(
    model_id: str,
    deployment_id: str,
    job: dict[str, Any],
    tokenizer: Any,
) -> dict[str, Any] | None:
    max_tok = min(int(job["max_tokens"]), MAX_CONTEXT - int(job["prompt_tokens"]))
    payload = json.dumps({
        "model": SERVED_NAME,
        "prompt": job["prompt_ids"],
        "return_token_ids": True,
        "n": 1,
        "seed": int(job["request_seed"]),
        "max_tokens": max_tok,
        "temperature": float(job["temperature"]),
        "top_p": 1.0,
    })

    last_err = ""
    for attempt in range(4):
        try:
            res = subprocess.run(
                [
                    "baseten", "model", "predict",
                    "--model-id", model_id,
                    "--deployment-id", deployment_id,
                    "--file", "-",
                ],
                input=payload,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=360,
            )
            if res.returncode == 0 and res.stdout.strip():
                body = json.loads(res.stdout)
                choice = body["choices"][0]
                raw_tids = choice.get("token_ids")
                if raw_tids is None:
                    raw_tids = tokenizer.encode(choice.get("text") or "", add_special_tokens=False)
                token_ids = [int(t) for t in raw_tids]
                parsed = _parse_harmony_channels(tokenizer, token_ids)
                return {
                    "attempt_id": job["attempt_id"],
                    "parent_attempt_id": job.get("parent_attempt_id"),
                    "problem_id": job["problem_id"],
                    "stage_kind": job["stage_kind"],
                    "turn_index": int(job["turn_index"]),
                    "model_id": MODEL,
                    "model_revision": REVISION,
                    "reasoning_effort": job["reasoning_effort"],
                    "temperature": float(job["temperature"]),
                    "request_seed": int(job["request_seed"]),
                    "prompt_tokens": int(job["prompt_tokens"]),
                    "analysis_tokens": parsed["reasoning_tokens"],
                    "final_tokens": parsed["final_tokens"],
                    "total_output_tokens": parsed["total_tokens"],
                    "finish_reason": choice.get("finish_reason"),
                    "valid_harmony": parsed["valid_harmony"],
                    "harmony_analysis": parsed["reasoning_text"],
                    "harmony_final": parsed["final_text"],
                }
            last_err = (res.stderr or res.stdout or f"exit={res.returncode}").strip()
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(min(45, 5 * (2 ** attempt)))

    print(f"[baseten-vllm] WARNING {job['attempt_id']} failed after 4 retries: {last_err[:200]}", flush=True)
    return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="baseten-scala")
    p.add_argument("--jobs-jsonl", type=Path, default=None)
    p.add_argument("--out-jsonl", type=Path, default=None)
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--instance-type", default="RTX-PRO-6000")
    p.add_argument("--budget-cap-usd", type=float, default=20.0)
    p.add_argument("--keep-warm", action="store_true")
    p.add_argument("--deactivate-only", action="store_true")
    args = p.parse_args()

    if args.deactivate_only:
        n = deactivate_all_vllm_deployments()
        print(f"[baseten-vllm] Deactivated {n} deployments (0 active replicas).", flush=True)
        return

    assert args.jobs_jsonl and args.out_jsonl, "--jobs-jsonl and --out-jsonl required"
    from transformers import AutoTokenizer

    jobs = [json.loads(l) for l in args.jobs_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    existing: dict[str, dict[str, Any]] = {}
    if args.out_jsonl.exists():
        for l in args.out_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                existing[r["attempt_id"]] = r

    pending_raw = [j for j in jobs if j["attempt_id"] not in existing]
    if not pending_raw:
        print(f"[baseten-vllm] All {len(jobs)} jobs already completed in {args.out_jsonl}.", flush=True)
        return

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    dynamic_date = 'strftime_now("%Y-%m-%d")'
    if dynamic_date in (tokenizer.chat_template or ""):
        tokenizer.chat_template = tokenizer.chat_template.replace(dynamic_date, f'"{PINNED_DATE}"')

    prepared: list[dict[str, Any]] = []
    skipped_overlong = 0
    for j in pending_raw:
        rendered = tokenizer.apply_chat_template(
            j["messages"], tokenize=False, add_generation_prompt=True, reasoning_effort=j["reasoning_effort"]
        )
        ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        if len(ids) > MAX_PROMPT:
            skipped_overlong += 1
            continue
        prepared.append({**j, "prompt_tokens": len(ids), "prompt_ids": ids})

    truss_dir = Path(__file__).resolve().parent / "baseten_vllm_truss"
    mid, did = _ensure_active_deployment(truss_dir, instance_type=args.instance_type)
    started = time.monotonic()
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    done = len(existing)
    total_target = len(existing) + len(prepared)
    total_toks = 0
    last_log = started
    aborted_budget = False

    try:
        with args.out_jsonl.open("a", encoding="utf-8") as fh:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
                futs = [ex.submit(_predict_one, mid, did, job, tokenizer) for job in prepared]
                for fut in concurrent.futures.as_completed(futs):
                    el = time.monotonic() - started
                    est_usd = el * HOURLY_USD / 3600.0
                    if est_usd > args.budget_cap_usd:
                        aborted_budget = True
                        for f in futs:
                            f.cancel()
                        break
                    rec = fut.result()
                    if rec is None:
                        continue
                    with lock:
                        fh.write(json.dumps(rec) + "\n")
                        fh.flush()
                        os.fsync(fh.fileno())
                        done += 1
                        total_toks += rec["total_output_tokens"]
                        now = time.monotonic()
                        if now - last_log >= 20.0 or done == total_target:
                            rate = total_toks / max(1e-6, now - started)
                            print(
                                f"[baseten-gen] {done}/{total_target} ({100*done/max(1,total_target):.1f}%) "
                                f"tok/s={rate:.1f} stage_est_usd=${est_usd:.2f}",
                                flush=True,
                            )
                            last_log = now
        if aborted_budget:
            raise RuntimeError(f"Stage GPU budget cap ${args.budget_cap_usd} exceeded; deactivated safely.")
    finally:
        if not args.keep_warm or aborted_budget:
            n = deactivate_all_vllm_deployments()
            print(f"[baseten-vllm] Stage finished; deactivated {n} deployments (0 active replicas).", flush=True)


if __name__ == "__main__":
    main()

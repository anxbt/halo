"""Multi-LCB Scala generation against an already running vLLM server (any GPU, no Modal account).

Same prompts, pinned template date, per-request seeds, length limits and record schema as
``modal_eval_scala.py`` (both import ``scala_protocol.py``); needs no Modal install; resumes from ``raw_generations_partial.jsonl``. Serve the base model with
``--return-tokens-as-token-ids`` (and ``--enable-lora --lora-modules <name>=<adapter_dir>`` for an adapter), then:

  python local_eval_scala.py --run-id scala-131-A60 --model a60 --snapshot <base snapshot dir> --seeds 101,202,303
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx

from scala_protocol import MAX_COMPLETION, MAX_CONTEXT, build_jobs, load_pinned_tokenizer, parse_harmony_channels

HERE = Path(__file__).resolve().parent


async def _generate(args: argparse.Namespace, tokenizer, jobs: list[dict], partial_path: Path) -> None:
    done = set()
    if partial_path.exists():
        for line in partial_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done.add((rec["effort"], int(rec["experiment_seed"]), rec["problem_id"]))
    pending = [j for j in jobs if (j["effort"], j["experiment_seed"], j["problem_id"]) not in done]
    print(f"[start] {args.run_id}: {len(pending)} pending of {len(jobs)} (resumed {len(done)})", flush=True)
    sem = asyncio.Semaphore(args.concurrency)
    started, finished, gen_tokens = time.monotonic(), 0, 0

    async def _one(client: httpx.AsyncClient, job: dict, fh) -> None:
        nonlocal finished, gen_tokens
        async with sem:
            resp = await client.post(
                f"{args.base_url}/v1/completions",
                json={
                    "model": args.model,
                    "prompt": job["prompt_ids"],
                    "return_token_ids": True,
                    "n": 1,
                    "seed": job["request_seed"],
                    "max_tokens": min(MAX_COMPLETION, MAX_CONTEXT - job["prompt_tokens"]),
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                },
            )
            resp.raise_for_status()
            choice = resp.json()["choices"][0]
        parsed = parse_harmony_channels(tokenizer, list(choice["token_ids"]))
        rec = {k: job[k] for k in ("problem_id", "platform", "difficulty", "contest_date", "effort",
                                   "experiment_seed", "request_seed", "prompt_tokens")}
        rec = {"model_mode": args.model, **rec, "finish_reason": choice["finish_reason"],
               **{k: parsed[k] for k in ("total_tokens", "reasoning_tokens", "final_tokens", "valid_harmony",
                                         "final_text", "reasoning_text")}}
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        finished += 1
        gen_tokens += parsed["total_tokens"]
        if finished % 25 == 0 or finished == len(pending):
            dt = time.monotonic() - started
            print(f"[progress] {finished}/{len(pending)} tok/s={gen_tokens / dt:.0f} elapsed_s={dt:.0f}", flush=True)

    with partial_path.open("a", encoding="utf-8") as fh:
        async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=30.0)) as client:
            await asyncio.gather(*(_one(client, j, fh) for j in pending))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", required=True)
    p.add_argument("--model", required=True, help="served model name, or the LoRA module name for an adapter")
    p.add_argument("--snapshot", required=True, help="base model snapshot dir (tokenizer)")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--prompts-file", default=str(HERE / "data/multilcb_scala_131_prompts.jsonl"))
    p.add_argument("--out-root", default=str(HERE / "results"))
    p.add_argument("--efforts", default="high")
    p.add_argument("--seeds", default="101,202,303")
    p.add_argument("--concurrency", type=int, default=48)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    prompts = [json.loads(ln) for ln in Path(args.prompts_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
    prompts = prompts[: args.limit] if args.limit > 0 else prompts
    tokenizer = load_pinned_tokenizer(Path(args.snapshot))
    jobs, skipped = build_jobs(tokenizer, prompts, args.efforts.split(","), [int(s) for s in args.seeds.split(",")])
    out_dir = Path(args.out_root) / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    partial_path = out_dir / "raw_generations_partial.jsonl"
    asyncio.run(_generate(args, tokenizer, jobs, partial_path))

    records = [json.loads(ln) for ln in partial_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    records.sort(key=lambda r: (r["effort"], r["experiment_seed"], r["problem_id"]))
    (out_dir / "raw_generations.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    meta = {"run_id": args.run_id, "model": args.model, "efforts": args.efforts, "seeds": args.seeds,
            "num_records": len(records), "skipped_overlong": skipped, "temperature": args.temperature, "top_p": args.top_p,
            "max_context": MAX_CONTEXT, "max_completion_length": MAX_COMPLETION}
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[finished] {json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()

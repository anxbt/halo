# Implementation Plan: Multi-LCB Scala Calibration & Math Checkpoint-250 Transfer Eval

## Goal Description

Verify our benchmarking methodology directly against the published **`https://multi-lcb.github.io/`** leaderboard for **`GPT-OSS-20B` on Scala** (where `GPT-OSS-20B` suffers its largest cross-language drop across all 12 Multi-LCB languages!), and then measure whether our **math Token Diet RL adapter** ([checkpoint-250](file://~/Desktop/seed/token-diet/submission-draft/checkpoint-250/)) improves, preserves, or regresses Scala coding accuracy and token efficiency.

### Published Reference Ground Truth (`multi-lcb.github.io/data/lcb/`)
Across the exact **131 official Multi-LCB tasks** (`2025-02-01` .. `2025-04-06`: **82 AtCoder + 49 LeetCode**; **31 Easy / 39 Medium / 61 Hard**):

| Published Model on `multi-lcb.github.io` | `meta.json` Settings | Scala Overall | Scala AtCoder (82) | Scala LeetCode (49) | Rust (ref) | Python (ref) |
|---|---|---:|---:|---:|---:|---:|
| **`GPT-OSS-20B`** (default) | `temp=0.2, top_p=0.95, n=10` | **29.16%** | 24.39% | 37.14% | 41.98% | 46.18% |
| **`GPT-OSS-20B (High)`** | `temp=1.0, top_p=1.0, n=5` | **35.88%** | 25.61% | 53.06% | 66.26% | 66.72% |
| `GPT-OSS-120B (High)` (frontier ref) | — | **70.76%** | — | — | — | — |
| `DeepSeek-R1-0528` (frontier ref) | — | **62.29%** | — | — | — | — |
| `GLM-5.1-FP8` (frontier ref) | — | **75.11%** | — | — | — | — |

**Two-Stage Execution Structure (Evaluation Only — Zero Training):**
1. **Stage 1 — Methodology Calibration (`Base` `unsloth/gpt-oss-20b-BF16`):**
   - Run `base` on all **131 official Multi-LCB Scala problems** across **`low`** and **`high`** reasoning modes × **2 paired seeds** (`101`, `202`) = **524 generations** on `1× RTX-PRO-6000` (96 GB, Modal).
   - Grade all 524 completions using Multi-LCB's exact **Scala `3.4.2` + OpenJDK 23** harness on Baseten Sandbox.
   - **Calibration Gate:** Compare our `base (High)` score directly against the published **`35.88%`** (`25.61%` AtCoder, `53.06%` LeetCode) and inspect the 131-problem per-task correlation against `multi-lcb.github.io`'s published `scala.jsonl`. Only proceed to Stage 2 once methodology parity is confirmed (or any harness mismatch is diagnosed & fixed)!
2. **Stage 2 — Math RL Adapter Transfer Test (`Checkpoint 250` vs. `Base`):**
   - Fold staged math adapter [checkpoint-250](file://~/Desktop/seed/token-diet/submission-draft/checkpoint-250/) into `unsloth/gpt-oss-20b-BF16` in BF16 (using Halo's verified [export_checkpoint.py](file://~/Desktop/seed/halo-private/competition/token_diet/export_checkpoint.py)).
   - Run the exact same paired **131 problems × `low` & `high` × 2 seeds** (`524` generations) on `1× RTX-PRO-6000` and grade with the exact same calibrated Scala `3.4.2` Baseten Sandbox.
   - Compute paired **Checkpoint 250 − Base** deltas + 95% bootstrap CIs for `Pass@1`, `Pass@1` within budget, first-try compile rate, Scala error taxonomy, mean reasoning/final/total tokens, and tokens per passing solution.

---

## Architecture Overview

```mermaid
flowchart TD
    MLCB["Official Multi-LCB 131 Tasks (2025-02-01..2025-04-06)\n82 AtCoder + 49 LeetCode (prompt_enhancer v2 STDIN/STDOUT)\n+ Published multi-lcb.github.io per-task scala.jsonl"] --> DATA["prepare_multilcb_scala.py\nExact 131 task IDs + SHA-256 receipt"]

    DATA --> S1["Stage 1: Base Calibration (1x RTX-PRO-6000)\nunsloth/gpt-oss-20b-BF16 | max_model_len=32768\nlow & high x seeds 101, 202 (524 gens)"]
    S1 --> SBX1["Baseten Sandbox (Scala 3.4.2 + OpenJDK 23)\nscalac + fast JVM execution + Scala error taxonomy"]
    SBX1 --> GATE{"Calibration Gate\nDoes Base High match\n35.88% (AtCoder 25.6% / LC 53.1%)\nwithin sampling noise?"}

    GATE -->|"Mismatch > 5 pts"| FIX["Inspect per-task diff vs\nmulti-lcb.github.io scala.jsonl\nFix harness before Stage 2"]
    GATE -->|"Calibrated"| S2["Stage 2: Math Checkpoint-250 Eval (1x RTX-PRO-6000)\nBF16-folded checkpoint-250\nPaired low & high x seeds 101, 202 (524 gens)"]

    S2 --> SBX2["Same Calibrated Baseten Scala 3.4.2 Sandbox"]
    SBX2 --> CMP["Paired Base vs. Checkpoint-250 Report\nPass@1, Budget Pass@1, Compile %, Tokens/Pass,\nBootstrap 95% CIs + Supervisor Zero-Leak Audit"]
```

---

## User Review Required

> [!IMPORTANT]
> **Critical Protocol Fix #1 — `32,768` Context Window (`max_tokens = 28,672`) for `High` Calibration:**
> In our Rust baseline, capping `max_tokens = 8,192` caused `high` reasoning to truncate 50% of the time (90% on Hard). Multi-LCB's official [run.sh](file://~/.gemini/antigravity/brain/7f6d9b10-866b-46f5-b584-e9674309a6d6/scratch/Multi-LCB/run.sh#L22-L25) runs `--max_seq_length 32768 --max_tokens 30000`! To match `multi-lcb.github.io`'s published `GPT-OSS-20B (High) = 35.88%`, we MUST serve vLLM at `--max-model-len 32768` with `max_tokens = 28672` (leaving 4,096 tokens for prompt; fits cleanly in 96 GB VRAM on `1× RTX-PRO-6000`!).
> - *Bonus analysis:* Because we log exact `total_tokens` for every completion, we will report **both** uncapped (`28,672`) Pass@1 (for exact leaderboard parity) **and** post-hoc `<= 8,192` / `<= budget` Pass@1 (matching Token Diet's budget metric!).

> [!IMPORTANT]
> **Critical Protocol Fix #2 — Exact 49 LeetCode Conversions via Multi-LCB's `prompt_enhancer` (`v2`):**
> The official 131-problem Multi-LCB window contains **82 AtCoder** (native STDIN/STDOUT) + **49 LeetCode** (functional → STDIN/STDOUT converted by Multi-LCB's `prompt_enhancer` `v2`). We will verify all 131 task IDs match `multi-lcb.github.io`'s published `scala.jsonl` 1-to-1 and reuse `prompt_enhancer` `v2` directly so both AtCoder and LeetCode prompts and expected STDIN/STDOUT tests are **byte-identical** to Multi-LCB!

> [!NOTE]
> **Cost & Runtime Estimate (Zero Training, Supervised Teardown):**
> - **Stage 1 (Base, 524 gens at up to 28.7k tokens on `1× RTX-PRO-6000`):** ~15–25 min GPU (~**\$1.20–\$2.00**) + ~4–6 min Baseten Scala grading.
> - **Stage 2 (Checkpoint 250, 524 gens on `1× RTX-PRO-6000`):** ~15–25 min GPU (~**\$1.20–\$2.00**) + ~4–6 min Baseten Scala grading.
> - **Total expected Modal spend for both stages:** **~\$2.50–\$4.00** (hard \$10 cap per Modal job, `single_use_containers=True`, Baseten microVMs with `--idle-ttl 15m --max-age 45m` + explicit `delete --yes` + independent `run-supervisor` zero-leak verification!).

---

## Open Questions

1. **Both `low` & `high` on Checkpoint 250 too?**
   Confirm running **both `low` and `high`** (2 seeds each) for Stage 1 (`base`) AND Stage 2 (`checkpoint-250`) — or if you'd prefer Stage 2 (`checkpoint-250`) to run **`low` only** (since Checkpoint 250 was trained specifically at `reasoning_effort="low"`, though running both `low` and `high` also shows whether low-effort RL affected `high` mode!).
2. **Exact sampling temperature for `low`:**
   For `high`, `multi-lcb.github.io` explicitly records `temperature=1.0, top_p=1.0` (`GPT-OSS-20B (High)`). For `low`, should we also use `temperature=1.0, top_p=1.0` (matching our math Checkpoint-250 SmallMath eval protocol and `base high`), or `temperature=0.2, top_p=0.95` (matching `multi-lcb.github.io`'s default `GPT-OSS-20B` entry)? *(Default recommendation: `temp=1.0, top_p=1.0` for both `low` and `high`, keeping both settings apples-to-apples with Checkpoint 250's SmallMath evaluation and `GPT-OSS-20B (High)`.)*

---

## Proposed Changes

All new files live under a clean directory `halo-private/competition/token_diet_scala/` (zero modifications to `competition/token_diet/`, `submission.yaml`, or `token_diet_rust/`).

### Component 1: Exact 131-Problem Multi-LCB Scala Dataset Builder

#### [NEW] [prepare_multilcb_scala.py](file://~/Desktop/seed/halo-private/competition/token_diet_scala/prepare_multilcb_scala.py)
- Downloads the published reference task list from `https://multi-lcb.github.io/data/lcb/GPT-OSS-20B%20(High)/scala.jsonl` (saving `published_reference_131.json` with exact task IDs and published per-task `pass` rates for our Stage 1 calibration diff!).
- Loads `livecodebench/code_generation_lite` (`release_v6`) and selects those **exact 131 task IDs** (`2025-02-01` .. `2025-04-06`: 82 AtCoder + 49 LeetCode).
- Applies Multi-LCB's exact Scala prompt template (`SYSTEM_MESSAGE_GENERIC` with `Scala`, `FORMAT_PROMPT` with ```` ```scala\n// YOUR CODE HERE\n``` ````) and runs Multi-LCB's `prompt_enhancer` (`format_version="v2"`) on the 49 LeetCode tasks so their STDIN/STDOUT prompt specification and converted test cases match Multi-LCB byte-for-byte.
- Writes lightweight `multilcb_scala_131_prompts.jsonl` + `data_receipt.json` (SHA-256 hashes, platform/difficulty counts) and stores decoded full test suites in `.gitignore`d `data/local_suites/`.

---

### Component 2: Calibrated Baseten Scala `3.4.2` Sandbox & Error-Taxonomy Grader

#### [NEW] [scala_sandbox.py](file://~/Desktop/seed/halo-private/competition/token_diet_scala/scala_sandbox.py)
- **Code Extraction & Object Detection:** Matches Multi-LCB's `extract_code` (preferring ```` ```scala ```` fenced blocks) and `_extract_scala_object_name` (finding `object Main`, first `object <Name>`, or Scala 3 `@main def <fn>` entry point!).
- **Exact Toolchain (`Scala 3.4.2` + `OpenJDK 23`):**
  - Boots a 2-vCPU / 4-GB Baseten microVM (`--idle-ttl 15m --max-age 45m`), installs pinned `scala 3.4.2` + `openjdk 23` (or uses a pinned JDK+Scala container image), and verifies `scalac -version` + 3 smoke unit tests (accepted, wrong answer, syntax error) before grading a single model output.
  - Compiles with `scalac -d <workdir> main.scala` (`build_timeout = 60s`).
  - Runs each test via fast direct JVM invocation `java -cp <workdir>:$SCALA3_LIB <EntryClass>` (identical semantics to `scala -cp`, verified against `scala -cp` in smoke tests, avoiding ~1.5s launcher overhead per test!), `run_timeout = 15s` (matching Multi-LCB `SubprocessConfig.run_timeout = 15`), and exact Multi-LCB / float-tolerant token comparison.
  - Streams AtCoder tests directly from HuggingFace (`test5.jsonl` + `test6.jsonl` only — since all 131 tasks are `2025-02-01..2025-04-06`, that's only ~200 MB total, super fast!) plus uploads the tiny converted LeetCode test JSON (~2 MB gzipped).
- **Scala-Specific Compiler & Runtime Diagnostics:**
  - `first_try_compile_rate` (`scalac` exit code 0)
  - Structured Scala 3 compiler error taxonomy parsed from `scalac` stderr:
    - **Scala 2 vs. Scala 3 syntax/migration errors** (e.g., old `for`/`match`/braceless indentation, deprecated imports, missing `object Main`)
    - **Type / implicit / given errors** (`Found: ... Required: ...`, `No given instance`, `value ... is not a member of`)
    - **Name / import errors** (`Not found: value/type`, `object ... is not a member of package`)
  - Runtime failure taxonomy (`wrong_answer`, `tle`, `runtime_error` / JVM exception such as `NumberFormatException` / `IndexOutOfBoundsException` / `StackOverflowError`, `truncated`, `no_code`, `infra_error`).

---

### Component 3: `1× RTX-PRO-6000` Modal Inference (Base & BF16-Folded Checkpoint 250)

#### [NEW] [modal_eval_scala.py](file://~/Desktop/seed/halo-private/competition/token_diet_scala/modal_eval_scala.py)
- Reuses Halo's pinned vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`) and `hf-cache` volume on **`1× RTX-PRO-6000` (96 GB)** with `--max-model-len 32768`, `max_tokens = 28672`, `--gpu-memory-utilization 0.92`, `single_use_containers=True`, hard \$10 cap, and live GPU utilization telemetry.
- Supports two clean modes via `--model-mode`:
  - `base`: serves `unsloth/gpt-oss-20b-BF16@5a6fe4c0...` directly from `hf-cache`.
  - `checkpoint-250`: uploads the small 15.9 MB staged LoRA adapter ([checkpoint-250](file://~/Desktop/seed/token-diet/submission-draft/checkpoint-250/)), folds it into `unsloth/gpt-oss-20b-BF16` in BF16 inside the Modal container (using the exact shard-by-shard math of [export_checkpoint.py](file://~/Desktop/seed/halo-private/competition/token_diet/export_checkpoint.py), verifying SHA-256 digests `39fca7b8...` and `3feb19b1...` first!), and serves the folded checkpoint with identical vLLM flags and identical per-problem seeds!

---

### Component 4: Calibration Report & Base vs. Checkpoint-250 Comparison

#### [NEW] [report_scala.py](file://~/Desktop/seed/halo-private/competition/token_diet_scala/report_scala.py)
- **Stage 1 Calibration Output (`calibration_report.json`):**
  - Our `base (low)` and `base (high)` Pass@1 (overall, AtCoder 82, LeetCode 49, Easy/Medium/Hard, per seed).
  - Direct comparison against `multi-lcb.github.io`'s published **`35.88%`** (`AtCoder 25.61%`, `LeetCode 53.06%`), per-task Pearson/agreement correlation across all 131 IDs, and automatic listing of any tasks where we disagreed with published `pass == 1.0` or `pass == 0.0` so we can audit harness accuracy immediately.
- **Stage 2 Transfer Comparison Output (`transfer_base_vs_ckpt250.json` & `.tsv`):**
  - Paired side-by-side comparison (`Base` vs. `Checkpoint 250`) for `low` and `high` with paired bootstrap 95% CIs (resampling the 131 problem IDs with both seeds together):
    - `Pass@1` (uncapped `28,672` + post-hoc within `base-low` 110% budget)
    - First-try compile rate & Scala compiler error taxonomy delta
    - Mean total / reasoning / final tokens & **Tokens per Passing Solution** efficiency multiplier.

---

## Verification Plan

### Automated Tests (Zero Paid Spend Before Green)
1. **`pytest competition/token_diet_scala/test_scala_eval.py`:**
   - Verifies exact 131-problem alignment against `published_reference_131.json` (82 AtCoder + 49 LeetCode, dates `2025-02-01..2025-04-06`).
   - Verifies Scala code extraction (`object Main`, custom object name, Scala 3 `@main`), Scala error-taxonomy parsing (`Found/Required`, `Not found`, syntax errors), and Harmony token channel splitting.
2. **Live Baseten Scala `3.4.2` Smoke Test & Teardown:**
   - Boots 1 Baseten microVM, verifies `scalac -version` == `3.4.2`, runs Multi-LCB's core Scala tests (accepted, wrong answer, runtime error, syntax error, TLE, float precision), confirms `java -cp` matches `scala -cp`, deletes the microVM (`--yes`), and asserts `baseten sandbox list -o json == {"items": []}`.

### Staged Execution & Supervision Gates
1. **Stage 1 Calibration Gate (STOP & REVIEW before Stage 2):** Run Stage 1 (`base` `low` & `high`) supervised by `run-supervisor`, verify zero Modal/Baseten leaks, and present the exact calibration diff against `multi-lcb.github.io` (`35.88%` High / `25.61%` AtCoder / `53.06%` LeetCode).
2. **Stage 2 Transfer Test:** Once Stage 1 methodology parity is verified, run Stage 2 (`checkpoint-250`, paired seeds), grade on the identical Scala `3.4.2` Baseten sandbox, verify zero Modal/Baseten leaks via `run-supervisor`, and report whether math RL helped, held steady, or hurt Scala coding.

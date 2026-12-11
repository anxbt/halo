# Implementation Plan: Multi-LCB Rust Baseline Evaluation (`gpt-oss-20b` Low vs. High)

## Goal Description

Run a clean, **evaluation-only** baseline benchmark of **`unsloth/gpt-oss-20b-BF16`** (revision `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`) on **Multi-LCB Rust** (`Multi-LCB/Multi-LCB`, `release_v6`) comparing **`reasoning_effort="low"`** against **`reasoning_effort="high"`** across **2 paired decoding seeds** (`101`, `202`).

- **No training (no SFT, no RL) and no OpenRouter spend** in this run.
- **Zero edits** to the existing math submission under `halo-private/competition/token_diet/` or Checkpoint 250. All new files live under `halo-private/competition/token_diet_rust/`.
- **Hardware:** `1× RTX-PRO-6000` (96 GB, ~\$3.39/hr on Modal, `MODAL_PROFILE=anubrat23`, reusing the cached `hf-cache` volume) running vLLM at high concurrency (`max_num_seqs=64–128`, `--gpu-memory-utilization=0.92`) — ~5–7 minutes total (~**\$0.40** compute).
- **Rust Grading Sandbox:** Isolated `rustc` + `clippy-driver` execution via **Baseten Sandboxes** (using your installed `baseten` CLI `1.10.0` / \$100 Baseten credits) or **Modal Sandbox** (`block_network=True`, gVisor) as fallback.

---

## Why Multi-LCB Rust?

1. **Unified STDIN/STDOUT Harness:** Unlike stock LiveCodeBench (where LeetCode problems use Python functional templates), `Multi-LCB/Multi-LCB` (arXiv:2606.20517) converts all tasks into a language-agnostic **STDIN/STDOUT** contract, so every Rust solution compiles as a standalone `main.rs` (`rustc --edition=2021 -O`) with no fragile per-problem harness.
2. **Real Algorithmic & Rust-Specific Hardness:** Spans Easy / Medium / Hard competitive programming tasks (AtCoder, Codeforces, converted LeetCode) that directly expose Rust borrow-checker errors (`E0382`, `E0502`, lifetimes) and the "Python overfitting" gap, while staying contamination-controlled via release-date partitioning.
3. **Direct `low` vs. `high` Token-Efficiency Signal:** Measuring the exact same 100 problems at both `low` and `high` reasoning effort quantifies the exact accuracy ceiling vs. token cost trade-off before deciding whether SFT or RL is even needed (`Pass@1 >= 15%` vs. `< 15%` gate).

---

## Evaluation Matrix & Values Measured

- **Split (`multilcb_val_100.jsonl`):** 100 Multi-LCB Rust problems stratified across `Easy` / `Medium` / `Hard`, strictly disjoint from the newest 200 problems (`multilcb_test_200.jsonl`, reserved untouched for future final evaluation) and older training problems.
- **Runs (400 total generations on 1× RTX-PRO-6000):**
  - `base` @ `reasoning_effort="low"` × seeds `101`, `202` (200 generations)
  - `base` @ `reasoning_effort="high"` × seeds `101`, `202` (200 generations)
- **Metrics Recorded per Attempt & Aggregated (Overall + Easy/Medium/Hard + Per Seed):**
  1. **`Pass@1`:** % compiling and passing all public + private stdin/stdout test cases (with `6s` per-test timeout matching Multi-LCB, and float-tolerant token comparison via Halo's [verdicts.py](file://~/Desktop/seed/halo-private/halo/environments/tasks/coding/verdicts.py)).
  2. **`Pass@1` Within Token Budget:** % passing within 110% of `base-low` mean total tokens.
  3. **Token Usage Distribution:** Mean, p50, p90, p95 of **reasoning (`analysis`) tokens**, **final (`final`) tokens**, and **total generated tokens** (parsed natively from vLLM `token_ids` via GPT-OSS Harmony channel IDs).
  4. **Tokens per Passing Solution:** $\frac{\sum \text{total tokens}}{\sum \text{pass}}$ and $\frac{\sum \text{reasoning tokens}}{\sum \text{pass}}$, plus the `low` vs. `high` efficiency multiplier.
  5. **First-Try Compilation Rate:** % where `rustc` exits `0` (even when a hidden test fails).
  6. **Borrow-Checker Error Breakdown:** Parsed `rustc` error codes (`E0382` moved value, `E0502` mut/immut borrow, `E0499`, `E0505`–`E0507`, `E0597`, `E0515`, `E0106`, `E0596`) plus type/trait (`E0308`, `E0277`, `E0599`) and name/syntax buckets.
  7. **`clippy-driver` Cleanliness & Anti-Cheat Audit:** Warnings per compiling solution, `clippy::redundant_clone`, `.clone()` per 100 LOC, and `unsafe` block usage rate.
  8. **Failure Hygiene:** Breakdown into `pass`, `wrong_answer`, `compile_error`, `runtime_error`, `tle`, `truncated` (`finish_reason == "length"`), `no_code`, and `infra_error` (tracked separately from program failures).

---

## Architecture Overview

```mermaid
flowchart TD
    MLCB["Multi-LCB/Multi-LCB (release_v6)\nVerified prompt template + STDIN/STDOUT tests"] --> SPLIT["prepare_multilcb_rust.py\nDate-partitioned, SHA-256 receipt"]
    SPLIT --> VAL["multilcb_val_100.jsonl\n(100 Easy/Med/Hard problems)"]
    SPLIT --> HOLD["multilcb_test_200.jsonl\n(Reserved untouched)"]

    VAL --> GPU["Modal 1x RTX-PRO-6000 (96 GB)\nvLLM serving unsloth/gpt-oss-20b-BF16\nlow & high x seeds 101, 202 (400 gens)"]
    GPU --> RAW["raw_generations.jsonl\nExact Harmony token_ids + finish_reason"]

    RAW --> SBX["Isolated Rust Sandbox\n(Baseten Sandbox or Modal Sandbox)\nrustc --edition=2021 -O + 6s tests + clippy-driver"]
    SBX --> REPORT["report_baseline.py\nSummary JSON + per-attempt TSV + gate verdict"]
```

---

## User Review Required

> [!IMPORTANT]
> **Baseten Auth Note (`baseten` CLI vs. `BASETEN_API_KEY`):**
> `baseten` CLI `1.10.0` is installed and authenticated as `<email redacted>` via **OAuth** (`baseten auth status`). Halo's Python `BasetenSandbox` ([baseten.py](file://~/Desktop/seed/halo-private/halo/environments/sandbox/baseten.py)) reads `BASETEN_API_KEY` to call the Sandbox REST API, whereas `baseten sandbox` CLI uses your active OAuth session directly. In `rust_sandbox.py`, we will check whether `baseten sandbox` works out-of-the-box with OAuth (or use `BASETEN_API_KEY` if you export one), with `ModalSandbox` ready as a zero-config fallback if Baseten's sandbox preview needs an API key or custom image push.

> [!NOTE]
> **Exact Multi-LCB Harness Parity:**
> As Step 1 of execution, we will fetch/inspect `Multi-LCB/Multi-LCB`'s actual Rust prompt template, dataset schema, `rustc` flags, and grading rules before generating any completions so our numbers are strictly comparable to the Multi-LCB paper.

---

## Proposed Changes

### Component 1: Rust Language Registration in Halo

#### [MODIFY] [languages.py](file://~/Desktop/seed/halo-private/halo/environments/sandbox/languages.py)
Register `"rust"` (`main.rs`, `rustc --edition=2021 -O -o main main.rs`, `./main`, aliases `("rs",)`, `//`, `("/*", "*/")`) in `LANGUAGES` so Halo's sandbox backends (`BasetenSandbox`, `ModalSandbox`, `LocalSubprocessSandbox`) support Rust natively.

---

### Component 2: Multi-LCB Dataset Loader & Partitioner

#### [NEW] [prepare_multilcb_rust.py](file://~/Desktop/seed/halo-private/competition/token_diet_rust/prepare_multilcb_rust.py)
- Downloads and parses the `Multi-LCB/Multi-LCB` Rust dataset (matching their exact unified STDIN/STDOUT problem statements, prompt wrapper, and public + private test cases).
- Partitions strictly by `contest_date` into:
  - `multilcb_test_200.jsonl`: newest 200 problems (saved & sealed untouched).
  - `multilcb_val_100.jsonl`: 100 problems stratified across `Easy` / `Medium` / `Hard` for this evaluation run.
- Writes `data_receipt.json` recording exact commit/source version, row counts, difficulty counts, date ranges, and SHA-256 digests.

---

### Component 3: Isolated Rust Sandbox & Diagnostics Grader

#### [NEW] [rust_sandbox.py](file://~/Desktop/seed/halo-private/competition/token_diet_rust/rust_sandbox.py)
- **Code Extraction:** Extracts Rust source from the Harmony `final` channel (preferring the last ```` ```rust ```` / ```` ```rs ```` fenced block, falling back to generic fenced block).
- **Isolated Compilation & Testing:** Compiles with `rustc --edition=2021 -O -o main main.rs` (15s compile timeout, 2 GB RAM) and executes all public + private test cases (6s per-test timeout, 512 MB RAM, output size cap, float-tolerant token comparison via Halo's `compare_tokens` + `find_stated_float_tolerance`).
- **Rust Diagnostics:**
  - Parses all `error[E\d{4}]` codes from `rustc` stderr and buckets borrow-checker/ownership/lifetime errors (`E0382`, `E0502`, `E0499`, `E0505`–`E0507`, `E0597`, `E0515`, `E0106`, `E0596`) separately from type/trait and syntax errors.
  - Runs single-file `clippy-driver --edition=2021 --emit=metadata --message-format=json main.rs` on compiling solutions to log total warnings and `clippy::redundant_clone`, plus source-level `.clone()` per 100 LOC and `unsafe` block counts.
- **Sandbox Backends:** Supports `baseten` (bounded to $\le 8$ concurrent sandboxes, using your Baseten credits) and `modal` (`ModalSandbox` gVisor, `block_network=True`, custom `debian_slim` + `rustc`/`clippy` image).

---

### Component 4: Single `RTX-PRO-6000` Modal Inference & Reporting

#### [NEW] [modal_eval_rust.py](file://~/Desktop/seed/halo-private/competition/token_diet_rust/modal_eval_rust.py)
- Reuses Halo's pinned vLLM serving image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`) and cached `hf-cache` volume (`unsloth/gpt-oss-20b-BF16@5a6fe4c0...`) on **`1× RTX-PRO-6000` (96 GB)** with strict `$10` budget guard & timeout.
- Runs all 4 passes back-to-back on the same warm vLLM server (`low` seed 101, `low` seed 202, `high` seed 101, `high` seed 202) at high concurrency (`64–128` in-flight requests), `temperature=1.0`, `top_p=1.0`, `max_tokens=8192`, pinned Harmony prompt date, returning exact `token_ids` and `finish_reason`.
- Saves raw generations to `/vol/runs/<run_id>/raw_generations.jsonl` and downloads them locally for grading + archiving.

#### [NEW] [report_baseline.py](file://~/Desktop/seed/halo-private/competition/token_diet_rust/report_baseline.py)
- Grades all 400 generations through `rust_sandbox.py`, writes `graded_val100.jsonl`, `baseline_pairs.tsv`, and `baseline_summary.json` with:
  - Side-by-side **`low` vs. `high`** comparison table (with paired bootstrap 95% CIs across the 100 problems × 2 seeds)
  - All 8 metric groups listed above
  - Gatekeeper decision (`>= 15%` vs. `< 15%` on `low` `Pass@1`).

---

## Verification Plan

### Automated Tests (Before Any Paid GPU/Sandbox Run)
1. **`pytest competition/token_diet_rust/test_rust_sandbox.py`:**
   - Known-good Rust stdin/stdout solution → `pass`, `compiled=True`, zero borrow-checker errors.
   - Wrong-answer solution → `wrong_answer`, `compiled=True`.
   - Deliberate borrow-checker bugs (`E0382` moved value, `E0502` mut/immut borrow) → `compile_error`, `compiled=False`, exact `rustc_error_codes` & `has_borrow_checker_error=True`.
   - Infinite loop → `tle` within timeout with clean teardown.
   - Redundant `.clone()` + `unsafe` snippet → compiles, flagged by `clippy-driver` and `.clone()`/`unsafe` counters.
2. **`pytest competition/token_diet_rust/test_prepare_multilcb.py`:**
   - Verifies zero overlap between `multilcb_val_100.jsonl` and `multilcb_test_200.jsonl`, strict date ordering, valid decoded test cases, and SHA-256 receipt integrity.
3. **1-Problem Live Smoke Test:**
   - Verify Baseten Sandbox (or Modal Sandbox fallback) compiles & runs a real Rust `A+B` + `clippy-driver` check cleanly before running all 400 completions.
   - Verify Harmony token parsing (`analysis` vs. `final` token counts) on `unsloth/gpt-oss-20b-BF16`'s tokenizer.

### Manual Verification
- Review `baseline_summary.json` (`low` vs. `high` table, borrow-checker error histogram, tokens/passing solution, and sample passing/failing Rust traces) together after the 400-generation run completes.
- Commit and push the evaluation scripts + small JSON/TSV summary artifacts (`< 10 MB`, no secrets) to your private `halo-private` branch so the `halo-competition` App records your progress.

# Implementation Plan: Zero-Hallucination Benchmark Curation & Language Selection Gate

## Goal Description

Design and execute a **hallucination-proof benchmark curation and language-selection pipeline** to find a programming language where:
1. **`gpt-oss-20b` (`reasoning_effort="low"`) is genuinely weak** (`5%–30% Pass@1`, high compiler/type error rate — unlike Rust, where we just measured `62.5% Pass@1` and `0` borrow-checker errors), **AND**
2. **Frontier models (`DeepSeek V4 Pro` / `Kimi K3.1 Pro`) are reliably strong** (`>= 55%–60% Pass@1`), giving a wide teacher–student gap (`>= 35–50` points) and high synthetic-data yield — while guaranteeing **zero LLM hallucinations** in the benchmark specification, test cases, or Multi-LCB PR harness.

Rather than committing blindly to Zig (which underwent major breaking stdlib changes across `0.14`, `0.15`, and `0.16`), we will first run a **cheap, supervised 30-problem Language Selection Gate** across **Zig (`0.15.2`), OCaml (`5.x`), Scala 3, and Racket (`8.x`)** (~3 min / ~\$0.20 on `1× RTX-PRO-6000` + Baseten Sandboxes, plus a ~\$0.50 frontier probe on the top 1–2 weak languages), then lock in the winning language for full curation and an optional `Multi-LCB/Multi-LCB` PR.

---

## Why Zig Has Versioning Risk — And How We Eliminate Hallucination

### The Real Zig Risk (Verified for 2025–2026)
- **Zero dependency risk for algorithmic benchmarks:** Single-file STDIN/STDOUT solutions compile directly via `zig build-exe -O ReleaseFast main.zig` using **only `std`** — no `build.zig.zon`, no third-party packages, and no network access.
- **High stdlib versioning risk:** Zig broke core APIs repeatedly:
  - **Zig `0.15.x` (late 2025):** `std.ArrayList(T)` became unmanaged by default (`.empty`, passing `allocator` to `append`/`deinit`), replacing `ArrayList(T).init(allocator)`.
  - **Zig `0.16.0` (April 2026):** Massive `std.Io` overhaul and `pub fn main(init: std.process.Init)` signature changes.
- **The Trap:** If you install Zig `0.16` without specifying the exact version, *even frontier teachers* will fail 50%+ on stale `0.13`/`0.14`/`0.15` I/O boilerplate — creating a noisy "version guessing game" rather than a clean coding benchmark.

### Five Ironclad Anti-Hallucination Guarantees

```mermaid
flowchart TD
    S["1. Human-Authored Source Problems\nLiveCodeBench release_v6 (AtCoder/Codeforces)\nLanguage-agnostic STDIN/STDOUT ground truth\n(ZERO LLM-written problems or expected outputs)"] --> P["2. Pinned Compiler + Compiler-Verified Spec\nImmutable Docker image digest, std-only, offline\nExact compiler version + verified I/O snippet in prompt"]

    P --> G1["3. Student Probe (30 problems)\ngpt-oss-20b (low) on 1x RTX-PRO-6000\nGate A: Student Pass@1 in 5% - 30%"]
    P --> G2["4. Frontier Teacher Probe (same 30 problems)\nDeepSeek V4 Pro / Kimi K3\nGate B: Teacher Pass@1 >= 55% & Gap >= 35 pts"]

    G1 --> VER["5. 5-Stage Deterministic Sandbox Gate (Baseten)\n(1) Compile std-only, 0 network\n(2) Pass 100% official public + private tests\n(3) Anti-cheat AST/ban check (no shell-out/FFI)\n(4) Solvability check (>=1 verified reference passes in <6s)\n(5) SHA-256 split receipt + strict date holdout"]
    G2 --> VER

    VER --> WIN["Lock Winning Language\n-> Full val_100 + test_200 Baseline\n-> Optional Multi-LCB PR (with passing pytest + numbers)"]
```

1. **Zero LLM-Generated Problems or Test Cases:** Every problem statement and every public/private `(stdin, stdout)` test case comes verbatim from `livecodebench/code_generation_lite` (`release_v6`, 611 native STDIN/STDOUT tasks already hashed in [data_receipt.json](file://~/Desktop/seed/halo-private/competition/token_diet_rust/data/data_receipt.json)). An LLM is **never** allowed to invent or modify test inputs/outputs.
2. **Immutable Pinned Toolchain (`std`-Only, Zero Packages):** Every candidate language runs inside a pinned container digest with **zero external packages**:
   - **Zig:** Pin **`0.14.1`** or **`0.15.2`** (NOT bleeding-edge `0.16`, where even frontier models still drift on the new `std.Io` rewrite) — compiled with `zig build-exe -O ReleaseFast main.zig`.
   - **OCaml:** Pin `ocaml/opam` (`ocamlopt -O2 -o main main.ml` — virtually zero breaking stdlib changes across decades!).
   - **Scala 3:** Pin `scala` / `scalac` `3.3 LTS` (already an official Multi-LCB language!).
   - **Racket:** Pin `racket/racket:8.14` (`raco exe` / `racket main.rkt`, zero breaking changes!).
3. **Compiler-Verified Prompt Header (Identical for Student & Teacher):**
   - For version-sensitive languages like Zig, include the **exact compiler version** (e.g., `Target compiler: Zig 0.14.1, std-only, single file main.zig`) AND a **short, 8-line minimal STDIN/STDOUT hello-world template that is automatically compiled & tested by our CI against the exact sandbox binary** before any benchmark runs!
   - If the compiler header itself doesn't compile cleanly with `exit_code == 0`, the pipeline refuses to start — making prompt-spec hallucination mathematically impossible.
4. **5-Stage Deterministic Execution & Anti-Cheat Gate:**
   - Every candidate program is graded strictly by executing the real compiler + binary inside an isolated Baseten microVM (never by LLM-as-a-judge!).
   - **Anti-cheat static check:** Reject solutions that shell out to Python/bash/C (`std.process.Child`, `Sys.command`, `Unix.open_process`, `sys.process`, `system`/`process`) or invoke `unsafe`/FFI to bypass the target language.
   - **Problem Solvability Audit (Benchmark Curation Rule):** Before certifying a problem for the benchmark in language $L$, verify via the sandbox that at least one reference solution compiles and passes 100% of its public + private tests within the per-test timeout (catching edge cases like 191 MB AtCoder I/O choking a slow Racket reader or 63-bit OCaml `int` vs `Int64`). Any language-unsolvable I/O outlier is quarantined and logged transparently in `quarantine.tsv` (never silently dropped!).
5. **Exact Multi-LCB Parity for PR Readiness:**
   - If a non-Multi-LCB language (Zig, OCaml, or Racket) wins the Language Selection Gate, our harness matches `Multi-LCB/Multi-LCB`'s exact `eval_plang_code` contract (`PLang` enum, `eval_script_<lang>`, `tests/tests_plangs/test_<lang>.py` covering accepted, wrong answer, empty code, runtime error, TLE, syntax error, and large input — modeled directly on [test_scala.py](file://~/.gemini/antigravity/brain/7f6d9b10-866b-46f5-b584-e9674309a6d6/scratch/Multi-LCB/tests/tests_plangs/test_scala.py)).

---

## User Review Required

> [!IMPORTANT]
> **Zig Version Choice (`0.14.1` vs. `0.15.2` vs. `0.16.0`):**
> - **Zig `0.14.1` (Recommended if testing Zig):** Still post-`2024-06` (`gpt-oss-20b`'s cutoff), has pre-overhaul `std.ArrayList` + `std.io.getStdIn()` that 2025/2026 frontier models know well, AND has much lower frontier hallucination than `0.16.0`.
> - **Zig `0.15.2`:** Tests unmanaged `std.ArrayList` (`.empty`) — even harder for `gpt-oss-20b`, slightly harder for frontier models unless the 8-line I/O + ArrayList snippet is included in the prompt.
> - **Zig `0.16.0`:** Not recommended for a benchmark yet — `std.Io` + `pub fn main(init)` changed in April 2026, so even frontier models will suffer high version noise.

> [!NOTE]
> **Why OCaml / Scala 3 May Beat Zig on Benchmark Cleanliness:**
> Unlike Zig, **OCaml 5.x**, **Scala 3.3 LTS**, and **Racket 8.x** have rock-solid, decades-stable standard libraries — zero version-drift noise, zero dependency issues, AND existing standard benchmarks (`Multi-LCB` for Scala, `MultiPL-E` for OCaml/Racket/Scala, `McEval` for all four). Running the 30-problem probe across all four simultaneously lets **real data** decide instead of guessing!

---

## Open Questions

Please confirm these three choices before I start building the 30-problem Language Selection Probe:

1. **Candidate Languages for the 30-Problem Probe:**
   Confirm probing **`Zig 0.14.1`**, **`OCaml 5`**, **`Scala 3`**, and **`Racket 8`** (or swap any out — e.g. `Zig 0.15.2`, `Haskell`, or `Gleam`).
2. **Prompt Fairness Policy for Zig (Version Header):**
   Should the Zig prompt include **only the compiler version string** (`Target compiler: Zig 0.14.1, std-only`) — matching Multi-LCB's standard prompt — OR also include a **compiler-verified 8-line STDIN/STDOUT template** (given identically to both student and teacher) to eliminate pure I/O boilerplate drift? *(We can even probe Zig with the version string alone first; if frontier models also stumble on I/O, add the verified 8-line template.)*
3. **Frontier Teacher Probe (Gate B):**
   To verify the teacher half of the gap on the winning 1–2 weak languages (30 problems × 1 rollout = ~\$0.30–\$0.60), confirm whether you want to probe **`DeepSeek V4 Pro` via OpenRouter** (needs `OPENROUTER_API_KEY`) or **`Kimi K3.1 Pro` via Baseten Model API** (uses your existing Baseten account!).

---

## Proposed Changes

All new code lives under `halo-private/competition/token_diet_multilang/` (keeping both `token_diet/` math and `token_diet_rust/` baseline completely intact).

### Component 1: Language Registry & Compiler-Verified Specs

#### [NEW] [lang_specs.py](file://~/Desktop/seed/halo-private/competition/token_diet_multilang/lang_specs.py)
Defines immutable `TargetLanguageSpec` entries for `zig`, `ocaml`, `scala`, and `racket`:
- Pinned Docker image, exact compiler/runtime command, compile timeout, run timeout (`6s`), markdown fence aliases, comment syntax, anti-cheat banned patterns (shell-out / FFI), and structured compiler error regexes (e.g. Zig `error:` categories, OCaml `Error: This expression has type ...`, Scala `Found: ... Required: ...`, Racket unbound/contract errors).
- Includes a minimal `smoke_program` (`A + B` over STDIN/STDOUT) and `smoke_error_program` (deliberate type/compile error) for every language so CI verifies every sandbox image and compiler version before any benchmark runs.

---

### Component 2: 30-Problem Stratified Probe & Student Generation (Gate A)

#### [NEW] [build_probe_30.py](file://~/Desktop/seed/halo-private/competition/token_diet_multilang/build_probe_30.py)
- Selects **30 problems** (`15 Easy + 15 Medium`) deterministically from the existing hashed `multilcb_val_100_prompts.jsonl` (strictly keeping `test_200` untouched!).
- Renders exact Multi-LCB prompts for each target language and writes `probe_30_receipt.json` with SHA-256 digests.

#### [NEW] [modal_probe_student.py](file://~/Desktop/seed/halo-private/competition/token_diet_multilang/modal_probe_student.py)
- Runs base `unsloth/gpt-oss-20b-BF16` (`reasoning_effort="low"`, seed `101`, `max_tokens=8192`) on **`1× RTX-PRO-6000`** (`single_use_containers=True`, hard \$3 cap) across all 4 languages (`30 × 4 = 120` generations total — ~2–3 minutes GPU runtime, ~**\$0.20**!).
- Captures exact Harmony `analysis_tokens`, `final_tokens`, `total_tokens`, and `finish_reason`.

---

### Component 3: Multi-Language Streaming Baseten Grader & Anti-Cheat Verifier

#### [NEW] [grade_multilang.py](file://~/Desktop/seed/halo-private/competition/token_diet_multilang/grade_multilang.py)
- Reuses our proven zero-disk `curl`-streaming Baseten microVM architecture (`2 vCPU / 4 GB`, `--idle-ttl 15m --max-age 30m`, guaranteed `delete --yes` + `wait_until_baseten_clean`).
- For each language, boots 1 microVM with its pinned official image, runs the language's `smoke_program` + `smoke_error_program` first (refusing to grade if the compiler version or smoke check fails!), compiles all 30 student submissions, checks anti-cheat rules (zero shell-outs/FFI), streams the 30 official test suites from `livecodebench/code_generation_lite`, deletes the microVM immediately, and writes `student_probe_summary.json`.

---

### Component 4: Frontier Teacher Probe (Gate B) & Language Decision Report

#### [NEW] [probe_teacher.py](file://~/Desktop/seed/halo-private/competition/token_diet_multilang/probe_teacher.py)
- Runs **only on the top 1–2 languages where `gpt-oss-20b` scored in `5%–30% Pass@1`** (so we don't waste API spend on languages where the student is already strong!).
- Queries `DeepSeek V4 Pro` (OpenRouter) or `Kimi K3.1 Pro` (Baseten Model API) on the exact same 30 problems (1 concise rollout each, ~\$0.30–\$0.60 total with hard \$2 cap), grades with the exact same `grade_multilang.py` Baseten sandbox, and outputs `language_selection_report.json`:
  - Side-by-side table: `Student low Pass@1` | `Student Compile %` | `Teacher Pass@1` | `Teacher Compile %` | **`Teacher − Student Gap`** | `Median Compile Time` | `Anti-Cheat Violations` | `Infra Errors`.
  - Automatic recommendation of the winning language (plus whether a `Multi-LCB/Multi-LCB` PR applies).

---

### Component 5 (Post-Selection): Benchmark Certification & Optional `Multi-LCB` PR

*(Executed ONLY after you review `language_selection_report.json` and pick the winning language!)*
- Certify all 100 `val_100` + 200 `test_200` problems for the winning language (quarantining any language-specific I/O outlier transparently in `quarantine.tsv`).
- Prepare clean `Multi-LCB/Multi-LCB` PR branch (`plangs.py`, `testing_plang.py`, `tests/tests_plangs/test_<lang>.py`, conda/toolchain notes) with full `pytest` verification and baseline results table.

---

## Verification Plan

### Automated Tests (Zero Paid Spend Before Green)
1. **Prompt & Anti-Cheat Unit Tests (`pytest competition/token_diet_multilang/test_multilang.py`):**
   - Verify code fence extraction for `zig`, `ocaml`/`ml`, `scala`, `racket`/`scheme`.
   - Verify anti-cheat detector catches shell-out attempts (`std.process.Child`, `Sys.command`, `sys.process`, `(system ...)`), while allowing normal stdlib I/O.
   - Verify `probe_30` has 15 Easy + 15 Medium problems, zero overlap with `test_200`, and valid SHA-256 receipt.
2. **Per-Language Compiler Smoke Gate (Inside Each Baseten MicroVM):**
   - Before grading a single model output, assert `smoke_program` compiles and passes `A + B` (`exit_code == 0`, exact output match) AND `smoke_error_program` fails compilation (`exit_code != 0`) with expected compiler diagnostics.
3. **Supervised Teardown & Zero-Billing-Leak Audit:**
   - Independent `run-supervisor` audits Modal (`modal container list` empty, `state=stopped`) and Baseten (`baseten sandbox list -o json` == `{"items": []}`) after every stage.

### Manual Verification
- Inspect `language_selection_report.json` together (comparing Zig vs. OCaml vs. Scala 3 vs. Racket on `Student Pass@1`, `Teacher Pass@1`, compiler error types, and failure modes) before committing to full benchmark curation, a `Multi-LCB` PR, or any training.

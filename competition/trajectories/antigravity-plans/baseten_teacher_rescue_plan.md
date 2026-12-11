# Baseten Teacher Rescue & Sandbox Verification Plan (10 Unsolved Dry-Run Problems)

## Goal Description

In our 50-problem dry run (`dryrun50-20261208-192443`), `gpt-oss-20b` solved **40 / 50 (80%)** problems in Scala 3, leaving **10 unsolved problems**:
- **8 LiveCodeBench `hard` problems** (`lcb:3091`, `lcb:3700`, `lcb:abc354_d`, `lcb:abc374_g`, `lcb:arc183_d`, `lcb:arc184_d`, `lcb:arc185_e`, `lcb:arc188_d`) that have `7–20` official contest `stdin`/`stdout` tests in `tests_compacted.jsonl` **but no reference solution** (`had_ref=False`).
- **2 TACO `medium_hard` problems** (`dc_taco:11`, `dc_taco:108`) that have `20` hidden `stdin`/`stdout` tests where the noisy scraped TACO reference failed to bridge cleanly in 2 tries.

This plan tests a strict **Teacher → Python Sandbox Verification → `gpt-oss-20b` Scala 3 Bridge → Scala 3 Sandbox Verification** loop on those 10 problems before we run the full `1,200`-problem dataset generation:

```mermaid
flowchart TD
    A["10 Unsolved Dry-Run Problems (7-20 Official Hidden stdin/stdout Tests Each)"] --> B["Step 1: Baseten Model API (deepseek-ai/DeepSeek-V4-Pro-0813) Generates Python 3"]
    B --> C["Step 2: Isolated Sandbox Container Runs py_compile + All Hidden stdin/stdout Tests"]
    C -- "Fails syntax, runtime, TLE, or any test" --> X["Discard Teacher Draft (Never Fed to Student)"]
    C -- "Passes 100% of hidden tests" --> D["Step 3: gpt-oss-20b on Modal RTX PRO 6000 Translates Verified Python to Scala 3 (3 tries: low/med)"]
    D --> E["Step 4: Isolated Sandbox Container Runs scalac 3.4.2 + All Hidden stdin/stdout Tests"]
    E -- "Passes 100% of tests" --> F["Step 5: Curate into Target-DPO & RL Pool (Masking Bridge Analysis to Prevent Hint Leakage)"]
```

## How We Verify That the Teacher's Python Code Is Actually True

> [!IMPORTANT]
> **Two-stage ground-truth verification inside an isolated ephemeral container (`single_use_containers=True`):**
> 1. **Python Compiler / Bytecode Syntax Check (`python3 -m py_compile main.py`):** Rejects malformed or truncated snippets immediately (`status = "compile_error"`).
> 2. **Official Contest Hidden Test-Suite Execution:** Eventhough the 8 `lcb:*` problems lack a *reference code solution*, every single one of the 10 problems already carries **7 to 20 official public + private `(stdin, expected_stdout)` test pairs** in `tests_compacted.jsonl` (`15–20` tests on 9 problems; `7` tests on `lcb:arc183_d`). The container executes `python3 main.py` on **every test input** (`15s` timeout per test) and checks `stdout` with Multi-LCB's token comparator (exact token match + case-insensitive booleans + stated float tolerance). Only **`passed == total` (100% pass)** is marked `verified_pass = True` and forwarded to `gpt-oss-20b`.

## User Review Required

> [!NOTE]
> **Infrastructure & Budget Choices for Approval:**
> - **Teacher API:** Uses your authenticated Baseten OAuth CLI session (`<email redacted>`) calling **`deepseek-ai/DeepSeek-V4-Pro-0813`** (`\$1.32/1M` in, `\$3.96/1M` out). Estimated cost for 10 problems: **~\$0.20–\$0.35** from your \$100 Baseten credits (**\$0** OpenRouter spend).
> - **Verification Sandbox Container:** Runs inside our isolated ephemeral **Modal 16-vCPU container** (`eclipse-temurin:23-jdk` + `Python 3.12` + `Scala 3.4.2`, `single_use_containers=True`, **~\$0.01** CPU cost, ~30s runtime) rather than Baseten's pre-release `sandbox exec` (which timed out at 300s earlier).
> - **Student Bridge Inference:** `1× RTX PRO 6000` on Modal (`anubrat23`) for `≤30` Scala 3 bridge completions (`3` tries × up to `10` verified problems): **~\$0.25–\$0.35**, ~4 min.
> - **Execution Style:** Deterministic bash script (`run_teacher_rescue_test.sh`) with `trap cleanup EXIT`—zero LLM monitoring/polling.

## Proposed Changes

All changes stay isolated inside `halo-private/competition/token_diet_scala_sft/` (zero edits to `competition/token_diet/`, `submission.yaml`, or `checkpoint-250/`).

---

### Component 1: Baseten Teacher Fetcher & Sandbox Verifier

#### [MODIFY] [baseten_teacher_ref.py](file://~/Desktop/seed/halo-private/competition/token_diet_scala_sft/baseten_teacher_ref.py)
- Support `--attempts-per-problem` (default `1`, optional `2` at `temperature=0.3` / `0.6` if we want a retry when an extraction is empty) and save clean audit metadata (`problem_id`, `teacher_model`, `lang`, `code`, `prompt_tokens`, `completion_tokens`, `est_cost_usd`).
- Strip any Scala-specific formatting trailer from `user_prompt` so `DeepSeek-V4-Pro-0813` sees only the clean problem specification and `stdin`/`stdout` requirements.

#### [MODIFY] [modal_grade_scala.py](file://~/Desktop/seed/halo-private/competition/token_diet_scala_sft/modal_grade_scala.py)
- Confirm `--mode refs` runs `python3 -m py_compile` followed by full hidden test-suite execution inside `grade_refs_remote`, printing a per-problem verification table (`problem_id`, `status`, `passed/total`, `error`) in addition to writing `teacher_baseten_verified.jsonl`.

---

### Component 2: Leak-Safe Student Bridge & Curation

#### [MODIFY] [build_next_prompts.py](file://~/Desktop/seed/halo-private/competition/token_diet_scala_sft/build_next_prompts.py)
- In `build_python_bridge`, instruct `gpt-oss-20b` to write a self-contained Scala 3 solution without referring to the reference snippet in its explanation, and generate 3 tries per verified problem: `("low", 0.7, 4096)`, `("medium", 0.7, 8192)`, `("medium", 0.9, 8192)`.

```python
        bridge_user = (
            f"{row['user_prompt']}\n\n"
            f"### Verified Reference Algorithm ({ref_lang}):\n"
            f"```{ref_lang}\n{ref_code[:6000]}\n```\n\n"
            "Write a clean, idiomatic Scala 3 program implementing this algorithm that reads from stdin and writes to stdout. "
            "Reason about the problem directly as a standalone Scala 3 solution without mentioning the reference snippet."
        )
```

#### [MODIFY] [curate_datasets.py](file://~/Desktop/seed/halo-private/competition/token_diet_scala_sft/curate_datasets.py)
- **Fix Harmony hint-leakage in DPO pairs:** Currently, if a problem is solved *only* via `python_bridge`, section B (`natural_compile_vs_pass` / `logic_vs_pass`) sets `chosen = all_passes[0]` and copies `chosen_analysis` alongside the original hint-free `prompt_messages`. Update `curate_datasets.py` to record `"chosen_is_bridge": best["stage_kind"] == "python_bridge"` on any bridge-derived DPO pair so Stage 2 `Target-DPO` masks `analysis` tokens and applies preference loss **strictly on the `final` Scala 3 code tokens** (while continuing to exclude `python_bridge` from single-turn `sft_curated.jsonl` and including rescued problems in `rl_pool.jsonl`).

---

### Component 3: Deterministic Bash Orchestrator

#### [MODIFY] [run_teacher_rescue_test.sh](file://~/Desktop/seed/halo-private/competition/token_diet_scala_sft/run_teacher_rescue_test.sh)
- Switch Step 1 back from `openrouter_teacher_ref.py` to `baseten_teacher_ref.py` (`--model deepseek-ai/DeepSeek-V4-Pro-0813 --include-existing-ref --only-dryrun`).
- Wire Step 2 (`modal_grade_scala.py --mode refs`), Step 3 (`build_next_prompts.py` → `modal_gen_scala.py` → `modal_grade_scala.py`), and Step 4 (`curate_datasets.py` → `curated_with_teacher/`), keeping `trap cleanup EXIT` to guarantee `0` active Modal apps on exit.

---

### Component 4: Full-Run Integration (Ready After 10-Problem Validation)

#### [MODIFY] [run_scala_datagen.sh](file://~/Desktop/seed/halo-private/competition/token_diet_scala_sft/run_scala_datagen.sh)
- Add `--baseten-teacher-model` flag (alongside `--openrouter-model`) so once we inspect the 10-problem rescue rate, launching the full `1,200`-problem run is a single bash flag (`--full --baseten-teacher-model deepseek-ai/DeepSeek-V4-Pro-0813`).

## Verification Plan

### Automated Tests & End-to-End Execution
1. Syntax & static verification (`\$0` local):
   ```bash
   bash -n competition/token_diet_scala_sft/run_teacher_rescue_test.sh competition/token_diet_scala_sft/run_scala_datagen.sh
   python3 -m py_compile competition/token_diet_scala_sft/*.py
   ```
2. Execute the 10-problem end-to-end test in bash (no LLM polling):
   ```bash
   bash competition/token_diet_scala_sft/run_teacher_rescue_test.sh
   ```
3. Post-run verification checks:
   - Inspect `teacher_baseten_verified.jsonl` to confirm exact count of `DeepSeek-V4-Pro-0813` Python solutions passing `py_compile` + `100%` of hidden `stdin`/`stdout` tests (`X / 10`).
   - Inspect `graded_teacher_bridge.jsonl` & `curated_with_teacher/yield_summary.json` to measure how many verified Python solutions `gpt-oss-20b` successfully converted into `scalac 3.4.2`-verified Scala 3 (`40/50 → Y/50`).
   - Verify zero leaked resources:
     ```bash
     MODAL_PROFILE=anubrat23 uvx --from modal modal app list
     baseten sandbox list -o json
     ```

### Manual Verification
- Review the reported 10-problem funnel (`10 unsolved → X verified Python → Y verified Scala 3`) and exact Baseten + Modal spend (`~\$0.50–\$0.70` total) to decide whether to run the full `1,200`-problem generation with this Baseten teacher step enabled.

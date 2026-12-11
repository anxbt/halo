# Plan: One-Row-Per-Question Ledger + Fixing "Poisoned" Reasoning Traces

## Goal

1. Save **everything we learn about each question in one row**: the prompt, all 8 attempts with their reasoning, whether any passed, what went wrong in each, the compiler-repair attempts, the Python answer (from the dataset or from GLM-5.4) and whether it passed, and the Python→Scala attempts.
2. Decide which reasoning traces are **safe to train on**. You're right that some of them are "poisoned".

Nothing is sent to the GPU until you approve this. Everything is stopped right now (0 Baseten models, 0 Daytona sandboxes, 0 Modal containers).

---

## Part 1: The Ledger File (`problem_ledger.jsonl`, one row per question)

This is your layout, column by column. Each stage fills in its own columns. If a stage didn't run for a question (for example, it passed on the first try), those columns are `null`.

| # | Column | What it holds |
|---|---|---|
| 1 | `problem_id`, `source`, `platform`, `difficulty`, `num_tests` | Which question it is and how many golden tests it has |
| 2 | `prompt_messages` | The exact system prompt and question we gave the model (`Reasoning: low`) |
| 3 | `initial_attempts` | A list of all **8** attempts. Each one has `reasoning_trace`, `final_answer`, `scala_code`, `tokens` (thinking / final / total), `temperature`, `seed`, `status` (`pass` / `compile_error` / `tle` / `wrong_answer` / `runtime_error` / `no_code` / `truncated`), `tests_passed` (e.g. `14/20`) and `error` (the exact `scalac` message or the failing test) |
| 4 | `initial_pass_count` | How many of the 8 passed, from 0 to 8 |
| 5 | `solved_initially` | **yes / no** |
| 6 | `repair_attempts` | Filled only when an attempt failed with a compile error or a time-out. Each entry has `which_attempt_it_fixes`, `compiler_feedback_shown` (the exact error text we showed it), `reasoning_trace`, `final_answer`, `status`, `tests_passed` |
| 7 | `solved_by_repair` | **yes / no / null** |
| 8 | `python_reference` | `source` (`dataset` / `glm-5.4` / `deepseek`), `code`, `verified` (**yes / no**), `tests_passed`, `teacher_tokens`, `cost_usd` |
| 9 | `bridge_attempts` | 3 attempts where we told the model "here is a working Python solution, write it in Scala". Each has `reasoning_trace`, `final_answer`, `status`, `tests_passed`, `mentions_python` (yes/no, see Part 2) |
| 10 | `bridge_repair_attempts` | One more repair round if a bridged answer had a compile error or time-out |
| 11 | `solved_by_bridge` | **yes / no / null** |
| 12 | `final_outcome` | `solved_first_try` / `solved_after_repair` / `solved_with_python` / `unsolved` |
| 13 | `best_attempt_id` | Which attempt we would train on, if any |

> [!NOTE]
> This is a **storage layout**. It doesn't change how anything is generated. A small new script, `build_problem_ledger.py`, merges the per-stage files into this one row per question, and the SFT, DPO and GRPO files are then cut from the ledger. Because it rebuilds from files already on disk, I can test it on the finished 50-question dry run for **$0** before we spend anything.

---

## Part 2: Which Reasoning Traces Are Poisoned (Your Concern Is Correct)

At exam time the model only sees the bare question and has to work everything out on its own. A trace is only useful for training if it looks like that. When the model already had the answer in front of it, its "thinking" is really "copy this into Scala", not solving the problem.

| Where the solution came from | What the model saw | Thinking trace safe to train on? |
|---|---|---|
| **Passed in one of the 8 first tries** | The bare question | ✅ **Safe.** Real problem-solving. |
| **Fixed after a compiler error** | Its own broken code + the `scalac` error | ⚠️ **Poisoned.** It reasons about "fixing line 84", which never happens at exam time. |
| **Python→Scala bridge** | A working Python solution | ❌ **Poisoned.** It "knows" the algorithm without working it out. |

From the dry run: of 47 solved questions, about **39 came from first tries (clean)** and **8 came from bridging**. That's only about 17%, but they are the **hardest** questions, which are exactly the ones we most want to teach.

### Three ways to handle the poisoned ones

| Option | What we do | Upside | Downside |
|---|---|---|---|
| **A. Keep the code, mask the thinking** *(current default)* | The trace stays in the training sequence, but the model gets **no loss on it**, only on the final Scala code | Thinking stays ON during training (avoids the thinking-off gap you hit before), and the model learns the correct code | The masked trace in context is still answer-conditioned, so this is a small mismatch |
| **B. Re-generate a clean trace ("self-rationalization", the STaR paper)** | Show the model the **bare question** plus the **verified Scala code**, ask it to write a short trace that works the problem out from scratch without mentioning Python or any hint, then check that trace with the same leak filter | Gives a full trace on the hardest questions; STaR showed this helps | The trace was still written by someone who knows the answer, so it can "jump" to the right idea. ~$0.30 more GPU |
| **C. No traces from poisoned rows, only DPO and GRPO** | Repaired and bridged answers go **only** into DPO (as "good code" vs the model's own broken code, thinking masked) and the GRPO pool. SFT uses **only clean first-try traces** | Zero poisoned reasoning ever trained | SFT never sees the hardest algorithms. It has to rely on DPO plus live GRPO to pick them up |

**My recommendation is C, with A as a fallback.**
- SFT trains **only on clean first-try traces**, so every trace it sees is genuine `Reasoning: low` problem-solving.
- DPO uses the repaired and bridged answers **as code only** (thinking masked), comparing the right code against the model's own broken or wrong code on the **bare** prompt.
- GRPO puts those hard questions in the live pool, where the model has to find the reasoning **itself with no hints**. Any reasoning that gets rewarded there is genuinely its own.

---

## Part 3: Code Changes (only after you approve)

1. **[NEW] `build_problem_ledger.py`**: merges `graded_initial`, `graded_repair`, `teacher_*_verified`, `graded_bridge` and `graded_bridge_repair` into `problem_ledger.jsonl`, with the columns above. It also adds `mentions_python` / `mentions_error` flags using the leak filter.
2. **[MODIFY] `curate_datasets.py`**: reads from the ledger and applies whichever trace policy you choose (A, B or C).
3. **[FIX] `baseten_gen_scala.py`**: the pre-flight check found a bug. `baseten model push --instance-type` also needs `--environment production`. I'll fix that before any GPU run.
4. **[MODIFY] `run_scala_datagen.sh`**: adds one final step that builds the ledger.

---

## Open Questions

> [!IMPORTANT]
> 1. **Trace policy:** **C** (recommended), **A**, or **B**?
> 2. **Repair depth:** You mentioned "first pass, second pass" for compiler fixes. Today we do **1 repair round** on up to 2 broken attempts. Do you want **2 rounds** (show the new error again if the first fix still fails)? That adds roughly 5–10% more GPU time.

## Verification (all $0)

1. Build the ledger from the finished 50-question dry run and show you 3 sample rows: one that passed first try, one fixed by repair, and one solved with Python.
2. Check that the row counts match: 50 rows, and 8 initial attempts on every row.
3. After that, run the Baseten + Daytona smoke test, then launch the full 1,150-question run (only when you say go).

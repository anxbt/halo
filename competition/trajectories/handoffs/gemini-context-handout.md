# Gemini Context Handout — Scala 3 + Token Diet Post-Training on `gpt-oss-20b`

**Last Updated:** 9 December 2026  
**Competition Track:** White Circle Halo Post-Training Competition (`ft-gpt-oss`, Team Lead `@anxbt`)  
**Workspace Root:** `~/Desktop/seed`  
**Student Base Model:** `unsloth/gpt-oss-20b-BF16` @ revision `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`

---

## 1. Executive Summary & Core Mission

We are building a **single unified BF16 LoRA adapter** on `unsloth/gpt-oss-20b-BF16` for the White Circle Halo Post-Training Competition (`ft-gpt-oss`) that simultaneously:
1. **Fixes `gpt-oss-20b`'s severe weakness on Scala 3 (`scalac 3.4.2`, OpenJDK `23.0.2`):** Base `gpt-oss-20b` scores only **34.35% Pass@1** at `reasoning_effort="low"` (with **24.4%** `scalac` compile errors and `FastScanner` infinite-loop bugs) and **38.93% Pass@1** at `reasoning_effort="high"` (where **46.56%** of attempts truncate at the `28,672`-token cap and passing solutions consume **47,123 tokens per solve**).
2. **Enforces a "Token Diet" (high accuracy within tight token budgets):** Eliminates runaway `analysis`-channel overthinking and teaches concise, idiomatic, first-try-compiling Scala 3 solutions.
3. **Preserves our proven Math Token Diet gains (`Checkpoint 250`):** Our existing Math GRPO LoRA (`checkpoint-250`) cut SmallMath token usage by **22.1%** (`830.87 → 647.43` mean tokens) and increased answers correct within a 913-token budget from **690 → 750** across 1,800 attempts (`600 × 3` seeds) with zero overall accuracy loss (`849 → 848`). Zero-shot evaluation proved that `checkpoint-250` **did not transfer** to Scala (`34.35% → 33.59%` at `low`, `46.56% → 44.27%` truncation at `high`), establishing the need for dedicated **Scala 3 + Math replay** post-training.

### Where We Stand Right Now
- **Completed:** Rust diagnostic (`val_100`), Scala `3.4.2` calibration + Math-to-Scala transfer test (`131` tasks, Base vs `Checkpoint 250`), a 145-query literature review on low-resource PL post-training for MoE reasoning models, a **decontaminated `1,200`-problem Scala 3 training pool** (`$0` local), and a **50-problem end-to-end data-generation + container-verification smoke test (`dryrun50-20261208-192443`)** that reached **`47 / 50` (`94.0%`) verified Scala 3 solve rate** (`42` SFT rows, `112` `Target-DPO` pairs, `36` RL problems).
- **Next Immediate Step:** Apply 4 small dry-run lessons to `run_scala_datagen.sh` / `curate_datasets.py`, run the **full `1,200`-problem Scala 3 data-generation pipeline**, build the **~20% Math replay split**, and execute the **3-stage post-training pipeline (Stage 1 BF16 LoRA SFT → Stage 2 Offline `Target-RPO` DPO → Stage 3 Online Mixed-Domain GRPO)**.

---

## 2. Non-Negotiable Constraints, Accounts & Operational Rules

Read and obey every item below before running any command:

1. **DO NOT TOUCH Existing Math Submission Files:**
   - Never modify, overwrite, or delete:
     - `~/Desktop/seed/halo-private/competition/token_diet/`
     - `~/Desktop/seed/halo-private/competition/submission.yaml`
     - `~/Desktop/seed/halo-private/competition/SUBMISSION.md`
     - `~/Desktop/seed/token-diet/submission-draft/checkpoint-250/` (staged adapter SHA-256: `39fca7b840547bd370027429b3ae895f9bdef0e10260345e11e4ca82b00d258a`)
   - Keep all Scala data-gen and training scripts isolated inside `~/Desktop/seed/halo-private/competition/token_diet_scala_sft/` (or a sibling `token_diet_scala_train/`), and keep all large JSONL/checkpoint artifacts **outside git** under `~/Desktop/seed/token-diet/scala-data/` (`halo-private` enforces a strict **`< 10 MB` per-file git limit**; check `halo-private/AGENTS.md`).
2. **ZERO LLM Polling / Monitoring Loops:**
   - The user explicitly forbade using LLM turns or subagents to poll long-running jobs. Every multi-step cloud pipeline **must** run inside a deterministic bash script (`set -euo pipefail`, `trap cleanup EXIT`) launched asynchronously; wait passively for OS task completion notifications.
3. **Mandatory Cloud Teardown Verification (`$0` Idle Burn):**
   - After **every** Modal or Baseten job (including failures/interrupts), verify:
     - `MODAL_PROFILE=anubrat23 uvx --from modal modal container list` → **0 active containers** (and stop any non-stopped ephemeral apps via `modal app stop <app_id> --yes`).
     - `baseten sandbox list -o json` → **`{"items": []}`** (and `0` cached `td-*` sandbox images).
4. **Cloud Profiles, Credits & Remaining Budget:**
   - **Modal (`MODAL_PROFILE=anubrat23`):** Holds persistent volumes `hf-cache` (cached `unsloth/gpt-oss-20b-BF16` weights at `/mnt/pilot-hf-cache`) and `token-diet` (historical runs + `/vol/scala_diet/<run_id>`). Remaining GPU/CPU budget: **~$124–$129**. Always confirm estimated cost with the user before launching multi-dollar runs (`1,200`-problem full datagen or multi-GPU training).
   - **Baseten (`baseten` CLI OAuth logged in as `<email redacted>`):** Separate **$100 API credit pool** (~$4.27 used across dry-run teacher rescues; ~$95.73 remaining). Use `baseten model-api predict` directly (zero raw API-key handling). **Note:** The `OPENROUTER_API_KEY` inside `~/Desktop/seed/.env` returns `HTTP 401 User not found`—do **not** use OpenRouter and never print or log secrets from `.env`.
   - **macOS Sleep / Wi-Fi Resilience:** Local disk (`/System/Volumes/Data`) has **~48 GiB free**—never download 40 GB BF16 model weights locally (keep weights/merges on Modal volumes). Because macOS clamshell DarkWake sleeps after ~95s, **always run Modal GPU jobs with `modal run --detach`** + volume retrieval fallback (`modal volume get token-diet ...`), and **always query Baseten Model APIs with SSE streaming (`"stream": true`)** so long reasoning traces never suffer idle TCP connection resets.

---

## 3. Complete Workspace & Artifact Map

```text
~/Desktop/seed/
├── Gemini context handout.md                      # THIS HANDOVER DOCUMENT
├── token-diet/
│   ├── KNOWLEDGE_HANDOVER.md                      # Detailed Math Token Diet & Checkpoint-250 handover
│   ├── RL_PLAN.md                                 # Original Math Token Diet RL design
│   ├── submission-draft/
│   │   ├── checkpoint-250/                        # Frozen Math GRPO LoRA adapter (r=16, alpha=32 on q,k,v,o)
│   │   └── dataset/                               # Frozen Math splits: train-2600.jsonl, dev.jsonl (599),
│   │                                              #   dev-100.jsonl (100), smallmath.jsonl (600)
│   └── scala-data/                                # ALL Scala 3 data artifacts (outside git, >10 MB safe)
│       ├── problems_pool.jsonl                    # 1,200 decontaminated problems (3.43 MB, SHA-256: 0ad53924...)
│       ├── tests_compacted.jsonl                  # Up to 20 hidden stdin/stdout tests/problem (54.18 MB, SHA-256: d350961f...)
│       ├── pool_receipt.json                      # Source/difficulty counts, decontamination Jaccard proof, hashes
│       └── runs/
│           └── dryrun50-20261208-192443/          # Completed 50-problem dry run & 3 teacher-rescue iterations
│               ├── graded_initial.jsonl           # 400 initial rollouts (50 × 8: 5 low + 3 medium)
│               ├── graded_repair_high.jsonl       # 74 rollouts (48 scalac repairs + 26 high fallbacks)
│               ├── graded_bridge.jsonl            # TACO Python->Scala 3 bridge rollouts
│               ├── teacher_baseten_verified_v2.jsonl  # 64k DeepSeek verified Python refs (6/10 passed)
│               ├── graded_combined_v2.jsonl       # v2 bridge + initial TLE FastScanner repairs
│               ├── graded_bridge_repair_v2.jsonl  # v2 bridge scalac/TLE repairs
│               ├── teacher_rem3_ds_verified.jsonl # Uncapped SSE DeepSeek on remaining 3 (arc184_d 20/20)
│               ├── teacher_rem3_glm_verified.jsonl# Uncapped SSE GLM-5.4 high on remaining 2 (abc374_g, arc188_d 20/20)
│               ├── graded_bridge_v3.jsonl         # Scala 3 bridge on newly verified 3 (abc374_g, arc184_d passed)
│               ├── graded_bridge_repair_v3.jsonl  # 1-pass scalac repair on arc188_d (passed 20/20!)
│               ├── curated/                       # Base dry-run dataset (40/50 = 80% solved)
│               ├── curated_with_teacher_v2/       # After 64k DeepSeek + TLE repair (44/50 = 88% solved)
│               └── curated_with_teacher_v3/       # FINAL dry-run dataset (47/50 = 94.0% solved):
│                                                  #   sft_curated.jsonl (42), dpo_pairs.jsonl (112), rl_pool.jsonl (36)
└── halo-private/                                  # Private Halo repo (branch `work` @ 3bc92540...)
    ├── AGENTS.md                                  # Competition rules & <10 MB git file limit
    ├── agent-docs/models/gpt-oss.md               # CRITICAL Halo GPT-OSS architecture, sinks, EP & template docs
    ├── jinja-templates/gpt-oss/
    │   ├── gpt-oss-harmony.jinja                  # Exact OpenAI Harmony template (analysis + final + <|return|>)
    │   └── gpt-oss-multiturn.jinja                # Final-only template (writes empty analysis; DO NOT use when training CoT)
    ├── halo/rewards/graders/token_diet.py         # Existing Math Token Diet reward grader
    ├── examples/
    │   ├── sft/gptoss/gptoss-20b-multinode-ep.yaml
    │   ├── preference/gptoss/dpo-gptoss-20b-tulu3-prefmix-ep.yaml
    │   └── grpo/environmental/gptoss/vllm/gptoss-20b-code-contests-lora-ep1.yaml
    └── competition/
        ├── token_diet/                            # UNTOUCHABLE Math Token Diet scripts, grpo-full.yaml & results
        ├── token_diet_rust/                       # Phase B Multi-LCB Rust val_100 baseline scripts & results
        ├── token_diet_scala/                      # Phase C Multi-LCB Scala 131 eval harness (OpenJDK 23 + Scala 3.4.2):
        │   ├── data/                              #   Frozen 131 Multi-LCB Scala eval benchmark (2025-02-01..2025-04-06)
        │   ├── modal_eval_scala.py                #   vLLM evaluator (supports base BF16 or folded LoRA checkpoint)
        │   ├── scala_sandbox.py                   #   Scala 3 code extractor, scalac error classifier & runner
        │   ├── report_scala.py                    #   Paired bootstrap CI & metrics reporter
        │   └── results/                           #   scala-131-base-20261207-02 & scala-131-ckpt250-20261207-01
        └── token_diet_scala_sft/                  # Phase E/F Scala 3 training-data generation & curation pipeline:
            ├── prepare_scala_pool.py              #   Builds decontaminated 1,200-problem pool + compacted tests
            ├── build_next_prompts.py              #   Builds initial, repair_and_high (scalac + TLE), and python_bridge jobs
            ├── modal_gen_scala.py                 #   1× RTX-PRO-6000 (96 GB) vLLM Harmony generator w/ volume checkpointing
            ├── modal_grade_scala.py               #   16-vCPU Modal container verifier (`--mode scala` and `--mode refs`)
            ├── baseten_teacher_ref.py             #   SSE-streamed Baseten Model API teacher fetcher (GLM-5.4 / DeepSeek-V4-Pro)
            ├── curate_datasets.py                 #   Produces sft_curated.jsonl, dpo_pairs.jsonl, rl_pool.jsonl, yield_summary.json
            ├── run_scala_datagen.sh               #   End-to-end deterministic bash orchestrator (--dryrun-50 / --full)
            └── run_teacher_remaining3.sh          #   Unified uncapped DeepSeek -> GLM-5.4 high fallback rescue script
```

Additional detailed analysis artifacts from earlier sessions live in `~/.gemini/antigravity/brain/7f6d9b10-866b-46f5-b584-e9674309a6d6/`:
- `walkthrough.md` — Full empirical tables for Rust `val_100`, Scala `131` Base vs `Checkpoint 250`, and Scala 50-problem dry run (`v1`, `v2`, `v3`).
- `low_resource_language_literature_review.md` — 145-Tavily-call literature synthesis with ~90 verified papers/citations.
- `baseten_teacher_rescue_plan.md` — Container-verified teacher rescue architecture.

---

## 4. Everything Done & Measured So Far (Chronological Evidence)

### 4.1 Math Token Diet Baseline (`Checkpoint 250` — Our Anchor to Preserve)
- **Training setup:** `unsloth/gpt-oss-20b-BF16`, attention-only LoRA (`r=16, alpha=32` on `q_proj, k_proj, v_proj, o_proj`; `7,962,624` trainable params), online GRPO (`loss_type: dapo`, `beta: 0.0`, `num_generations: 8`, `reasoning_effort: low`, `attn_implementation: flex_attention`, `reset_sinks: false`) on `2,600` filtered math prompts (`competition/token_diet/grpo-full.yaml`).
- **Reward (`halo/rewards/graders/token_diet.py`):** `0.9 + 0.1 * max(0, 1 - generated_tokens / 1896)` if `Math-Verify 0.9.0` marks the final answer correct; `0.0` otherwise.
- **Accuracy guard:** Stopped automatically at update 750 when the 100-question probe dropped ≥5 pp twice (`73% → 74% @ step 250 → 65% @ step 500 → 55% @ step 750`), selecting **`checkpoint-250`**.
- **Held-out SmallMath (`600` questions × `3` seeds = `1,800` paired attempts at `low`):**
  - Overall accuracy: `849/1800` (`47.17%`) → `848/1800` (`47.11%`, 95% CI `[-1.50, +1.44]` pp).
  - Mean generated tokens: **`830.87 → 647.43` (`-22.1%`, `-183.44` tokens)**.
  - Correct within 913-token budget: **`690 → 750` (`38.33% → 41.67%`, `+3.33` pp, 95% CI `[+1.89, +4.83]`)**.

### 4.2 Smoke Test 1: Multi-LCB Rust Baseline (`val_100`, 2 Seeds = 200 Attempts/Mode)
- **Why we ran it:** Tested whether Rust was an underperforming language needing SFT+RL on `gpt-oss-20b`.
- **Result (`token_diet_rust/results/rust-val100-base-20261207-01/baseline_summary.json`):**
  - Base `low`: **`62.5%` Pass@1** (`95.3%` Easy / `64.3%` Medium / `35.0%` Hard), **`88.0%` first-try compile rate**, **`0.0%` borrow-checker errors (`0/400`)**, **`841.8` mean tokens**.
  - Base `high` (`8,192` cap): `47.5%` Pass@1 only because **`50.0%` (`90%` of Hard) truncated** inside `analysis` before emitting code (`95/100 = 95%` conditional pass rate when it finished!).
- **Decision:** `gpt-oss-20b` already masters Rust syntax and the borrow checker (`62.5%` Pass@1 vs `15%` SFT gate). We pivoted to `gpt-oss-20b`'s worst-performing compiled language on Multi-LCB: **Scala 3**.

### 4.3 Smoke Test 2: Multi-LCB Scala `3.4.2` Calibration & Math-to-Scala Transfer (`N = 131`)
- **Benchmark (`token_diet_scala/data/`):** All **131** official Multi-LCB Scala tasks (`2025-02-01..2025-04-06`: `82` AtCoder + `49` LeetCode; `31` Easy / `39` Medium / `61` Hard), sealed as our **untouched final evaluation benchmark**.
- **Protocol:** Graded in isolated microVMs with **OpenJDK `23.0.2` + Scala `3.4.2`**, `temperature=1.0`, `top_p=1.0`, `max_context=32,768`, `max_tokens=28,672`, seed `101`, comparing **Base `gpt-oss-20b`** vs **Math `Checkpoint 250` (folded into BF16)**.

| Metric (`N = 131` per mode, Seed `101`) | Base `Low` | Ckpt-250 `Low` | Base `High` | Ckpt-250 `High` |
|---|---:|---:|---:|---:|
| **`Pass@1` Overall** | **34.35%** (45/131) | 33.59% (44/131) | **38.93%** (51/131) | 36.64% (48/131) |
| **Easy / Medium / Hard `Pass@1`** | 71.0 / 38.5 / 13.1% | 80.6 / 35.9 / 8.2% | 87.1 / 46.2 / 9.8% | 90.3 / 41.0 / 6.6% |
| **First-Try Compile Rate** | 65.65% (86/131) | 69.47% (91/131) | 51.15% (67/131) | 51.91% (68/131) |
| **`scalac` Compile Errors** | **32** (`24.4%`) | 24 (`18.3%`) | 3 | 4 |
| **Truncated at `28,672`-Token Cap** | 0.0% (0) | 0.0% (0) | **46.56%** (61/131) | **44.27%** (58/131) |
| **Mean Total Output Tokens** | 934.2 | 906.8 | **18,345.6** | **18,066.9** |
| **Total Tokens per Passing Solution** | 2,719.4 | 2,699.7 | **47,123.1** | **49,307.7** |

- **What this established:**
  1. Our Scala `3.4.2` harness matches published `multi-lcb.github.io` `GPT-OSS-20B (High)` = `35.88%` (`38.93%` single-seed).
  2. **Zero-shot Math RL transfer is null on Scala:** Every paired 95% bootstrap CI spanned zero (`-0.76 pp` at `low`, `-2.29 pp` at `high`), and `high` truncation barely budged (`46.56% → 44.27%`).
  3. **Huge headroom on both fronts:** At `low`, 1 in 4 programs fails `scalac 3.4.2` compilation (Scala 2→3 syntax drift + strict type mismatches) and Hard accuracy is just `13.1%`. At `high`, nearly half of all problems hit `28,672` tokens with zero code emitted.

### 4.4 Decontaminated `1,200`-Problem Scala 3 Training Pool (`$0` Local)
- Built via `prepare_scala_pool.py` into `~/Desktop/seed/token-diet/scala-data/`:
  - `problems_pool.jsonl` (`3.43 MB`, SHA-256 `0ad539248f6e8f27448b1b417cee99eddc472a6698d7bacfc1ae6de750184210`):
    - **`914`** pre-`2025-02-01` LiveCodeBench problems (`510` AtCoder, `395` LeetCode converted to self-contained `stdin`/`stdout` harnesses, `9` Codeforces; `291` easy / `341` medium / `282` hard).
    - **`286`** DeepCoder TACO `stdin`/`stdout` problems (`medium_hard`, ≥5 hidden tests, bundled Python reference solutions).
    - **`50`** stratified problems flagged `"is_dryrun_50": true` for the smoke test.
  - `tests_compacted.jsonl` (`54.18 MB`, SHA-256 `d350961f728440b633a5ce80f26af88a9a16fdd457919ea625b94b46e578bb77`): up to `20` `(input, output)` hidden test pairs per problem (`≤ 128 KB` each).
  - **Strict decontamination (`pool_receipt.json`):** All `131` Multi-LCB Scala eval IDs (`2025-02-01..2025-04-06`) excluded by ID and date cutoff; max 5-gram Jaccard similarity between any training problem and any of the 131 eval tasks is **`0.163`**.

### 4.5 Smoke Test 3: The 50-Problem Dry Run & Container-Verified Teacher Rescue (`dryrun50-20261208-192443`)
We ran a 4-stage data-acquisition ladder across the 50 stratified dry-run problems and iteratively debugged every bottleneck:

1. **Base Ladder (`curated/` — `40 / 50` = `80.0%` solved, ~$1.95 Modal):**
   - **Step 1 (`initial`, `n=8` per problem = `5 low` @ 4,096 cap + `3 medium` @ 8,192 cap across temps `0.6, 0.8, 1.0`):** Solved **`37 / 50` (`74.0%`)** (`178 / 400` passing rollouts).
   - **Step 2 (`compiler_repair` + `high_fallback`):** Feeding `scalac 3.4.2` stderr back to `gpt-oss-20b` fixed **`22 / 48` (`45.8%`)** broken drafts (`+1` new problem → `38 / 50`). Meanwhile **`0 / 26` (`0%`)** `high_fallback` attempts passed (`26/26` truncated inside `analysis` at `12,288` tokens!). We permanently disabled `high_fallback` (`include_high=False`).
   - **Step 3 (`python_bridge` using existing TACO Python refs):** Solved `+2` new TACO problems → **`40 / 50` (`80.0%`)**.
2. **Teacher Rescue v1 (`16k` `DeepSeek-V4-Pro-0813`) & Discovery of the `FastScanner` `TLE` Bug:**
   - On the 10 remaining unsolved problems, `DeepSeek-V4-Pro-0813` at `max_tokens=16,384` truncated inside `<think>` on `8/10`, but on the **`2/2` where it emitted Python**, **100% passed `py_compile` + `20/20` hidden tests** inside our isolated Modal container (`modal_grade_scala.py --mode refs`).
   - When `gpt-oss-20b` bridged those 2 Python solutions to Scala 3, **4 of 6 drafts compiled cleanly yet hit `TLE (15s)` on Test 0**. Inspection exposed a pervasive `gpt-oss-20b` Scala bug: Scala has no `++` operator, so `gpt-oss-20b` translates Java's `buffer[ptr++]` in `FastScanner.readByte()` as `buffer(ptr).toInt` **without `ptr += 1`**, freezing forever on byte 0! Auditing `graded_initial.jsonl` confirmed **`21 / 24` (`87.5%`) of all initial `TLE` failures** had this exact bug.
3. **Teacher Rescue v2 (`64k` `DeepSeek-V4-Pro-0813` + `TLE` Loop Repair, `curated_with_teacher_v2/` — `44 / 50` = `88.0%` solved):**
   - Raising `max_tokens` to `65,536` verified **`6 / 10`** previously unsolved problems against 100% of hidden Python tests (`dc_taco:108`, `dc_taco:11`, `lcb:3091`, `lcb:3700`, `lcb:abc354_d`, `lcb:arc185_e`).
   - Adding `status == "tle"` repair prompts to `build_next_prompts.py` + bridging lifted solve rate to **`44 / 50` (`88.0%`)** and harvested **`19` verified `tle_loop_repair` DPO pairs**!
4. **Teacher Rescue v3 (Uncapped `980k` SSE-Streamed `DeepSeek-V4-Pro-0813` → `zai-org/GLM-5.4` `high` Fallback, `curated_with_teacher_v3/` — `47 / 50` = `94.0%` solved):**
   - Remaining 3 target problems (`lcb:abc374_g`, `lcb:arc184_d`, `lcb:arc188_d`) had truncated at 64k (`lcb:arc183_d` is a multi-answer constructive task with no custom checker and was left dropped).
   - Uncapped SSE `DeepSeek-V4-Pro-0813` solved `lcb:arc184_d` (`206,202` tokens, `$0.8171`, verified `20/20` Python → passed `20/20` Scala 3 on first bridge), while spinning `213k` and `178k` tokens (`$1.55`) without emitting code on the other two.
   - Automatic fallback to **`zai-org/GLM-5.4` (`reasoning_effort="high"`)** solved **both** `lcb:abc374_g` (`4,211` tokens, **`$0.0193`**) and `lcb:arc188_d` (`50,059` tokens, **`$0.2217`**) → both passed `20/20` Python hidden tests → `lcb:abc374_g` passed `20/20` Scala 3 directly, and `lcb:arc188_d` passed `20/20` Scala 3 after 1 `scalac` repair turn (fixing Scala 2 `do { ... } while` syntax)!
   - **Final 50-problem dry-run totals (`curated_with_teacher_v3/yield_summary.json`):** **`47 / 50` (`94.0%`) solved** across `543` graded rollouts → **`42` SFT rows**, **`112` `Target-DPO` pairs**, **`36` RL problems**.

---

## 5. Seven Key Facts Established From the Dry Run

1. **Cross-Language Python → Scala 3 Bridging Works (`80.0%` Rescue Rate on `0-for-108` Pure-Scala Failures):**
   - Across **10 problems** where `gpt-oss-20b` went **`0 / 108`** on its own in pure Scala (`0/10` to `0/12` per problem across `low`, `medium`, `high`, and Scala-only repairs), showing `gpt-oss-20b` a container-verified Python 3 solution enabled `gpt-oss-20b` to write a **100% hidden-test-passing Scala 3 program on `8 / 10` (`80.0%`)** (`dc_taco:108`, `dc_taco:137`, `dc_taco:181`, `lcb:3091`, `lcb:abc354_d`, `lcb:abc374_g`, `lcb:arc184_d`, `lcb:arc188_d`) in **`771`–`3,806` native tokens**!
   - Why: Decoupling *algorithm discovery* (handled by Python teacher + hidden-test container verification) from *Scala 3 synthesis* keeps outputs 100% inside `gpt-oss-20b`'s own token distribution—avoiding the catastrophic reasoning collapse documented when splicing an external model's code onto `gpt-oss-20b`'s `analysis` channel.
2. **`zai-org/GLM-5.4` (`reasoning_effort="high"`) Should Be Primary Teacher (6–10× More Cost-Efficient Than Uncapped DeepSeek):**
   - On Baseten (`1,048,576` context window, `$1.40 / $4.40` per 1M tokens), `GLM-5.4` at `high` solved both ultra-hard AtCoder problems DeepSeek missed for **`$0.2409` combined** (`4.2k` and `50.1k` output tokens vs `178k–213k` on DeepSeek).
   - **Action for the `1,200`-problem run:** Query `zai-org/GLM-5.4` (`--reasoning-effort high --max-tokens 131072`) **first** on all `0/8` post-repair misses lacking a verified Python ref, verify in Modal CPU sandbox, and fall back to `deepseek-ai/DeepSeek-V4-Pro-0813` (`--max-tokens 65536`) only on any unverified remainder.
3. **Never Run `gpt-oss-20b` `high_fallback` During Scala Data Gen:** `0/26` passed (`100%` truncated at `12,288` tokens). Keep `include_high=False`.
4. **Two Bug Classes Dominate Repairable Failures (Both Yield High-Signal DPO Pairs):**
   - `scalac 3.4.2` compile errors (`26` DPO pairs in dry run): Scala 2 `do { ... } while (...)` removal, strict type mismatches (`Long` vs `Int`, immutable/mutable collection methods), and `scala.io.StdIn` hallucinations.
   - `FastScanner` `TLE` infinite loops (`19` DPO pairs in dry run): Missing `ptr += 1` inside custom byte readers (`87.5%` of initial `TLE`s).
   - **Important:** Always run **1 `scalac` + `TLE` repair pass after `python_bridge`** as well (that is what rescued `lcb:arc188_d`!).
5. **Use Modal 16-vCPU Container (`modal_grade_scala.py`), NOT Baseten Sandboxes, for Batch Grading:**
   - Baseten Sandboxes hit `HTTP 429 Image storage quota reached: 20834/20480 MiB` and `Sandbox never became ready` timeouts. `modal_grade_scala.py` (`eclipse-temurin:23-jdk` + Python 3.12 + Scala `3.4.2` on 16 vCPUs) grades 400 Scala rollouts in ~2.5 min for ~$0.08 with zero quota friction.
6. **SSE Streaming + `modal run --detach` Are Mandatory Infra Guards:**
   - `baseten_teacher_ref.py` already uses `"stream": true` + `"stream_options": {"include_usage": true}` + 4-attempt transient retry.
   - Update `run_scala_datagen.sh`'s `run_modal_stage` to pass `--detach` to `modal run` and fallback to `modal volume get token-diet "scala_diet/${RUN_TAG}-${stage}/generations.jsonl" "$out_jsonl" --force` if the MacBook lid closes during a 20-minute GPU batch.
7. **Upgrade `curate_datasets.py` Line 77 Before Final Curation So Clean Bridged Hard Problems Enter SFT Too:**
   - Currently `curate_datasets.py` line 77 (`if best["stage_kind"] != "python_bridge":`) holds direct `python_bridge` passes out of `sft_curated.jsonl` (`47` solved → `42` SFT rows), because their generation prompt contained a Python reference snippet.
   - However, `build_next_prompts.py` explicitly instructs `gpt-oss-20b`: *"Reason about the problem directly as a standalone Scala 3 solution without mentioning the reference snippet."*
   - **Fix before full curation:** Check `best["harmony_analysis"]` and `best["harmony_final"]` with a strict case-insensitive leakage regex (`\b(python|reference\s+algorithm|reference\s+snippet|provided\s+(code|solution|reference)|translat(e|ing))\b`).
     - If **zero leakage match**: emit as a full `analysis + final` SFT row against the clean standalone `prob["user_prompt"]`!
     - If **any leakage match in `analysis`**: still include the hard problem in SFT with `"mask_analysis_in_sft": true` (training completion-only on `<|start|>assistant<|channel|>final<|message|>...<|return|>` so we never drop the hardest 10–15% of solved algorithms from SFT, per *OpenCodeReasoning* COLM 2025!).

---

## 6. Dataset Curation Plan & Exact File Schemas

### 6.1 Scaling From 50 Dry-Run Problems to the Full `1,200`-Problem Pool
Extrapolating directly from our measured 50-problem dry run (`94.0%` solve rate):

| Pipeline Stage on `1,200` Pool | Jobs / Queries | Est. Yield (`1,200` Pool) | Est. Cost |
|---|---:|---:|---:|
| **1. Initial `n=8` (`5 low + 3 medium`)** | `9,600` rollouts + `scalac` grade | ~`885 / 1,200` (`~74%`) solved | ~$7.50 Modal GPU + ~$1.20 CPU |
| **2. 1-Pass `scalac` + `TLE` Repair** | ~`1,500` repair rollouts + grade | +`~45` solved (`~930 / 1,200`) + ~`1,000` repair DPO pairs | ~$1.80 Modal GPU + ~$0.35 CPU |
| **3. Teacher Python Fetch + Sandbox Verify** *(only on ~`210` unsolved non-TACO problems; ~`60` unsolved TACO already have Python refs)* | ~`210` `GLM-5.4` (`high`) + ~`35` `DeepSeek-V4-Pro` (64k) + `modal_grade_scala.py --mode refs` | ~`185 / 210` (`~88%`) container-verified Python 3 refs | ~$8–$13 Baseten credits + ~$0.15 Modal CPU |
| **4. Python → Scala 3 Bridge (`n=3`) + 1-Pass Bridge Repair** | ~`735` bridge + ~`200` bridge-repair rollouts + grade | +`~195` solved → **~`1,125 / 1,200` (`~93.8%`) solved!** | ~$2.20 Modal GPU + ~$0.30 CPU |
| **5. Math Token Diet Replay Generation (`Checkpoint 250`)** | `350` prompts × `n=4` (`low`, temp `0.8`) from `train-2600.jsonl`, graded by `Math-Verify 0.9.0` | **~`280` verified concise Math SFT rows** (`~20%` of SFT mix) + **~`250` Math Token-Diet DPO pairs** | ~$0.75 Modal GPU |
| **Total Projected Yield & Cost** | — | **~`1,380` SFT rows** (`~1,100` Scala + `~280` Math), **~`2,850` DPO pairs**, **~`1,250` RL prompts** (`~800` Scala + `~450` Math) | **~$14.25 Modal** + **~$8–$13 Baseten** |

### 6.2 How Math Replay Data Is Built (`~20%` Mix in SFT, `~10–15%` in DPO, `~35–40%` in GRPO)
Why we cannot use `train-2600.jsonl` *directly* for SFT: `train-2600.jsonl` only contains `{"prompt": ..., "solution": "<ground_truth_final_answer>"}`—it does **not** contain `gpt-oss-20b` Harmony reasoning traces!
- To preserve `Checkpoint 250`'s `-22.1%` Math Token Diet behavior during Stage 1 SFT and Stage 2 DPO:
  1. Sample `350–400` stratified math prompts from `token-diet/submission-draft/dataset/train-2600.jsonl` (`n=4` completions per prompt at `reasoning_effort="low"`, `temperature=0.8`, `max_tokens=4096`) using **`Checkpoint 250` folded into `unsloth/gpt-oss-20b-BF16`** on Modal (`1× RTX-PRO-6000`, ~3 minutes, ~$0.40).
  2. Grade all completions locally (`$0`) with `Math-Verify 0.9.0` (exact same grader as `halo/rewards/graders/token_diet.py`).
  3. **For Stage 1 SFT (`~280` rows, ~20% of total SFT):** Pick 1 verified correct completion per solved math prompt (sampling uniformly from passing completions ≤ `1,100` tokens so length stays concise and natural) and format with the **exact same Harmony `messages` schema** as `sft_curated.jsonl` (`domain: "math"`).
  4. **For Stage 2 DPO (`~200–250` pairs, ~10% of total DPO):** From prompts with ≥2 passing completions differing by ≥`1.4×` in length (or 1 passing + 1 failing completion), emit `token_diet_short_vs_long` and `math_logic_vs_pass` pairs so Stage 2 never drifts on math conciseness.
  5. **For Stage 3 Online GRPO:** Mix ~`550` mid-difficulty Scala 3 prompts from `rl_pool.jsonl` with ~`350` Math prompts directly from `train-2600.jsonl` (`domain: "scala3"` vs `domain: "math"`).

### 6.3 Exact JSONL Dataset Schemas

#### A. `sft_curated.jsonl` (Unified Stage 1 SFT Schema — Both Scala 3 & Math Replay)
Every row uses OpenAI/Halo's `messages` list where the assistant turn carries `"thinking"` (`<|channel|>analysis<|message|>`) and `"content"` (`<|channel|>final<|message|>`):
```json
{
  "row_id": "sft:dc_taco:20",
  "domain": "scala3",
  "problem_id": "dc_taco:20",
  "source_attempt_id": "dc_taco:20__init_7_medium",
  "acquisition_mode": "direct_draft",
  "reasoning_effort": "medium",
  "mask_analysis_in_sft": false,
  "messages": [
    {"role": "system", "content": "...Harmony system header with Reasoning: medium..."},
    {"role": "user", "content": "### Question:\n...\n### Format:\nRead from standard input... ```scala ..."},
    {
      "role": "assistant",
      "thinking": "We need to compute ... Let's check time complexity O(N log N) in Scala 3...",
      "content": "```scala\nimport java.io.BufferedInputStream\n\nobject Main {\n  def main(args: Array[String]): Unit = {\n    ...\n  }\n}\n```"
    }
  ],
  "analysis_tokens": 624,
  "final_tokens": 677,
  "total_tokens": 1311,
  "problem_pass_at_8": 1
}
```
*(Note: When converting to Halo's `scripts/training/sft.py` input, double-check whether `gpt-oss-harmony.jinja` expects `"reasoning_content"` or `"thinking"` on the assistant dict—inspect `halo-private/jinja-templates/gpt-oss/gpt-oss-harmony.jinja` before tokenizing and assert in a unit test that the rendered token IDs contain `<|start|>assistant<|channel|>analysis<|message|>...<|end|><|start|>assistant<|channel|>final<|message|>...<|return|>`!)*

#### B. `dpo_pairs.jsonl` (Stage 2 Offline `Target-RPO` / Masked Preference Schema)
Contains **5 distinct contrastive pair types** (capped at ≤3 pairs per problem so no single problem dominates):
1. **`compile_repair`** (`26` in dry run): `rejected` = `gpt-oss-20b` draft that failed `scalac 3.4.2`; `chosen` = `gpt-oss-20b`'s own repaired draft that compiled and passed 100% of hidden tests (`mask_analysis_in_dpo: true`).
2. **`tle_loop_repair`** (`19` in dry run): `rejected` = `gpt-oss-20b` draft that compiled cleanly but froze in an infinite loop (`TLE 15s`, e.g. `FastScanner` missing `ptr += 1`); `chosen` = `gpt-oss-20b`'s repaired 100%-passing draft (`mask_analysis_in_dpo: true`).
3. **`natural_compile_vs_pass`** (`18` in dry run): `rejected` = natural initial `compile_error` draft; `chosen` = natural (or bridged) passing draft on the same prompt (`mask_analysis_in_dpo: chosen_is_bridge`).
4. **`logic_vs_pass`** (`16` in dry run): `rejected` = compiling draft that failed hidden tests (`wrong_answer` / `runtime_error`); `chosen` = 100%-passing draft (`mask_analysis_in_dpo: chosen_is_bridge`).
5. **`token_diet_short_vs_long`** (`33` in dry run): `rejected` = longest 100%-passing draft (`≥ max(600, 1.5 × shortest)`); `chosen` = shortest 100%-passing draft on the exact same problem (`mask_analysis_in_dpo: false` — **here we explicitly train on `analysis` to compress verbose CoT!**).

```json
{
  "pair_id": "dpo:lcb:arc188_d:compile_repair:0",
  "problem_id": "lcb:arc188_d",
  "pair_type": "compile_repair",
  "chosen_is_bridge": true,
  "mask_analysis_in_dpo": true,
  "primary_error_code": "SYNTAX_DO_WHILE",
  "error_category": "scala2_syntax",
  "reasoning_effort": "medium",
  "prompt_messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."}
  ],
  "chosen_attempt_id": "lcb:arc188_d__brep3_1_medium",
  "chosen_analysis": "",
  "chosen_final": "```scala\n...\n```",
  "chosen_tokens": 3806,
  "rejected_attempt_id": "lcb:arc188_d__bridge_1_medium",
  "rejected_analysis": "",
  "rejected_final": "```scala\n... do { ... } while (...) ...\n```",
  "rejected_tokens": 3410,
  "changed_code_line_spans": [
    {"op": "replace", "rejected_lines": [84, 92], "chosen_lines": [84, 93]}
  ]
}
```

#### C. `rl_pool.jsonl` (Stage 3 Online Mixed-Domain GRPO Schema)
Filtered strictly to **non-trivial, learnable problems** (`1 <= base_pass_at_8 <= 6`, OR `base_pass_at_8 == 0` where repair/bridge later proved solvability—excluding trivial `7/8` and `8/8` problems that produce degenerate zero-variance GRPO groups!):
```json
{
  "problem_id": "lcb:abc374_g",
  "domain": "scala3",
  "prompt": "### Question:\n...\n### Format:\nRead from standard input...",
  "answer": "{\"tests\": [{\"input\": \"...\", \"output\": \"...\"}], \"checker\": null, \"time_limit\": 15.0}",
  "base_pass_at_8": 0
}
```
*(Math replay rows in the combined Stage 3 RL file carry `"domain": "math"` and `"answer": "<ground_truth_math_solution>"`, allowing a single unified multi-domain Halo reward dispatcher to route `"math"` rows to `Math-Verify 0.9.0` and `"scala3"` rows to the `scalac 3.4.2` container pool!)*

---

## 7. Deep Dive: How SFT, Offline `Target-RPO` DPO, and Online GRPO Differ & Work Together

### 7.1 Side-by-Side Comparison: Why All 3 Stages Are Needed (and Why Any Single Stage Fails)

| Dimension | Stage 1: Supervised Fine-Tuning (SFT) | Stage 2: Offline `Target-RPO` / Masked DPO | Stage 3: Online Mixed-Domain GRPO |
|---|---|---|---|
| **Data Regime** | **Off-policy, positive-only** `(x, y^+)` verified traces (~`1,380` rows: 80% Scala 3 + 20% Math replay). | **Off-policy, paired contrastive** `(x, y_chosen, y_rejected)` (~`2,850` pairs across 5 error/length types). | **On-policy, live sampling** `G=8` completions per prompt from the *current* policy + live `scalac`/test & `Math-Verify` execution (~`900` mid-difficulty prompts). |
| **Mathematical Objective** | Token-level cross-entropy: $\mathcal{L}_{\text{SFT}} = -\sum_{t \in \mathcal{M}} \log \pi_\theta(y^+_t \mid x, y^+_{<t})$ | Masked preference + RPO anchor: $\mathcal{L}_{\text{TRPO}} = -\log \sigma\!\left(\beta \Delta_{\text{chosen}} - \beta \Delta^{\text{LCS-masked}}_{\text{rejected}}\right) + \alpha \mathcal{L}_{\text{NLL}}(y_{\text{chosen}})$ where $\Delta = \log \frac{\pi_\theta}{\pi_{\text{SFT}}}$. | Clipped importance-sampled group-relative policy gradient (`DAPO` loss, $\beta_{\text{KL}}=0$, vLLM IS band $[0.95, 1.05]$): pushes up rollouts with $R_i > \bar{R}_{\text{group}}$ and pushes down $R_i < \bar{R}_{\text{group}}$. |
| **What Signal It Gives the Weights** | *"Increase probability of valid Scala 3 syntax, `FastScanner` I/O templates, and clean algorithmic plans."* | *"Specifically suppress the exact tokens where `gpt-oss-20b` omits `ptr += 1`, writes Scala 2 `do...while`, mismatches types, or rambles 3× too long—without hurting shared valid tokens."* | *"Explore under your own updated distribution at `temperature=1.0`; discover which reasoning habits actually compile, pass all 20 hidden tests, and finish concisely."* |
| **Why It Cannot Stand Alone** | Positive-only MLE puts **zero explicit negative gradient** on `gpt-oss-20b`'s high-prior Scala 2 habits (`do...while`, `buffer(ptr)` without `ptr += 1`), and `SFT-Shortest` fails to control length (*ICML 2025*, *QFFT*). | Offline pairs come from the *pre-DPO* model; without an SFT warm-up (`pi_SFT`), hard Scala 3 idioms have low base probability, and pure offline DPO can shift probability mass onto unseen out-of-distribution errors. | Starting online RL directly from base `gpt-oss-20b` wastes massive GPU rollout budget on 24.4% `scalac` compile errors and `0/8` hard misses (zero gradient when all 8 rollouts fail!). Stages 1+2 "left-shift" syntax & bugs first so RL rollouts straddle the `1/8..6/8` learning zone (*Selective Left-Shift*). |

---

### 7.2 Five Critical `gpt-oss-20b` + Halo Invariants (MUST Hold Across All 3 Stages!)

Violating **any** of these 5 rules silently breaks `gpt-oss-20b` in Halo (verified directly in `halo-private/agent-docs/models/gpt-oss.md` and our literature review):

1. **Precision: BF16 LoRA Only (Never 4-bit QLoRA, Never Naive PTQ to MXFP4):**
   - Always load `unsloth/gpt-oss-20b-BF16` (`dtype: bfloat16`, `bf16: true`). Unsloth and LMSYS/NVIDIA both show 4-bit QLoRA degrades MoE routing and naive post-training quantization of BF16-tuned `gpt-oss-20b` back to MXFP4 collapses accuracy by 10–39 pp. Moreover, Halo's vLLM RL weight-sync (`Stage 3`) **refuses** quantized servers because synced expert tensors are BF16 (`agent-docs/models/gpt-oss.md` line 86).
2. **Attention Sinks: Pin `reset_sinks: false` in Stage 1, Stage 2, AND Stage 3!**
   - `gpt-oss-20b` has learnable per-head attention sink scalars. vLLM serves with **live pretrained sinks** (`served sinks-off, the pretrained model degenerates to repetitive garbage`), and Halo's RL preflight **refuses** any checkpoint whose sinks were reset (`reset_sinks: true`).
   - **Trap:** Halo's `sft.py` and `dpo.py` default `reset_sinks` to `true` if omitted, and *"a continuation run keeps the sink policy of the export it starts from, so a multi-stage fine-tune must agree on `reset_sinks` across stages"* (`agent-docs/models/gpt-oss.md` line 78).
   - **Mandatory setting in ALL THREE stages:**
     ```yaml
     reset_sinks: false
     # On Hopper (H100 / H200): use `flex_attention` or `eager` (FA2/SDPA drop live sinks and are refused!)
     # On Blackwell (B200 / RTX-PRO-6000): `flash_attention_4` carries live sinks natively.
     ```
3. **LoRA Targets & Frozen Router (`moe_balancing: none`, `router_aux_loss_coef: 0.001`):**
   - `91.4%` (`19.12B / 20.91B`) of `gpt-oss-20b`'s parameters live inside its 32 MoE experts (`gate_up_proj`, `down_proj`). Standard HF PEFT `all-linear` skips them because they are fused 3D tensors, **but Halo natively supports grouped-expert LoRA** via `split_expert_lora_targets` (`examples/grpo/environmental/gptoss/vllm/gptoss-20b-code-contests-lora-ep1.yaml` lines 23–38)!
   - **Trap:** Every released `gpt-oss-20b` `config.json` ships `router_aux_loss_coef: 0.9` (instead of `0.001`), which dominates SFT and TRL DPO loss if `aux_loss` is active!
   - **Mandatory LoRA & router config across Stages 1–3:**
     ```yaml
     use_peft: true
     lora_r: 32                         # (or r=16..32; keep identical across SFT -> DPO -> GRPO adapter handoff!)
     lora_alpha: 64
     lora_dropout: 0.0
     lora_target_modules:
       - q_proj
       - k_proj
       - v_proj
       - o_proj
       - gate_up_proj
       - down_proj
     # Router stays strictly FROZEN (prevents SafeMoE -7.9 pp MMLU router drift & trainer<->vLLM routing divergence):
     moe_balancing: none
     model_init_kwargs:
       router_aux_loss_coef: 0.001
     ```
4. **Harmony Chat Template & Completion Masking (`gpt-oss-harmony.jinja` + `packing: false`):**
   - **Trap:** Halo's default SFT example (`gptoss-20b-multinode-ep.yaml`) uses `gpt-oss-multiturn.jinja` + `assistant_message_template: <|start|>assistant<|channel|>final<|message|>`, which **erases the `analysis` CoT channel and writes an empty `analysis` block** (`agent-docs/models/gpt-oss.md` lines 96–101)!
   - **Mandatory setting:** Use `chat_template: jinja-templates/gpt-oss/gpt-oss-harmony.jinja` with `force_chat_template: true` (identical to vLLM serving in Stage 3!), `packing: false` (`select_data_collator` refuses `packing: true` under `flex_attention`/`eager`, and un-packed rows preserve clean `<|return|>` EOS learning at token ID `200002`), and:
     - For full CoT+Code rows (`mask_analysis_in_sft == false`): `assistant_message_template: <|start|>assistant` (trains `<|channel|>analysis<|message|>...<|end|><|start|>assistant<|channel|>final<|message|>...<|return|>`).
     - For code-only masked rows (`mask_analysis_in_sft == true`): set labels `= -100` on all tokens prior to `<|start|>assistant<|channel|>final<|message|>` so gradients update only the verified Scala 3 `final` block + `<|return|>`.
5. **Single Unified Adapter Handoff (Avoid Sequential LoRA "Intruder Dimensions"):**
   - Rather than merging LoRA into base weights and initializing a *brand-new* LoRA at each stage (which *Shuttleworth et al.* `2410.21228` show accumulates orthogonal intruder dimensions and increases forgetting), **keep updating the same rank-32 LoRA adapter parameters** across Stage 1 → Stage 2 → Stage 3 (resetting optimizer, LR scheduler, and step counter between stages, and saving immutable snapshots `ckpt-stage1-sft`, `ckpt-stage2-dpo`, `ckpt-stage3-grpo` for independent 3-seed evaluation!).
   - *Important Stage 2 detail:* In standard PEFT DPO, disabling the LoRA adapter gives $\pi_{\text{base}}$, whereas after Stage 1 SFT the implicit reference model **must be $\pi_{\text{SFT}}$ (not $\pi_{\text{base}}$)**! Therefore, before starting Stage 2 DPO, **either precompute reference log-probs under $\pi_{\text{SFT}}$ (`precompute_ref_log_probs: true`)** with the Stage-1 LoRA enabled, **or** fold `ckpt-stage1-sft` cleanly into a Stage-1 BF16 base checkpoint (`merge_expert_lora_on_save: true` / `merge_peft_adapters.py`) on the Modal volume and attach a fresh rank-16/32 LoRA for Stages 2→3. Precomputing `ref_log_probs` under `ckpt-stage1-sft` while continuing the *same* LoRA adapter avoids both intruder dimensions and extra 40 GB disk copies!

---

### 7.3 Stage 1 Exact Recipe: BF16 LoRA SFT with 20% Math Replay

- **Dataset (~`1,380` rows total, shuffled with `seed=42`):**
  - **~80% Scala 3 (`~1,100` rows from `sft_curated.jsonl`):**
    - Mix of `low` (~65%) and `medium` (~35%) reasoning efforts (preserves effort conditioning and avoids the `SFT-Shortest` failure mode).
    - Optional formatting pass: normalize `extracted_scala_code` with `scalafmt` (consistent 2-space indentation, braceful Scala 3 style matching `object Main { def main(args: Array[String]): Unit = ... }`) only if re-verified to compile cleanly, avoiding BPE `TokDrift`.
    - Clean `direct_draft` and leakage-free `python_bridge` rows train on `analysis + final`; any `compiler_repair` single-turn conversion or leaked-analysis `python_bridge` row sets `labels = -100` through `<|channel|>final<|message|>`.
  - **~20% Math Token Diet Replay (`~280` rows from `Checkpoint 250` on `train-2600.jsonl`):**
    - Verified by `Math-Verify 0.9.0`, `reasoning_effort: low`, concise reasoning + `\boxed{...}` final answer, trained on `analysis + final`.
- **Hyperparameters & Compute:**
  - Hardware: `1× H100 80GB` or `1× RTX-PRO-6000 96GB` (or `2× H100` DP=2, `expert_parallel_size: 1`) on Modal (`MODAL_PROFILE=anubrat23`).
  - Epochs: **`1.0` epoch** (~`86` optimizer steps at global batch size `16` = `per_device_train_batch_size: 1 × grad_accum: 16`). *Do not run 3+ epochs—over-training synthetic SFT degrades capable coders (`XL-CoGen`, `No Silver Bullet`).*
  - Learning rate: `2.0e-5` (LoRA) with `cosine` decay, `warmup_steps: 10`, `max_grad_norm: 1.0`, `weight_decay: 0.01`, `max_length: 8192`, `packing: false`.
  - Wall time & cost: **~15–20 minutes (~$1.30–$2.50 on Modal)**.
- **Gate Check After Stage 1:**
  - Run 1-seed (`101`) sanity eval on Multi-LCB Scala `131` (`low` & `high`) + SmallMath `100`-question subset (`or` `dev-100.jsonl`) before Stage 2. Verify `scalac` compile errors drop from `32/131` (`24.4%`) and Math accuracy holds within ±2 pp.

---

### 7.4 Stage 2 Exact Recipe: Offline Error-Focused `Target-RPO` (LCS-Masked DPO + SFT Anchor)

- **Why Vanilla DPO Fails Here (Crucial Implementation Detail):**
  - In a `compile_repair` or `tle_loop_repair` pair `(y_chosen, y_rejected)`, ~85–98% of the Scala tokens are **identical valid code** (e.g., only `ptr += 1` or `while (...)` changed!). Standard DPO sums $\log \pi_\theta(y_{\text{rej}, t}) - \log \pi_{\text{ref}}(y_{\text{rej}, t})$ across **all** tokens of `y_rejected`, actively penalizing valid Scala 3 boilerplate and causing likelihood displacement that **lowers** Pass@1 (*Target-DPO*, EMNLP 2025).
- **How `Target-RPO` Fixes It (3 Simple Rules in the Collator / Loss):**
  1. **Token-Level LCS Mask on `y_rejected` for Code-Error Pairs (`compile_repair`, `tle_loop_repair`, `natural_compile_vs_pass`, `logic_vs_pass`):**
     - Tokenize `y_chosen` and `y_rejected` completion spans. Run `difflib.SequenceMatcher(None, chosen_tok_ids, rejected_tok_ids)` over the `final` code tokens.
     - For every `"equal"` opcode block (tokens shared identically between `chosen` and `rejected`), set `rejected_loss_mask[t] = 0`! Only the **divergent/buggy tokens** in `y_rejected` receive negative preference weight (`rejected_loss_mask[t] = 1`), while `chosen` keeps full mask over the target channel (or symmetric diff mask + full NLL anchor).
  2. **Channel Masking (`mask_analysis_in_dpo == true`):**
     - Whenever `mask_analysis_in_dpo` is `true` (`compile_repair`, `tle_loop_repair`, or `chosen_is_bridge`), set both `chosen_loss_mask` and `rejected_loss_mask` to `0` on all `<|channel|>analysis<|message|>...<|end|>` tokens so preference gradients act strictly on `<|channel|>final<|message|>...<|return|>`.
     - Conversely, for **`token_diet_short_vs_long`** pairs (`mask_analysis_in_dpo == false`), keep **full masks (`1`) across both `analysis` and `final`** on `chosen` and `rejected`—this directly penalizes meandering 4,000-token reasoning chains in favor of crisp 700-token chains that pass the exact same 20 tests!
  3. **RPO Positive Anchor Term (`alpha = 0.25`):**
     - Add $\alpha \cdot \mathcal{L}_{\text{NLL}}(y_{\text{chosen}})$ (`rpo_alpha: 0.25` in TRL `DPOConfig`, or explicit cross-entropy term in Halo's `scripts/training/preference/dpo.py`) with `beta = 0.1`. This guarantees $\log \pi_\theta(y_{\text{chosen}})$ increases rather than merely pushing $\log \pi_\theta(y_{\text{rejected}})$ down.
- **Dataset & Curriculum (~`2,850` pairs: ~90% Scala 5-type mix + ~10% Math Token-Diet/correctness replay pairs):**
  - Order Scala error pairs High-to-Low (`H2L`, per *AP2O-Coder*) by error category frequency (`type_mismatch` / `FastScanner TLE` / `scala2_syntax` → rarer errors), interleaved uniformly with `token_diet_short_vs_long` and Math replay pairs.
- **Hyperparameters & Compute:**
  - Start from `ckpt-stage1-sft` (`precompute_ref_log_probs: true` computed once at Stage 2 start under `ckpt-stage1-sft`).
  - `1.0` epoch (~`178` steps at global batch size `16`), `learning_rate: 5.0e-6` (LoRA), `beta: 0.1`, `rpo_alpha: 0.25`, `lr_scheduler_type: cosine`, `warmup_steps: 18`, `max_length: 8192`, `reset_sinks: false`, `moe_balancing: none`.
  - Wall time & cost: **~25–35 minutes on `1×–2× H100 / RTX-PRO-6000` (~$2.50–$4.50 on Modal)**.
- **Gate Check After Stage 2:**
  - Run **3-seed (`101, 202, 303`) evaluation** on Multi-LCB Scala `131` (`low` & `high`) + SmallMath seed-101 check. In many `<$100` regimes, Stage 1 + Stage 2 alone delivers **+8 to +15 pp** Scala Pass@1 and cuts compile errors below 10% while already shrinking token usage!

---

### 7.5 Stage 3 Exact Recipe: Online Mixed-Domain LoRA-GRPO (Scala 3 Sandbox + Math `token_diet`)

- **Purpose of Stage 3:** Closes the off-policy→on-policy gap and enforces the **Token Diet** under live sampling (`temperature=1.0, top_p=1.0`), teaching the model to finish reasoning within budget at **both** `low` and `medium`/`high` without truncating.
- **Dataset (~`900` prompts, sampled in mixed batches):**
  - **~`550` mid-difficulty Scala 3 prompts** from `rl_pool.jsonl` (`1 <= base_pass_at_8 <= 6` + rescued `0/8` problems where Stages 1+2 now achieve `>0` pass rate).
  - **~`350` Math prompts** from `competition/token_diet/train-2600.jsonl` (exact same distribution that produced `Checkpoint 250`).
- **Unified Multi-Domain Reward Function (`scala_and_math_token_diet`):**
  - Dispatches on `row["domain"]`:
    - **`domain == "math"`:** Exact existing `halo/rewards/graders/token_diet.py` formula:
      $$R_{\text{math}}(y) = \begin{cases} 0.9 + 0.1 \cdot \max\!\left(0,\, 1 - \frac{|y|_{\text{tok}}}{1896}\right) & \text{if Math-Verify passes} \\ 0.0 & \text{otherwise} \end{cases}$$
    - **`domain == "scala3"`:** Compiles with `scalac 3.4.2` and executes against all hidden `stdin`/`stdout` tests in `answer["tests"]` (via a warm local/worker `scalac` compile+run pool inside the Modal container or sidecar CPU worker pool—**never** award partial `K/N` test credit, which *DeepCoder* showed induces edge-case reward hacking, and **never** award positive reward for compile-only stubs!):
      $$R_{\text{scala}}(y) = \begin{cases} 0.9 + 0.1 \cdot \max\!\left(0,\, 1 - \frac{|y|_{\text{tok}}}{2800}\right) & \text{if compiles AND passes } 100\% \text{ of tests} \\ -0.05 & \text{if compiles cleanly, no TLE, but fails a test (`wrong_answer`)} \\ -0.15 & \text{if `tle` or `runtime_error`} \\ -0.25 & \text{if `compile_error`, `no_code`, or truncated} \end{cases}$$
      *(Why small negative tiers `-0.25 / -0.15 / -0.05` vs `+0.9..+1.0` work in GRPO: On hard problems where 0/8 pass, if 5 rollouts hit `compile_error` (`-0.25`) and 3 compile cleanly (`-0.05`), GRPO still gets a clean gradient pushing away from `scalac` errors and `FastScanner` `TLE`s without ever rewarding an empty compiling stub above a real attempt, while any `1/8` passing rollout at `+0.95` dominates the group advantage!)*
- **Halo Trainer Settings (Matching `competition/token_diet/grpo-full.yaml` + `gptoss-20b-code-contests-lora-ep1.yaml`):**
  - Start from `ckpt-stage2-dpo` adapter weights (verify rollout vLLM server and trainer log-probs match on step 0 before updating!).
  - `loss_type: dapo`, `beta: 0.0` (KL-free with `vllm_importance_sampling_correction: true`), `epsilon: 0.2`, `num_generations: 8`, `scale_rewards: batch`, `drop_degenerate_groups: true`, `balance_token_mass: true`, `use_chunked_grpo_logprobs: true`, `moe_balancing: none`, `reset_sinks: false`.
  - Effort conditioning: Mix `reasoning_effort` per prompt group (`70% low` with `max_completion_length: 6144`, `30% medium/high` with `max_completion_length: 10240`) so the model learns to **close `analysis` and emit Scala 3 code well before truncation** across effort levels!
  - `learning_rate: 5.0e-6` (half of from-scratch math GRPO LR `1e-5` to protect Stage 1+2 knowledge), `max_steps: 150–200` (`save_steps: 25`), `2× H100 80GB` on Modal (~2.0–2.5 hours, **~$18–$24**).
- **Mandatory Development Accuracy Guard (Every 25–50 Steps):**
  - Evaluate checkpoints `25, 50, 75, 100, 125, 150` on:
    1. A **50-problem held-out Scala dev slice** (carved from `problems_pool.jsonl` before Stage 1 training—**never** touch the 131 Multi-LCB Scala test tasks for checkpoint selection!).
    2. The **100-question Math `dev-100.jsonl` probe** (abort and roll back if Math probe drops ≥4 pp below `Checkpoint 250`'s `74%` twice in succession, mirroring our proven Math accuracy guard!).

---

## 8. Actionable Step-by-Step Execution Checklist for the Incoming Agent

### Step 0: Pre-Flight Sanity Check (`$0`, 30 seconds)
```bash
git -C ~/Desktop/seed/halo-private status --short --branch
MODAL_PROFILE=anubrat23 uvx --from modal modal container list
baseten sandbox list -o json
df -h ~/Desktop/seed
```
Confirm `halo-private` is on branch `work`, `competition/token_diet/` is untouched, `0` Modal containers and `0` Baseten sandboxes are active, and free local disk is ~45+ GiB.

### Step 1: Apply 4 Dry-Run Upgrades to `token_diet_scala_sft/` (`$0`, ~15 minutes)
1. **Carve a 50-problem Scala Dev Guard Split (`is_dev_50`):** Reserve the 50 `is_dryrun_50` problems (or 50 stratified non-dryrun problems) in `problems_pool.jsonl` as the **Scala development checkpoint-selection guard** (`1,150` train + `50` dev; `131` Multi-LCB remains pure held-out test!).
2. **Update `run_scala_datagen.sh`:**
   - Use `modal run --detach` inside `run_modal_stage` with automatic `modal volume get token-diet "scala_diet/${RUN_TAG}-${stage}/generations.jsonl" "$out_jsonl" --force` fallback on local sleep disconnect, followed by `modal app stop`.
   - Set **two-tier Baseten teacher order** on post-repair `0/8` misses lacking `reference_solution`:
     1. Primary: `zai-org/GLM-5.4` (`--reasoning-effort high --max-tokens 131072 --workers 6`) → verify via `modal_grade_scala.py --mode refs`.
     2. Secondary fallback (only on unverified remainder): `deepseek-ai/DeepSeek-V4-Pro-0813` (`--max-tokens 65536 --workers 6`) → verify via `modal_grade_scala.py --mode refs`.
   - Add **1-pass `scalac` + `TLE` repair after `python_bridge`** (identical to `run_teacher_remaining3.sh` Phase C.2).
3. **Update `curate_datasets.py`:**
   - Allow `python_bridge` passing solutions into `sft_curated.jsonl`: set `mask_analysis_in_sft: false` when `harmony_analysis` passes the no-reference-leakage regex check, and `mask_analysis_in_sft: true` (train on `final` only) otherwise.
4. **Verify template rendering (`$0` unit test):** Load `o200k_harmony` tokenizer + `halo-private/jinja-templates/gpt-oss/gpt-oss-harmony.jinja` and assert token-for-token rendering and completion-mask alignment on 1 full SFT row, 1 `mask_analysis_in_sft` row, and 1 `Target-RPO` LCS-masked pair.

### Step 2: Run Full `1,200`-Problem Scala Data Gen + Math Replay Gen (~$14 Modal + ~$8–$13 Baseten)
- Confirm estimated spend with the user, then launch `run_scala_datagen.sh --full` as a single background bash task (zero LLM polling).
- Run a small Modal vLLM job sampling `Checkpoint 250` on `350–400` prompts from `token-diet/submission-draft/dataset/train-2600.jsonl`, grade with `Math-Verify 0.9.0`, and merge the ~20% Math replay rows into `sft_mixed_train.jsonl` and ~10% Math pairs into `dpo_mixed_train.jsonl`.
- Verify `0` Modal containers and `0` Baseten sandboxes immediately upon completion.

### Step 3: Stage 1 (BF16 LoRA SFT) → Stage 2 (`Target-RPO` DPO) → Stage 3 (Online Mixed GRPO)
- Build Modal launchers under `halo-private/competition/token_diet_scala_sft/train/` keeping all checkpoints on the `token-diet` Modal volume (`/vol/runs/scala-diet-...`).
- **Evaluate every stage snapshot (`ckpt-stage1-sft`, `ckpt-stage2-dpo`, `ckpt-stage3-grpo`) rigorously:**
  1. **Multi-LCB Scala `131` (`3` paired seeds `101, 202, 303` at `low`, plus `1–3` seeds at `high`)** via `halo-private/competition/token_diet_scala/modal_eval_scala.py` + `report_scala.py`:
     - Track `Pass@1`, `Pass@1` within `1,027`-token budget, `First-Try Compile Rate`, `Truncation Rate`, `Mean Total Tokens`, and `Tokens per Passing Solution` with 95% paired bootstrap CIs against Base (`34.35%` `low` / `38.93%` `high`).
  2. **SmallMath `600` (`3` paired seeds `101, 202, 303` at `low`)** via `halo-private/competition/token_diet/score_model.py` + `smallmath_report.py`:
     - Confirm we retain `Checkpoint 250`'s `~47.1%` accuracy, `~647` mean tokens (`-22%` vs base), and `~750/1800` within-913-token score.
- Verify `0` active Modal containers and `0` active Baseten sandboxes after every training and evaluation run.

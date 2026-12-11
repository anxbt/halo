# Walkthrough: Multi-LCB Rust Baseline Evaluation (`gpt-oss-20b` Low vs. High)

## Summary of Work Completed

Built and executed a supervised, **evaluation-only** Multi-LCB Rust baseline for `unsloth/gpt-oss-20b-BF16` (`5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`) comparing **`reasoning_effort="low"`** vs. **`reasoning_effort="high"`** across 2 paired decoding seeds (`101`, `202`) on 100 difficulty-stratified Multi-LCB Rust problems (`val_100`: 32 Easy / 28 Medium / 40 Hard, `2024-02-24`..`2024-10-12`), while sealing the newest 200 problems (`test_200`: `2024-10-13`..`2025-04-06`) untouched.

All math submission files under `halo-private/competition/token_diet/` and Checkpoint 250 were left untouched.

### Files Created / Modified
- [languages.py](file://~/Desktop/seed/halo-private/halo/environments/sandbox/languages.py) — Registered `"rust"` (`rustc --edition=2021 -O`) in Halo's sandbox language registry.
- [prepare_multilcb_rust.py](file://~/Desktop/seed/halo-private/competition/token_diet_rust/prepare_multilcb_rust.py) — Built date-partitioned Multi-LCB Rust splits (`val_100`, `test_200`, `train_pool=311`) with exact Multi-LCB Rust STDIN/STDOUT prompts and SHA-256 receipts ([data_receipt.json](file://~/Desktop/seed/halo-private/competition/token_diet_rust/data/data_receipt.json)).
- [rust_sandbox.py](file://~/Desktop/seed/halo-private/competition/token_diet_rust/rust_sandbox.py) — Implemented Rust code extraction, structured `rustc` borrow-checker error parsing (`E0382`, `E0502`, etc.), `.clone()` / `unsafe` source idiom analysis, `clippy-driver` JSON lint parsing, and Baseten Sandbox lifecycle helpers.
- [modal_eval_rust.py](file://~/Desktop/seed/halo-private/competition/token_diet_rust/modal_eval_rust.py) — Saturated **`1× RTX-PRO-6000` (96 GB)** on Modal (`single_use_containers=True`, hard \$10 cap) running all 400 generations (`1,309,785` tokens) at **100% GPU utilization** and **2,299.5 tok/s** in **742.7s** (**\$0.94** total GPU cost).
- [report_baseline.py](file://~/Desktop/seed/halo-private/competition/token_diet_rust/report_baseline.py) — Zero-disk streaming Baseten microVM grader (handles up to 191 MB AtCoder private test suites cleanly on a single 2-vCPU / 4-GB microVM in **3m 37s** with **0 infra errors** and automatic `delete --yes` teardown).
- [test_rust_eval.py](file://~/Desktop/seed/halo-private/competition/token_diet_rust/test_rust_eval.py) — 5/5 automated unit tests passing (`E0382`/`E0502` borrow-checker parsing, `TLE`, float tolerance, `.clone()`/`unsafe`, `clippy-driver`).

---

## Measured Baseline Results (`val_100`, 2 Seeds = 200 Attempts per Mode)

Full artifacts: [baseline_summary.json](file://~/Desktop/seed/halo-private/competition/token_diet_rust/results/rust-val100-base-20261207-01/baseline_summary.json) · [baseline_pairs.tsv](file://~/Desktop/seed/halo-private/competition/token_diet_rust/results/rust-val100-base-20261207-01/baseline_pairs.tsv) · [run_meta.json](file://~/Desktop/seed/halo-private/competition/token_diet_rust/results/rust-val100-base-20261207-01/run_meta.json)

| Metric (Pooled across Seeds 101 & 202, N = 200) | Base `low` | Base `high` | Paired `high − low` 95% CI |
|---|---:|---:|---:|
| **`Pass@1`** | **62.5%** (125/200) | 47.5% (95/200) | `[-22.5%, -8.5%]` |
| **`Pass@1` within 925-token budget** | **49.0%** (98/200) | 4.5% (9/200) | — |
| **First-Try Compile Rate** | **88.0%** (176/200) | 49.5% (99/200) | `[-47.0%, -31.0%]` |
| **Truncation Rate (hit 8,192 cap)** | **0.0%** (0/200) | **50.0%** (100/200) | — |
| **No-Code Rate** | 7.5% (15/200) | 50.0% (100/200) | — |
| **Borrow-Checker Errors (`E0382`, `E0502`, …)** | **0.0%** (0/200) | **0.0%** (0/200) | `[0.0%, 0.0%]` |
| **Mean Total Generated Tokens** | **841.8** (p95: 2,002) | 5,707.2 (p95: 8,192) | `[+4,381, +5,335]` |
| **Mean Reasoning (`analysis`) Tokens** | **414.7** (p95: 1,455) | 5,539.4 (p95: 8,189) | — |
| **Mean Final (`final`) Tokens** | 417.1 | 161.2 | — |
| **Tokens per Passing Solution (Total)** | **1,346.8** | 12,015.1 | **`low` is 8.92× more efficient** |
| **Reasoning Tokens per Passing Solution** | **663.5** | 11,661.9 | — |
| **`clippy` Warnings / Compiling Solution** | 0.869 | 0.394 | — |
| **`clippy::redundant_clone` / `unsafe` Rate** | 0.0% / 0.0% | 0.0% / 0.0% | — |
| **Sandbox Infra Errors** | **0** | **0** | — |

### Difficulty Breakdown (`Easy` 64 / `Medium` 56 / `Hard` 80 attempts)

| Difficulty | `low` Pass@1 | `low` Compile | `low` Mean Tokens | `high` Pass@1 | `high` Truncated | `high` Mean Tokens |
|---|---:|---:|---:|---:|---:|---:|
| **Easy** | **95.3%** (61/64) | 100.0% | 329.7 | 89.1% (57/64) | 6.3% (4/64) | 2,520.2 |
| **Medium** | **64.3%** (36/56) | 85.7% | 822.7 | 53.6% (30/56) | 42.9% (24/56) | 6,124.0 |
| **Hard** | **35.0%** (28/80) | 80.0% | 1,264.7 | 10.0% (8/80) | **90.0%** (72/80) | 7,965.0 |

### Key Takeaways & Gatekeeper Verdict
- **Phase 0 Gate Verdict: `SKIP_SFT_GO_TO_RL`** (`low` Pass@1 = **62.5%** vs. 15% threshold).
- **Zero borrow-checker weakness:** `gpt-oss-20b` produced **0 borrow-checker errors** across all 400 attempts, compiled **95.1%** of extracted `low` Rust code (176/185), and used `0%` `unsafe` and `0%` redundant clones.
- **Massive overthinking cliff at `high`:** At the 8,192-token cap, `high` truncates on **50% of all problems (90% of Hard)** before writing any code — yet **95 of the 100 `high` completions that finished passed (`95%` conditional pass rate!)**, whereas `low` fails algorithmically on **42/200 (`wrong_answer`)**, especially on Hard (`35%` Pass@1).

---

## Billing & Resource Teardown Verification
- **Modal:** App `ap-GeoEdVp7Ia8nyzfCe7VchO` (`token-diet-rust-eval`) confirmed `state=stopped`, `Tasks=0`, `modal container list` empty (**0 active GPU containers**). Total GPU spend: **~\$0.94**.
- **Baseten:** `baseten sandbox list -o json` confirmed `{"items": []}` (**0 active sandboxes**; all temporary sandboxes deleted with `--yes` and verified empty).

---

# Walkthrough: Multi-LCB Scala `3.4.2` Calibration & Math-to-Scala Transfer (`gpt-oss-20b` Base vs. Checkpoint 250)

## Stage 1 & Stage 2 Summary

Ran both **Stage 1 (Base `unsloth/gpt-oss-20b-BF16`, `scala-131-base-20261207-02`)** and **Stage 2 (Math Token Diet RL LoRA Checkpoint 250 folded into BF16, `scala-131-ckpt250-20261207-01`)** on all **131 official Multi-LCB Scala tasks** (`2025-02-01..2025-04-06`: 82 AtCoder + 49 LeetCode; 31 Easy / 39 Medium / 61 Hard) across `low` and `high` reasoning (`temperature=1.0`, `top_p=1.0`, `max_context=32768`, `max_tokens=28672`, single seed `101`). Graded in 2-vCPU / 4-GB Baseten microVMs running **OpenJDK `23.0.2` + Scala `3.4.2`** with **0 infra errors** across all 524 attempts (`262` Base + `262` Checkpoint 250).

Artifacts:
- Base: [summary.json](file://~/Desktop/seed/halo-private/competition/token_diet_scala/results/scala-131-base-20261207-02/summary.json) · [scala_pairs.tsv](file://~/Desktop/seed/halo-private/competition/token_diet_scala/results/scala-131-base-20261207-02/scala_pairs.tsv)
- Checkpoint 250: [summary.json](file://~/Desktop/seed/halo-private/competition/token_diet_scala/results/scala-131-ckpt250-20261207-01/summary.json) · [scala_pairs.tsv](file://~/Desktop/seed/halo-private/competition/token_diet_scala/results/scala-131-ckpt250-20261207-01/scala_pairs.tsv) · [run_meta.json](file://~/Desktop/seed/halo-private/competition/token_diet_scala/results/scala-131-ckpt250-20261207-01/run_meta.json)

### Calibration & Paired Comparison (Seed `101`, `N = 131` per mode)

*(Published `multi-lcb.github.io` reference: `GPT-OSS-20B (High)` = **35.88%** overall, **25.61%** AtCoder, **53.06%** LeetCode at `temp=1.0, top_p=1.0, n=5`. The unlabeled `GPT-OSS-20B` = **29.16%** used `temp=0.2, top_p=0.95, n=10`, default `medium` effort, so it is not directly comparable.)*

| Metric (`N = 131` per mode) | Base `Low` | Ckpt-250 `Low` | `Low` Δ `[95% CI]` | Base `High` | Ckpt-250 `High` | `High` Δ `[95% CI]` |
|---|---:|---:|---:|---:|---:|---:|
| **`Pass@1` Overall** | **34.35%** (45) | 33.59% (44) | `−0.76 pp [-8.40, +6.87]` | **38.93%** (51) | 36.64% (48) | `−2.29 pp [-7.63, +3.05]` |
| **AtCoder (`82`)** | 31.71% (26) | **32.93%** (27) | `+1.22 pp` | **31.71%** (26) | 30.49% (25) | `−1.22 pp` |
| **LeetCode (`49`)** | **38.78%** (19) | 34.69% (17) | `−4.09 pp` | **51.02%** (25) | 46.94% (23) | `−4.08 pp` |
| **Easy / Med / Hard** | 71.0 / 38.5 / 13.1% | 80.6 / 35.9 / 8.2% | — | 87.1 / 46.2 / 9.8% | 90.3 / 41.0 / 6.6% | — |
| **`Pass@1` ≤ 8,192 tok** | **34.35%** | 33.59% | `−0.76 pp` | 25.19% | **28.24%** | `+3.05 pp` |
| **`Pass@1` ≤ 1,027 tok** | 29.01% (38) | **31.30%** (41) | `+2.29 pp [-3.82, +9.16]` | 3.82% (5) | **6.11%** (8) | `+2.29 pp [-1.53, +6.11]` |
| **First-Try Compile** | 65.65% (86) | **69.47%** (91) | `+3.82 pp [-5.34, +13.0]` | 51.15% (67) | **51.91%** (68) | `+0.76 pp [-4.58, +6.87]` |
| **Compile Errors** | 32 | **24** | `−8` (`syntax 11→8`, `type 15→13`) | **3** | 4 | `+1` |
| **Truncated (28,672 cap)** | 0.0% (0) | 0.0% (0) | `0.0` | 46.56% (61) | **44.27%** (58) | `−2.29 pp` |
| **Mean Total Tokens** | 934.2 | **906.8** | `−27.4 [-149.3, +83.4]` | 18,345.6 | **18,066.9** | `−278.7 [-918.8, +313.2]` |
| **Mean Reasoning Tokens** | 550.3 | **542.6** | `−7.7 [-104.0, +85.9]` | 18,096.8 | **17,524.6** | `−572.1 [-1,321.0, +139.4]` |
| **Tokens / Passing Sol.** | 2,719.4 | **2,699.7** | `−19.7` | **47,123.1** | 49,307.7 | `+2,184.6` |

### Takeaways
1. **No statistically significant accuracy regression (nor transfer gain):** Single-seed uncertainty on 131 problems is ~±8 pp, and **every single paired bootstrap 95% CI spans zero** (`−0.76 pp` at `low`, `−2.29 pp` at `high`). Math Token Diet RL neither broke Scala coding nor transferred a meaningful win.
2. **Overthinking at `high` did NOT transfer-cure from math to Scala:** Truncation moved negligibly from **46.56% → 44.27%** (`−3` problems), mean reasoning tokens shifted `−572` (`[-1,321, +139]`, n.s.), and tokens/passing solution slightly worsened at `high` (`47.1k → 49.3k`) because 3 fewer solutions passed.
3. **Compilation stayed intact / slightly higher (`low` 32 → 24 compile errors; `high` 3 → 4):** The math LoRA preserved Scala 3 syntax/type generation cleanly (`65.65% → 69.47%` compile rate at `low`, within CI).
4. **Stage 2 Spend & Teardown:** Modal `scala-131-ckpt250-20261207-01` cost **\$2.843** (37.6 min on `1× RTX-PRO-6000`). Both Modal (`modal container list` = empty) and Baseten (`baseten sandbox list -o json` = `{"items": []}`) verified **0 active billing resources**.

---

# Walkthrough: Scala 3 Training Pool, 50-Problem Dry Run & Baseten Teacher Rescue Test

## 1. Decontaminated `1,200`-Problem Pool (`$0` Local)
- Built via [prepare_scala_pool.py](file://~/Desktop/seed/halo-private/competition/token_diet_scala_sft/prepare_scala_pool.py) into `token-diet/scala-data/` (`problems_pool.jsonl` 3.43 MB, `tests_compacted.jsonl` 54.18 MB, [pool_receipt.json](file://~/Desktop/seed/token-diet/scala-data/pool_receipt.json)):
  - **914** pre-`2025-02-01` LiveCodeBench problems (`510` AtCoder, `395` LeetCode, `9` Codeforces; `291` easy / `341` medium / `282` hard) + **286** DeepCoder TACO `stdin`/`stdout` problems with Python references.
  - All 131 Multi-LCB eval IDs excluded; max 5-gram Jaccard similarity against any eval problem = **`0.163`**.

## 2. 50-Problem Dry Run (`dryrun50-20261208-192443`)
- Executed deterministically via [run_scala_datagen.sh](file://~/Desktop/seed/halo-private/competition/token_diet_scala_sft/run_scala_datagen.sh) (`1× RTX PRO 6000` vLLM + `16-vCPU` Modal `scalac 3.4.2 + OpenJDK 23` grader; **~\$1.95** total):
  - **Initial `n=8` (`5 low + 3 medium`):** `37 / 50` (`74%`) problems solved (`178 / 400` passing rollouts).
  - **Compiler repair + `high` fallback:** `22 / 48` (`45.8%`) broken compile drafts fixed (`+1` new problem → `38 / 50`); `0 / 26` `high` fallbacks passed (`26/26` truncated at `12,288` tokens, motivating dropping `high_fallback`).
  - **TACO Python bridge:** `+2` new problems → **`40 / 50` (`80%`) solved**, yielding **38** SFT rows, **92** `Target-DPO` pairs (`22` `compile_repair`), and **29** RL problems ([yield_summary.json](file://~/Desktop/seed/token-diet/scala-data/runs/dryrun50-20261208-192443/curated/yield_summary.json)).

## 3. 10-Problem Baseten `DeepSeek-V4-Pro-0813` Rescue & Two Key Discoveries
- Ran [run_teacher_rescue_test.sh](file://~/Desktop/seed/halo-private/competition/token_diet_scala_sft/run_teacher_rescue_test.sh) on the 10 remaining unsolved problems (`\$0.66` Baseten credits + `\$0.30` Modal; `0` active Modal apps or Baseten sandboxes afterward):
  1. **Teacher Python generation & hidden-test sandbox verification:** `DeepSeek-V4-Pro-0813` hit the `16,384`-token limit inside `<think>` on `8 / 10` ultra-hard problems (`has_code=False`). On the **`2 / 2` problems where it finished emitting Python** (`lcb:arc185_e` AtCoder ARC Hard and `dc_taco:11`), **both (`100%`) passed `py_compile` AND `20/20` official hidden contest tests** inside the container ([teacher_baseten_verified.jsonl](file://~/Desktop/seed/token-diet/scala-data/runs/dryrun50-20261208-192443/teacher_baseten_verified.jsonl)). Fix for the other 8: pass `reasoning_effort="medium"` (or use `DeepSeek-V4.1-Flash-1017` / `max_tokens=32768`).
  2. **Major `gpt-oss-20b` Scala 3 bug uncovered (`FastScanner` missing `ptr += 1`):** When `gpt-oss-20b` bridged `lcb:arc185_e` and `dc_taco:11` into Scala 3, **4 of 6 attempts compiled cleanly yet hit `TLE (15s)` on test 0** ([graded_teacher_bridge.jsonl](file://~/Desktop/seed/token-diet/scala-data/runs/dryrun50-20261208-192443/graded_teacher_bridge.jsonl)). Inspecting the generated Scala revealed `gpt-oss-20b` translates Java's `buffer[ptr++]` into `buffer(ptr).toInt` **without incrementing `ptr += 1`** (because Scala lacks `++`), freezing on byte 0. Checking `graded_initial.jsonl` confirmed **`21 / 24` (`87.5%`) of all initial `TLE` failures** have this exact `FastScanner` bug—giving us a high-leverage second repair target alongside `scalac` compile errors.

## 4. 64k `DeepSeek-V4-Pro-0813` Rescue + `TLE` `FastScanner` Repair (`curated_with_teacher_v2`)
- Raising `max_tokens` to `65,536` verified **6 / 10** previously unsolved dry-run problems against 100% of official hidden tests (`dc_taco:108`, `dc_taco:11`, `lcb:3091`, `lcb:3700`, `lcb:abc354_d`, `lcb:arc185_e`, all passing 15/15 or 20/20 tests in [teacher_baseten_verified_v2.jsonl](file://~/Desktop/seed/token-diet/scala-data/runs/dryrun50-20261208-192443/teacher_baseten_verified_v2.jsonl)), while adding `status == "tle"` infinite-loop repair to [build_next_prompts.py](file://~/Desktop/seed/halo-private/competition/token_diet_scala_sft/build_next_prompts.py) and `tle_loop_repair` preference pairs to [curate_datasets.py](file://~/Desktop/seed/halo-private/competition/token_diet_scala_sft/curate_datasets.py).
- **Result (`v2`):** Lifted dry-run Scala 3 solve rate from `40 / 50` (`80%`) → **`44 / 50` (`88%`)**, producing **41** SFT rows, **107** DPO pairs (**19** `tle_loop_repair`, **25** `compile_repair`, **32** `token_diet_short_vs_long`, **17** `natural_compile_vs_pass`, **14** `logic_vs_pass`), and **33** RL problems ([yield_summary.json](file://~/Desktop/seed/token-diet/scala-data/runs/dryrun50-20261208-192443/curated_with_teacher_v2/yield_summary.json)).

## 5. Uncapped SSE `DeepSeek-V4-Pro-0813` → `GLM-5.4` (`high`) Fallback on Remaining 3 Targets (`curated_with_teacher_v3`)
- Switched [baseten_teacher_ref.py](file://~/Desktop/seed/halo-private/competition/token_diet_scala_sft/baseten_teacher_ref.py) to **SSE streaming** (`"stream": true`, `"stream_options": {"include_usage": true}`) to eliminate idle-TCP connection resets and ran [run_teacher_remaining3.sh](file://~/Desktop/seed/halo-private/competition/token_diet_scala_sft/run_teacher_remaining3.sh) (`max_tokens=980000`) on `lcb:abc374_g`, `lcb:arc184_d`, and `lcb:arc188_d`:

| Problem ID | Winning Teacher Model | Output Tokens | Baseten Cost | Python Sandbox Check | Scala 3 Bridge + 1-Pass Repair (`gpt-oss-20b` + `scalac 3.4.2`) |
|---|---|---:|---:|---|---|
| `lcb:arc184_d` | `deepseek-ai/DeepSeek-V4-Pro-0813` (uncapped) | `206,202` | `\$0.8171` | **PASS (`20/20`)** | **PASS (`20/20`)** directly on `bridge_1_medium` |
| `lcb:abc374_g` | `zai-org/GLM-5.4` (`reasoning_effort="high"`) *(DeepSeek emitted no code after `213,184` tok / `\$0.8449`)* | **`4,211`** | **`\$0.0193`** | **PASS (`20/20`)** | **PASS (`20/20`)** directly on `bridge_0_low` & `bridge_2_medium` |
| `lcb:arc188_d` | `zai-org/GLM-5.4` (`reasoning_effort="high"`) *(DeepSeek emitted no code after `177,837` tok / `\$0.7055`)* | **`50,059`** | **`\$0.2217`** | **PASS (`20/20`)** | **PASS (`20/20`)** after 1-pass `scalac` repair (fixed Scala 2 `do { ... } while` syntax) |

- **Final 50-Problem Dry-Run Progression ([yield_summary.json](file://~/Desktop/seed/token-diet/scala-data/runs/dryrun50-20261208-192443/curated_with_teacher_v3/yield_summary.json)):**
  - **Scala 3 Solve Rate:** `37/50` (`74%`, initial `n=8`) → `40/50` (`80%`, base ladder) → `44/50` (`88%`, 64k teacher + `TLE` repair) → **`47 / 50` (`94.0%`)**! *(Only 3 problems remain unsolved across all 50: `lcb:arc183_d` multi-answer constructive without custom checker, plus `dc_taco:108` and `lcb:3700` whose Python solutions passed 20/20 but Scala translations missed.)*
  - **Curated Outputs (`543` graded rollouts):** **42** SFT rows ([sft_curated.jsonl](file://~/Desktop/seed/token-diet/scala-data/runs/dryrun50-20261208-192443/curated_with_teacher_v3/sft_curated.jsonl)), **112** `Target-DPO` pairs ([dpo_pairs.jsonl](file://~/Desktop/seed/token-diet/scala-data/runs/dryrun50-20261208-192443/curated_with_teacher_v3/dpo_pairs.jsonl): `33` `token_diet_short_vs_long`, `26` `compile_repair`, `19` `tle_loop_repair`, `18` `natural_compile_vs_pass`, `16` `logic_vs_pass`), and **36** RL problems ([rl_pool.jsonl](file://~/Desktop/seed/token-diet/scala-data/runs/dryrun50-20261208-192443/curated_with_teacher_v3/rl_pool.jsonl)).
  - **Efficiency Lesson for Full `1,200`-Problem Run:** `zai-org/GLM-5.4` (`reasoning_effort="high"`) solved **2/2** hard AtCoder problems that uncapped `DeepSeek-V4-Pro-0813` burned `391k` tokens (`\$1.55`) on without emitting code—and `GLM-5.4` did both for **`\$0.2409` total** (`4,211` and `50,059` tokens). Using **`GLM-5.4` (`high`) as primary teacher** (with `65,536`-capped `DeepSeek-V4-Pro-0813` as backup) will cut Baseten teacher cost ~5–8× on the full 1,200-problem run, and running `modal run --detach` makes GPU batches immune to macOS lid-close sleep.
  - **Spend & Teardown:** v3 rescue cost **`\$2.6085` Baseten credits** (`\$2.3676` uncapped DeepSeek + `\$0.2409` `GLM-5.4`) and **`~\$0.79` Modal**. Verified **`0` active Modal containers** (`MODAL_PROFILE=anubrat23`) and **`0` active Baseten sandboxes** (`{"items": []}`).

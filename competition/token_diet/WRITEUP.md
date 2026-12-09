# Token Diet for GPT-OSS-20B

Draft for the White Circle Halo Competition · Team lead: @anxbt

Can we solve more math problems within a fixed answer budget? With low reasoning effort, checkpoint 250 gave 60 more correct SmallMath answers within 913 generated tokens across 1,800 attempts. It used 22.1% fewer tokens per attempt on average and answered one fewer question correctly overall. Our original target of a five-percentage-point increase in overall accuracy remains unmet.

## Training and checkpoint selection

We trained an attention-only LoRA (rank 16, alpha 32) on the BF16 base. Halo sampled eight completions per question, with two fresh question groups per update, using training seed 42. The selected training pool contained 2,600 questions stratified by source and by how the base performed in earlier runs. Incorrect, empty or truncated answers earned zero. For a correct answer of length L, the reward was 0.9 + 0.1 × max(0, 1 − L / 1,896). Length included reasoning and final-answer tokens.

We checked first-answer accuracy separately from reward. The matched 100-question development probe gave 73%, 72%, 74%, 65% and 55% accuracy at steps 0, 100, 250, 500 and 750. At steps 500 and 750 the loss exceeded our five-point guard twice in succession. At step 750, the confirmation on all 599 development questions fell from 68.78% to 59.43%, even as mean output length fell from 1,296.79 to 357.61. The guard ended training at 750 of 1,300 planned updates.

Checkpoint 250 was the earlier candidate selected on development performance. On all 599 development questions it scored 70.45% versus 68.78% for the base and averaged 1,139.74 versus 1,296.79 tokens. Selection on these questions makes SmallMath the more informative test.

## Independent evaluation

Each of 600 SmallMath questions received one answer per model per decoding seed. Each difficulty level contributed 100 questions. Both models used identical prompts, matched per-question seeds, temperature and top-p of 1, and an 8,192-token generation cap. We graded the Harmony final answer with Math-Verify and included failed attempts in the token mean. The 913-token threshold is the floor of 110% of the pooled base mean, applied to both models. Generation continued beyond that threshold so we could also measure unrestricted accuracy.

| Seed | Base correct | Checkpoint correct | Base mean tokens | Checkpoint mean tokens | Base correct ≤913 | Checkpoint correct ≤913 |
|---:|---:|---:|---:|---:|---:|---:|
| 101 | 285 | 278 | 858.98 | 653.41 | 226 | 248 |
| 202 | 277 | 278 | 808.46 | 652.10 | 233 | 246 |
| 303 | 287 | 292 | 825.17 | 636.79 | 231 | 256 |
| **Pooled** | **849** | **848** | **830.87** | **647.43** | **690** | **750** |

Across seeds the gain in correct answers within budget was 3.33 percentage points (paired 95% interval +1.89 to +4.83). Mean length fell by 183.44 tokens (95% interval 151.87 to 214.37 fewer). The overall accuracy difference was −0.06 points (95% interval −1.50 to +1.44). We resampled question IDs with their three paired seeds together. Each model hit the generation cap once. On difficulty level 3, correct attempts fell from 203 to 196 out of 300. The three seeds measure decoding variation for one trained adapter. We have yet to test coding, other reasoning-effort settings or broad capability regressions. [Detailed results](results/)

## Reproduction

The evaluator takes a model and a decoding seed and prints the metrics for one pass. Start in a clean checkout of the submission on an NVIDIA Docker host with an H100. Use the public base ID below for the baseline and a path to the original checkpoint-250 adapter for the other model. Use one seed per invocation and compare the same seeds across models. The source benchmark and base model are pinned. The draft takes the adapter as a local directory. A published adapter can be supplied as `namespace/repository@40-character-commit`. Keep roughly 45 GB available in the Hub cache for the base weights and another 45 GB on the output volume to fold the adapter. Add `--output /path/to/empty/scratch-dir` to place results and temporary weights on a suitable volume.

```bash
MODEL=unsloth/gpt-oss-20b-BF16
SEED=101
bash "${HALO_EVAL_REPO:-.}/competition/token_diet/score_model.sh" --model "${MODEL:?set MODEL to the base or checkpoint}" --seed "${SEED:-101}"
```

From an unmodified Halo checkout, set `HALO_EVAL_REPO` to the absolute path of the submission checkout. This runs the same grading code on either model. Set `MODEL` to the local adapter for its score and repeat each side with seeds 202 and 303. The historical paired run restored the Halo checkpoint and synchronized its weights to one vLLM server. Decoding can vary across runs and serving configurations. The new scorer completed a full seed-101 pass on one H100 for each model. It matched the original question IDs, prompt lengths and per-question seeds. This rerun gave 274 versus 285 correct and 802.54 versus 676.43 mean tokens. With a warm base cache, the scorer took about 8.0 minutes for the base and 7.3 minutes for the adapter, including server startup and the BF16 adapter fold. [Verification record](results/reproduce-seed-101.json)

Inside the combined pinned image defined by `Dockerfile.modal`, the same entry point can run directly using `PYTHONPATH=. python3 competition/token_diet/score_model.py --model "$MODEL" --seed "$SEED" --output /tmp/halo-smallmath`. Use a fresh output directory per invocation.

To reconstruct the training, development and probe files, run `python competition/token_diet/prepare_data.py --from-hub --out /tmp/token-diet-data`. Compare their hashes to the [production receipt](production_data_receipt.json). The [training launcher](modal_run.py) records the server command, environment and audited trainer invocation. The [manifest](../submission.yaml) records the training command as executed and [the config](grpo-full.yaml) fixes the seed, reward and optimization settings.

## Materials

- Model weights and tokenizer: OpenAI GPT-OSS-20B, as distributed by Unsloth at revision `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`. [BF16 model](https://huggingface.co/unsloth/gpt-oss-20b-BF16/tree/5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e)
- Training pool: DeepMath-103K, DAPO-Math-17k, DeepScaleR-Preview-Dataset, AIME 1983–2024 and Hendrycks MATH train. Historical GPT-OSS outputs supplied the difficulty buckets. Training used the frozen source snapshot and the split hashes above. [Frozen source and dataset card](https://huggingface.co/datasets/anxbrt/gpt-oss-20b-token-diet/tree/c31e944503cff47d5f61a0418023e6cf55a80c11)
- Independent evaluation: MathArena SmallMath. The evaluator selects the 600 SmallMath records from the frozen evaluation manifest. [SmallMath](https://huggingface.co/datasets/MathArena/smallmath) · [Frozen manifest](https://huggingface.co/datasets/anxbrt/gpt-oss-20b-token-diet/blob/c31e944503cff47d5f61a0418023e6cf55a80c11/eval/manifest.jsonl)
- Software: White Circle Halo, Hugging Face Transformers 5.24.1, TRL 1.14.2, PEFT 0.22.0, vLLM 0.32.0 and Math-Verify 0.9.0. [Halo base commit](https://github.com/whitecircle/halo/tree/b33183caa566f75af85d7d9d71b53f28ac91bd47)

## Platforms used

Modal hosted online training, checkpoint storage and the paired evaluations. The training job used two H100 80 GB GPUs for 4.43 hours including evaluation and startup, with one GPU training and the other generating rollouts. The independent six-pass comparison took about 33 minutes on two H100s, including startup. Hugging Face hosted the frozen input data and base model.

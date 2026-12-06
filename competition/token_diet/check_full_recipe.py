"""Validate the production launch and render its training questions without CUDA."""

import json
import os
import sys
from pathlib import Path

from train_full import MAX_STEPS, TRAIN_QUESTIONS, load_eval_hook, trainer_versions
from transformers import AutoTokenizer

from halo.configs.parser import HaloArgumentParser
from halo.rewards.graders.token_diet import TokenDietGrader
from scripts.training.grpo import online


def require_settings(obj, **expected):
    for name, value in expected.items():
        actual = getattr(obj, name)
        if actual != value:
            raise ValueError(f"Expected {name}={value!r}, received {actual!r}")


def main():
    parser = HaloArgumentParser(
        (online.OnlineGRPOScriptArguments, online.GRPOConfig, online.ModelArguments, online.ParallelismArguments)
    )
    values = parser.load_values(sys.argv[1:])
    args, settings, model, parallelism = parser.parse_dict(dict(values, use_cpu=True))
    require_settings(
        args,
        prompt_field="prompt",
        answer_field="solution",
        reasoning_effort="low",
        max_prompt_length=4096,
        max_consecutive_nonfinite_steps=0,
        use_chunked_grpo_logprobs=True,
        reset_sinks=False,
    )
    if [term.source for term in args.reward_terms] != ["token_diet"]:
        raise ValueError("Full training requires exactly the Token Diet reward")
    require_settings(
        model,
        model_name_or_path="unsloth/gpt-oss-20b-BF16",
        model_revision="5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e",
        dtype="bfloat16",
        attn_implementation="flex_attention",
        use_peft=True,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    require_settings(parallelism, expert_parallel_size=1)
    require_settings(
        settings,
        bf16=True,
        use_vllm=True,
        vllm_mode="server",
        per_device_train_batch_size=1,
        num_generations=8,
        num_iterations=1,
        generation_batch_size=16,
        steps_per_generation=16,
        gradient_accumulation_steps=16,
        max_completion_length=8192,
        gradient_checkpointing=True,
        vllm_importance_sampling_correction=True,
        loss_type="dapo",
        scale_rewards="batch",
        learning_rate=1e-5,
        warmup_steps=39,
        lr_scheduler_type="constant_with_warmup",
        max_steps=MAX_STEPS,
        save_steps=100,
        save_strategy="steps",
        save_only_model=False,
        eval_strategy="no",
        eval_on_start=False,
        logging_steps=1,
        logging_nan_inf_filter=False,
    )
    hook = load_eval_hook(os.environ["TD_EVAL_HOOK"])
    tokenizer = AutoTokenizer.from_pretrained(
        model.model_name_or_path, revision=model.model_revision, local_files_only=True
    )
    render = online.build_rlvr_row_fn(args, tokenizer)
    with Path(args.dataset).open() as source:
        rows = [json.loads(line) for line in source]
    if len(rows) != TRAIN_QUESTIONS or any(not render(row)["prompt"] for row in rows):
        raise ValueError(f"All {TRAIN_QUESTIONS} training questions must survive Halo's prompt render")
    print(  # noqa: T201
        "full trainer recipe OK",
        settings.max_steps,
        len(rows),
        hook.__name__,
        TokenDietGrader.__name__,
        trainer_versions(),
        flush=True,
    )


if __name__ == "__main__":
    main()

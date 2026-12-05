"""Check the exact launch arguments in Halo's own parser on a CPU before allocation."""
from importlib.metadata import version
from pathlib import Path
import sys

from halo.configs.parser import HaloArgumentParser
from halo.rewards.graders.token_diet import TokenDietGrader
from scripts.training.grpo import online
from train_smoke import SmokeAudit


def main():
    parser = HaloArgumentParser((online.OnlineGRPOScriptArguments, online.GRPOConfig,
                                 online.ModelArguments, online.ParallelismArguments))
    values = parser.load_values(sys.argv[1:])
    # The GPU uses the hardware defaults. The CPU preflight only overrides device detection.
    args, settings, model, _ = parser.parse_dict(dict(values, use_cpu=True))
    assert args.reward_terms[0].source == "token_diet"
    assert Path(args.dataset).is_file() and args.reasoning_effort == "low"
    assert model.model_revision == "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"
    assert settings.num_generations == 8 and settings.generation_batch_size == settings.gradient_accumulation_steps == 16
    assert settings.max_steps in {12, 13} and settings.max_completion_length == 8192 and settings.bf16
    print("trainer recipe OK", settings.max_steps, SmokeAudit.__name__, TokenDietGrader.__name__,
          {p: version(p) for p in ("torch", "transformers", "trl", "math-verify")}, flush=True)


if __name__ == "__main__":
    main()

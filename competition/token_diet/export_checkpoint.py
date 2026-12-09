"""Fold the saved BF16 attention adapter into its pinned BF16 base for evaluation."""

import argparse
import hashlib
import json
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file

BASE_MODEL = "unsloth/gpt-oss-20b-BF16"
BASE_REVISION = "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"
WEIGHTS_SHA256 = "39fca7b840547bd370027429b3ae895f9bdef0e10260345e11e4ca82b00d258a"
CONFIG_SHA256 = "3feb19b1e1ac3997ad0c676f7fd28a0d47302a2e280170acb797af9a4db534b0"


def read_adapter(adapter):
    for name, digest in (("adapter_model.safetensors", WEIGHTS_SHA256), ("adapter_config.json", CONFIG_SHA256)):
        if hashlib.sha256((adapter / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} differs from the measured checkpoint 250")
    config = json.loads((adapter / "adapter_config.json").read_text())
    weights = load_file(adapter / "adapter_model.safetensors")
    return weights, config["lora_alpha"] / config["r"]


def export(base, weights, scale, output, device):
    if output.exists():
        raise FileExistsError(f"Choose a fresh export directory: {output}")
    index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    changes = defaultdict(dict)
    modules = {name.removeprefix("base_model.model.").rsplit(".lora_", 1)[0] for name in weights}
    for module in modules:
        prefix = f"base_model.model.{module}.lora_"
        key = f"{module}.weight"
        changes[index[key]][key] = (weights[prefix + "A.weight"], weights[prefix + "B.weight"])

    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free <= sum((base / name).stat().st_size for name in set(index.values())):
        raise OSError("The merged model needs about 42 GB of additional free scratch space")
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "model"
        stage.mkdir()
        for source in base.iterdir():
            if not source.is_file():
                continue
            target = stage / source.name
            if source.name not in changes:
                shutil.copyfile(source, target)
                continue
            with safe_open(source, framework="pt") as shard:
                keys = shard.keys()
                tensors = {key: shard.get_tensor(key) for key in keys}
                for key, (a, b) in changes[source.name].items():
                    if any(t.dtype != torch.bfloat16 for t in (tensors[key], a, b)):
                        raise ValueError(f"Expected BF16 base and adapter for {key}")
                    # Halo aligned the live LoRA matrices to BF16 before folding them into the rollout weights.
                    delta = (b.to(device) @ a.to(device)) * scale
                    tensors[key] = (tensors[key].to(device) + delta).cpu()
                save_file(tensors, target, metadata=shard.metadata())
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    weights, scale = read_adapter(args.adapter_dir)
    base = Path(snapshot_download(
        BASE_MODEL, revision=BASE_REVISION, token=False,
        allow_patterns=["model*.safetensors", "*.json", "*.jinja", "LICENSE*", "NOTICE*"],
    ))
    export(base, weights, scale, args.output_dir, "cuda" if torch.cuda.is_available() else "cpu")


if __name__ == "__main__":
    main()

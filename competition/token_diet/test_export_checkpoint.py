"""Regression check for the BF16 fold used by the Halo rollout server."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from competition.token_diet.export_checkpoint import export


class ExportCheckpointTest(unittest.TestCase):
    def test_bf16_fold_and_unadapted_tensors(self):
        with tempfile.TemporaryDirectory() as temp:
            self.check_export(Path(temp))

    def check_export(self, tmp_path):
        base = tmp_path / "base"
        base.mkdir()
        generator = torch.Generator().manual_seed(10)
        a, b, weight = [torch.randn(16, 16, dtype=torch.bfloat16, generator=generator) for _ in range(3)]
        bias = weight[0].clone()
        key = "model.layers.0.self_attn.q_proj"
        shard = "model-00001-of-00001.safetensors"
        save_file({f"{key}.weight": weight, f"{key}.bias": bias}, base / shard, metadata={"format": "pt"})
        index = {"weight_map": {f"{key}.weight": shard, f"{key}.bias": shard}}
        (base / "model.safetensors.index.json").write_text(json.dumps(index))
        (base / "config.json").write_text("{}")
        lora = {f"base_model.model.{key}.lora_{side}.weight": tensor for side, tensor in [("A", a), ("B", b)]}
        output = tmp_path / "merged"
        export(base, lora, 2, output, "cpu")
        actual = load_file(output / shard)
        expected = weight + (2 * (b.float() @ a.float())).bfloat16()
        assert not torch.equal(expected, (weight.float() + 2 * (b.float() @ a.float())).bfloat16())
        assert torch.equal(expected, actual[f"{key}.weight"])
        assert torch.equal(bias, actual[f"{key}.bias"])
        assert torch.equal(weight, load_file(base / shard)[f"{key}.weight"])
        assert (output / "model.safetensors.index.json").read_bytes() == (base / "model.safetensors.index.json").read_bytes()
        with self.assertRaises(FileExistsError):
            export(base, lora, 2, output, "cpu")

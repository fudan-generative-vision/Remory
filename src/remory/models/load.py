"""Strict safetensors loading of the released inference-only checkpoint."""
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from ..types import GLM_CONCAT, is_glm as is_glm
from .compressor import SummaryResidualCompressor
from .layers import build_qwen36_27b_dflash_config

WEIGHTS = "fudan-generative-ai/Qwen3.8-27B-REMORY-1.9B"
QWEN_ALIAS = "mocoV3/Qwen3.8-27B-REMORY-1.9B"
REVISION = "118b85230b4dc0bcf9c86ec87eaf6cb59448351f"
GLM_WEIGHTS = "fudan-generative-ai/GLM-5.3-Flash-REMORY-1.24B"
GLM_ALIAS = "mocoV3/GLM-5.3-Flash-REMORY-1.24B"
GLM_REVISION = "777487b8254f9fc058aa07af75c6543ef2570958"


def resolve_checkpoint(checkpoint: str = WEIGHTS, *, revision=None):
    path = Path(checkpoint)
    if not path.is_dir():
        from huggingface_hub import snapshot_download
        if checkpoint == GLM_ALIAS:
            checkpoint = GLM_WEIGHTS
        revision = revision or {WEIGHTS: REVISION, QWEN_ALIAS: REVISION, GLM_WEIGHTS: GLM_REVISION}.get(checkpoint)
        path = Path(snapshot_download(checkpoint, revision=revision,
                                     allow_patterns=["config.json", "manifest.json", "model.safetensors"]))
    config = json.loads((path / "config.json").read_text())
    manifest = json.loads((path / "manifest.json").read_text())
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    if hashlib.sha256(canonical.encode()).hexdigest() != manifest["config_sha256"]:
        raise ValueError("checkpoint configuration checksum mismatch")
    return path.resolve(), config


def resolve_actor(config, actor_path=None):
    if actor_path is not None:
        path = Path(actor_path).expanduser().resolve()
        if (path / "config.json").is_file():
            return path
        if str(actor_path) != config["target_model"]:
            raise ValueError("model path must be a local actor snapshot or the checkpoint's target model ID")
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(config["target_model"], revision=config["target_revision"],
        allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"]))


def load_compressor(checkpoint: str = WEIGHTS, *, revision=None, device="cpu", dtype=None):
    path, config = resolve_checkpoint(checkpoint, revision=revision)
    manifest = json.loads((path / "manifest.json").read_text())
    with (path / "model.safetensors").open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    if checksum != manifest["safetensors_sha256"]:
        raise ValueError("checkpoint weights checksum mismatch")
    c = config["compressor"]
    if config.get("schema") in {"remory_summary_concat_v1", GLM_CONCAT}:
        if is_glm(config):
            from .glm_summary_concat import build_glm_writeback
            model = build_glm_writeback(config)
        else:
            from .summary_concat import build_writeback
            model = build_writeback(config)
        model.load_state_dict(load_file(str(path / "model.safetensors")), strict=True, assign=True)
        return model.to(device=device, dtype=dtype or torch.float32).requires_grad_(False).eval(), config
    if is_glm(config):
        expected = {"target_hidden_size": 4096, "hidden_size": 4096, "compression_ratio": 16,
                    "num_hidden_layers": 6, "target_layer_ids": [0, 11, 22, 33, 44],
                    "intermediate_size": 12288, "num_attention_heads": 32,
                    "num_key_value_heads": 8, "head_dim": 128,
                    "layer_types": ["sliding_attention"] * 5 + ["full_attention"]}
        if any(c.get(k) != v for k, v in expected.items()):
            raise ValueError("unsupported GLM checkpoint architecture")
        from .glm import build_compressor
        with torch.device("meta"):
            model = build_compressor(config)
        model.load_state_dict(load_file(str(path / "model.safetensors")), strict=True, assign=True)
        with torch.device("cpu"):
            model.rotary_emb = type(model.rotary_emb)(model.config, device="cpu")
        buffers = {name: value.detach().clone() for name, value in model.named_buffers()}
        model = model.to(device=device, dtype=dtype or torch.float32).requires_grad_(False).eval()
        # The evaluated GLM path preserves deterministic RoPE and RMS buffers in FP32.
        for name, value in buffers.items():
            parent, _, leaf = name.rpartition(".")
            owner = model.get_submodule(parent) if parent else model
            owner._buffers[leaf] = value.to(device=device)
        return model, config
    dflash2 = c.get("architecture") == "DFlash2SummaryResidualCompressor"
    layers = [5, 19, 33, 47, 61] if dflash2 else [1, 16, 31, 46, 61]
    expected = {"target_hidden_size": 5120, "hidden_size": 5120, "compression_ratio": 16,
                "num_hidden_layers": 5, "target_layer_ids": layers,
                "intermediate_size": 17408, "num_attention_heads": 32,
                "num_key_value_heads": 8, "head_dim": 128,
                "layer_types": ["sliding_attention"] * 4 + ["full_attention"]}
    if any(c.get(k) != v for k, v in expected.items()):
        raise ValueError("unsupported checkpoint architecture")
    model_class = SummaryResidualCompressor
    architecture = build_qwen36_27b_dflash_config()
    if dflash2:
        from .dflash2 import DFlash2SummaryResidualCompressor
        model_class = DFlash2SummaryResidualCompressor
        convolution = c.get("dflash2", {})
        if any(convolution.get(k) != v for k, v in {
            "block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2,
            "target_layer_ids": layers, "mask_token_id": 248070,
        }.items()):
            raise ValueError("unsupported DFlash2 convolution configuration")
        architecture.dflash_config = dict(convolution)
    with torch.device("meta"):
        model = model_class(
            architecture, target_hidden_size=5120,
            target_layer_ids=c["target_layer_ids"], compression_ratio=16,
            local_window=c["local_window"], output_embedding_rms=c["output_embedding_rms"],
            gradient_checkpointing=False, max_depth=c["max_depth"],
            summary_gate_init=c["summary_gate_init"])
    model.load_state_dict(load_file(str(path / "model.safetensors")), strict=True, assign=True)
    with torch.device("cpu"):
        model.rotary_emb = type(model.rotary_emb)(model.config, device="cpu")
    model = model.to(device=device, dtype=dtype or torch.float32).requires_grad_(False).eval()
    return model, config

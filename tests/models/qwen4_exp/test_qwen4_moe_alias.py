# SPDX-License-Identifier: Apache-2.0
"""Qwen4MoeForConditionalGeneration is served through the Qwen4Exp model.

Probes the three load-time alias points that bridge the upstream `qwen4_moe`
checkpoint family (architecture `Qwen4MoeForConditionalGeneration`) onto the
Qwen4Exp implementation: the config adapter, the model registry, and the
verify_and_update_config alias map. CPU-only; no GPU is touched.
"""

import json

from transformers import Qwen4ExpConfig

from vllm.config import ModelConfig
from vllm.model_executor.models.config import (
    Qwen4ExpForConditionalGenerationConfig,
)
from vllm.model_executor.models.registry import ModelRegistry
from vllm.models.qwen4_exp import Qwen4ExpForConditionalGeneration
from vllm.transformers_utils.config import get_config

_TEXT_CONFIG = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "model_type": "qwen4_moe",
    "text_config": {
        "model_type": "qwen4_moe_text",
        "vocab_size": 64,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "layer_types": ["linear_attention", "full_attention"],
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "eos_token_id": 1,
        "hc_count": 2,
        "hc_lowrank": 4,
        "ple_layer_ids": [1],
        "mtp_num_hidden_layers": 1,
        "mtp": {"hybrid": True},
    },
    "vision_config": {
        "model_type": "qwen4_moe_vision",
        "deepstack_visual_indexes": [],
        "depth": 1,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 8,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 32,
        "num_heads": 2,
        "num_position_embeddings": 128,
        "out_hidden_size": 16,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    },
}


def _write_config(tmp_path, over=None):
    config = json.loads(json.dumps(_TEXT_CONFIG))
    if over:
        config.update(over)
    (tmp_path / "config.json").write_text(json.dumps(config))
    return str(tmp_path)


def test_qwen4_moe_config_parses_as_qwen4_exp(tmp_path):
    config = get_config(_write_config(tmp_path), trust_remote_code=False)
    assert isinstance(config, Qwen4ExpConfig)
    assert config.model_type == "qwen4_exp"
    assert config.text_config.model_type == "qwen4_exp_text"
    assert config.vision_config.model_type == "qwen4_exp_vision"
    # The architecture is NOT rewritten: the engine sees the qwen4_moe name.
    assert config.architectures == ["Qwen4MoeForConditionalGeneration"]


def test_qwen4_moe_model_resolves_to_qwen4_exp_class(tmp_path):
    model_config = ModelConfig(model=_write_config(tmp_path), language_model_only=True)
    assert model_config.architectures == ["Qwen4MoeForConditionalGeneration"]
    assert model_config.tokenizer_mode == "qwen4"
    assert model_config.runner_type == "generate"
    resolved, arch = ModelRegistry.resolve_model_cls(
        "Qwen4MoeForConditionalGeneration", model_config
    )
    assert arch == "Qwen4MoeForConditionalGeneration"
    # Platform-specific Qwen4Exp implementation (AMD on gfx1100).
    assert resolved is Qwen4ExpForConditionalGeneration
    assert resolved.__name__ == "Qwen4ExpForConditionalGeneration"


def test_qwen4_moe_verify_and_update_config_alias(tmp_path):
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    config_cls = MODELS_CONFIG_MAP["Qwen4MoeForConditionalGeneration"]
    assert config_cls is Qwen4ExpForConditionalGenerationConfig
    assert config_cls is Qwen4ExpForConditionalGenerationConfig

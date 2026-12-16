"""Qwen3 config straight from config.json (no transformers at runtime)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Qwen3Config:
    hidden: int
    layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    intermediate: int
    vocab: int
    eps: float
    rope_theta: float
    tie_embeddings: bool
    max_positions: int

    @property
    def q_dim(self):
        return self.n_heads * self.head_dim

    @property
    def kv_dim(self):
        return self.n_kv_heads * self.head_dim

    @classmethod
    def from_json(cls, path: Path) -> "Qwen3Config":
        c = json.loads(Path(path).read_text())
        assert c["model_type"] == "qwen3", c["model_type"]
        assert not c.get("attention_bias"), "Qwen3 has no q/k/v bias"
        assert c.get("hidden_act") == "silu"
        rope = c.get("rope_scaling") or {}
        assert rope.get("rope_type", "default") == "default", f"unsupported RoPE scaling {rope}"
        return cls(
            hidden=c["hidden_size"], layers=c["num_hidden_layers"],
            n_heads=c["num_attention_heads"], n_kv_heads=c["num_key_value_heads"],
            head_dim=c.get("head_dim", c["hidden_size"] // c["num_attention_heads"]),
            intermediate=c["intermediate_size"], vocab=c["vocab_size"],
            eps=c["rms_norm_eps"], rope_theta=c["rope_theta"],
            tie_embeddings=c["tie_word_embeddings"],
            max_positions=c["max_position_embeddings"],
        )


def model_dir(name: str) -> Path:
    """HF repo id ('Qwen/Qwen3-0.6B') or a local folder -> folder with config + safetensors."""
    if Path(name).is_dir():
        return Path(name)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(name, allow_patterns=["*.json", "*.safetensors", "*.txt"]))

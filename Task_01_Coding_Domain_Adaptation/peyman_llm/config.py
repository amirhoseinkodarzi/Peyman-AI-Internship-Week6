from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    vocab_size: int = 32_000
    context_length: int = 256
    d_model: int = 2_048
    n_layers: int = 22
    n_heads: int = 16
    n_kv_heads: int = 4
    d_ff: int = 5_504
    dropout: float = 0.0
    rope_theta: float = 10_000.0
    gradient_checkpointing: bool = True

    def validate(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if min(self.vocab_size, self.context_length, self.n_layers, self.d_ff) <= 0:
            raise ValueError("model dimensions must be positive")


@dataclass
class TrainConfig:
    data_dir: str = "data"
    output_dir: str = "checkpoints"
    seed: int = 42
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    max_steps: int = 100
    learning_rate: float = 2.0e-4
    min_learning_rate: float = 2.0e-5
    warmup_steps: int = 10
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_interval: int = 20
    eval_batches: int = 4
    save_interval: int = 20
    log_interval: int = 1
    use_8bit_optimizer: bool = True
    save_optimizer: bool = False
    compile_model: bool = False


def load_config(path: str | Path) -> tuple[ModelConfig, TrainConfig]:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = json.load(handle)
    model = ModelConfig(**raw["model"])
    train = TrainConfig(**raw["training"])
    model.validate()
    return model, train


def config_as_dict(model: ModelConfig, train: TrainConfig) -> dict[str, Any]:
    return {"model": asdict(model), "training": asdict(train)}

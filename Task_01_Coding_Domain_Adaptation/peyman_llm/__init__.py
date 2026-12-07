"""PeymanLM: a small educational GPT-style language-model project."""

from .config import ModelConfig, TrainConfig, load_config
from .model import PeymanLM

__all__ = ["ModelConfig", "TrainConfig", "load_config", "PeymanLM"]

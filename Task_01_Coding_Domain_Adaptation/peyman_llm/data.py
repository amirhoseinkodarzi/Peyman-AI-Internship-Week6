from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class TokenBatcher:
    def __init__(self, data_dir: str | Path, split: str, context_length: int, seed: int = 42) -> None:
        path = Path(data_dir) / f"{split}.bin"
        if not path.exists():
            raise FileNotFoundError(f"Missing token file: {path}")
        self.tokens = np.memmap(path, dtype=np.uint16, mode="r")
        self.context_length = context_length
        self.generator = np.random.default_rng(seed)
        if len(self.tokens) <= context_length + 1:
            raise ValueError(f"{path} needs more than {context_length + 1} tokens")

    def get_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        upper = len(self.tokens) - self.context_length - 1
        starts = self.generator.integers(0, upper, size=batch_size)
        x = np.stack([self.tokens[index : index + self.context_length].astype(np.int64) for index in starts])
        y = np.stack([self.tokens[index + 1 : index + self.context_length + 1].astype(np.int64) for index in starts])
        pin = device.type == "cuda"
        x_tensor = torch.from_numpy(x).pin_memory() if pin else torch.from_numpy(x)
        y_tensor = torch.from_numpy(y).pin_memory() if pin else torch.from_numpy(y)
        return (
            x_tensor.to(device, non_blocking=pin),
            y_tensor.to(device, non_blocking=pin),
        )

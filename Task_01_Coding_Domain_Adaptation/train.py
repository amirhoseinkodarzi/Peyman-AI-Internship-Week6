from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from peyman_llm.config import config_as_dict, load_config
from peyman_llm.data import TokenBatcher
from peyman_llm.model import PeymanLM, estimate_parameter_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PeymanLM from random initialization")
    parser.add_argument("--config", default="configs/peyman_1b.json")
    parser.add_argument("--resume", help="Path to a checkpoint created by this script")
    parser.add_argument("--max-steps", type=int, help="Override max_steps from the config")
    parser.add_argument("--data-dir", help="Override the tokenized data directory")
    parser.add_argument("--output-dir", help="Override the checkpoint/log directory")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def learning_rate(step: int, maximum: int, warmup: int, high: float, low: float) -> float:
    if warmup > 0 and step < warmup:
        return high * (step + 1) / warmup
    progress = min(1.0, max(0.0, (step - warmup) / max(1, maximum - warmup)))
    return low + 0.5 * (high - low) * (1.0 + math.cos(math.pi * progress))


def build_optimizer(model: torch.nn.Module, train_config, device: torch.device):
    kwargs = {
        "lr": train_config.learning_rate,
        "betas": (train_config.beta1, train_config.beta2),
        "weight_decay": train_config.weight_decay,
    }
    if train_config.use_8bit_optimizer and device.type == "cuda":
        try:
            import bitsandbytes as bnb

            print("Optimizer: bitsandbytes AdamW8bit")
            return bnb.optim.AdamW8bit(model.parameters(), **kwargs)
        except Exception as error:
            print(f"WARNING: AdamW8bit unavailable ({error}); falling back to torch AdamW")
    print("Optimizer: torch AdamW")
    return torch.optim.AdamW(model.parameters(), **kwargs)


def save_checkpoint(path: Path, model: PeymanLM, optimizer, step: int, model_config, train_config) -> None:
    payload = {
        "step": step,
        "model": model.state_dict(),
        "model_config": asdict(model_config),
        "train_config": asdict(train_config),
    }
    if train_config.save_optimizer:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, path)
    print(f"Saved checkpoint: {path}")


@torch.no_grad()
def evaluate(model, batcher, batches: int, batch_size: int, device: torch.device, amp_dtype) -> float:
    model.eval()
    losses = []
    for _ in range(batches):
        x, y = batcher.get_batch(batch_size, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            _, loss = model(x, y)
        losses.append(float(loss))
    model.train()
    return sum(losses) / len(losses)


def main() -> None:
    args = parse_args()
    model_config, train_config = load_config(args.config)
    if args.max_steps is not None:
        train_config.max_steps = args.max_steps
    if args.data_dir is not None:
        train_config.data_dir = args.data_dir
    if args.output_dir is not None:
        train_config.output_dir = args.output_dir
    set_seed(train_config.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        parameter_dtype = amp_dtype
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 2**30
        print(f"Device: {gpu_name} ({gpu_memory:.1f} GiB), dtype={parameter_dtype}")
    else:
        amp_dtype = torch.float32
        parameter_dtype = torch.float32
        print("Device: CPU (use only the smoke config on CPU)")

    expected = estimate_parameter_count(model_config)
    print(f"Expected trainable parameters: {expected:,}")
    if expected >= 1_000_000_000 and device.type != "cuda":
        raise RuntimeError("The 1B config requires a CUDA GPU. Run it in Google Colab.")

    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(parameter_dtype)
    try:
        with torch.device(device):
            model = PeymanLM(model_config)
    finally:
        torch.set_default_dtype(previous_dtype)
    actual = model.parameter_count()
    if actual != expected:
        raise RuntimeError(f"Parameter count mismatch: expected {expected}, created {actual}")

    optimizer = build_optimizer(model, train_config, device)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and amp_dtype == torch.float16)
    start_step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"])
        print(f"Resumed from step {start_step}")

    if train_config.compile_model and hasattr(torch, "compile"):
        print("Compiling model...")
        train_model = torch.compile(model)
    else:
        train_model = model

    train_data = TokenBatcher(train_config.data_dir, "train", model_config.context_length, train_config.seed)
    val_data = TokenBatcher(train_config.data_dir, "val", model_config.context_length, train_config.seed + 1)
    output_dir = Path(train_config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(config_as_dict(model_config, train_config), handle, ensure_ascii=False, indent=2)
    with (output_dir / "architecture.json").open("w", encoding="utf-8") as handle:
        json.dump({**asdict(model_config), "parameter_count": actual}, handle, ensure_ascii=False, indent=2)

    log_path = output_dir / "training_log.csv"
    new_log = not log_path.exists() or start_step == 0
    log_handle = log_path.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(log_handle, fieldnames=("step", "train_loss", "val_loss", "learning_rate", "seconds", "gpu_gb"))
    if new_log:
        writer.writeheader()

    model.train()
    optimizer.zero_grad(set_to_none=True)
    try:
        for step in range(start_step, train_config.max_steps):
            started = time.perf_counter()
            accumulated_loss = 0.0
            for _ in range(train_config.gradient_accumulation_steps):
                x, y = train_data.get_batch(train_config.micro_batch_size, device)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                    _, loss = train_model(x, y)
                    scaled_loss = loss / train_config.gradient_accumulation_steps
                scaler.scale(scaled_loss).backward()
                accumulated_loss += float(loss.detach()) / train_config.gradient_accumulation_steps

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
            rate = learning_rate(
                step,
                train_config.max_steps,
                train_config.warmup_steps,
                train_config.learning_rate,
                train_config.min_learning_rate,
            )
            for group in optimizer.param_groups:
                group["lr"] = rate
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            elapsed = time.perf_counter() - started
            validation_loss = ""
            completed_step = step + 1
            if completed_step % train_config.eval_interval == 0 or completed_step == 1:
                validation_loss = evaluate(
                    model,
                    val_data,
                    train_config.eval_batches,
                    train_config.micro_batch_size,
                    device,
                    amp_dtype,
                )
            gpu_gb = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
            writer.writerow(
                {
                    "step": completed_step,
                    "train_loss": f"{accumulated_loss:.6f}",
                    "val_loss": f"{validation_loss:.6f}" if validation_loss != "" else "",
                    "learning_rate": f"{rate:.8f}",
                    "seconds": f"{elapsed:.3f}",
                    "gpu_gb": f"{gpu_gb:.3f}",
                }
            )
            log_handle.flush()
            if completed_step % train_config.log_interval == 0:
                val_text = f", val={validation_loss:.4f}" if validation_loss != "" else ""
                print(
                    f"step {completed_step}/{train_config.max_steps}: "
                    f"train={accumulated_loss:.4f}{val_text}, lr={rate:.2e}, {elapsed:.1f}s, peak={gpu_gb:.2f}GiB"
                )
            if completed_step % train_config.save_interval == 0 or completed_step == train_config.max_steps:
                save_checkpoint(
                    output_dir / "checkpoint_latest.pt",
                    model,
                    optimizer,
                    completed_step,
                    model_config,
                    train_config,
                )
    finally:
        log_handle.close()


if __name__ == "__main__":
    main()

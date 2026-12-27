import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.attention import SDPBackend, sdpa_kernel


def _base_model(model):
    return model._orig_mod if hasattr(model, "_orig_mod") else model


def load_weights(model, path, device):
    state = torch.load(path, map_location=device)
    state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    model.load_state_dict(state)


def save_weights(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(_base_model(model).state_dict(), path)


def save_checkpoint(
    path,
    model,
    optim,
    step,
    lr,
    loss,
    max_steps,
    log_steps,
    min_lr,
    max_lr,
    warm_up_steps,
    dataset_name,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "step": step,
        "lr": lr,
        "loss": loss.detach().cpu() if isinstance(loss, torch.Tensor) else loss,
        "model_state_dict": _base_model(model).state_dict(),
        "optimizer_state_dict": optim.state_dict(),
        "rng_state": torch.get_rng_state(),
        "cuda_rng_state": (
            [state.cpu() for state in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else None
        ),
        "max_steps": max_steps,
        "log_steps": log_steps,
        "min_lr": min_lr,
        "max_lr": max_lr,
        "warm_up_steps": warm_up_steps,
        "dataset_name": dataset_name,
    }
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, tmp_path)
    tmp_path.replace(path)


def load_checkpoint(path, model, optim, dataset_name=None):
    checkpoint = torch.load(path, map_location="cpu")
    if dataset_name is not None and checkpoint.get("dataset_name") not in (
        None,
        dataset_name,
    ):
        print(
            f"Checkpoint {path} is for {checkpoint.get('dataset_name')}, "
            f"starting fresh for {dataset_name}"
        )
        return None
    _base_model(model).load_state_dict(checkpoint["model_state_dict"])
    optim.load_state_dict(checkpoint["optimizer_state_dict"])
    torch.set_rng_state(checkpoint["rng_state"])
    if checkpoint.get("cuda_rng_state") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(
            [state.cpu() for state in checkpoint["cuda_rng_state"]]
        )
    return checkpoint


def get_lr(steps, max_steps, min_lr, max_lr, warm_up_steps):
    if steps < warm_up_steps:
        return max_lr * ((steps + 1) / warm_up_steps)
    if steps > max_steps:
        return min_lr

    progress = (steps - warm_up_steps) / (max_steps - warm_up_steps)
    range_ = max_lr - min_lr
    return min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * range_


def train(
    model,
    optim,
    batch_fn,
    split_,
    data_config,
    max_steps,
    log_steps,
    min_lr,
    max_lr,
    warm_up_steps,
    checkpoint_path,
    dataset_name,
    resume_path=None,
):
    loss = torch.zeros(1)
    start_step = 0
    if resume_path is not None:
        checkpoint = load_checkpoint(resume_path, model, optim, dataset_name)
        if checkpoint is not None:
            start_step = checkpoint["step"]
            loss = checkpoint.get("loss", loss)
            print(f"Resumed training from {resume_path} at step {start_step}")

    start = time.perf_counter()
    for steps in range(start_step, max_steps):
        lr = get_lr(steps, max_steps, min_lr, max_lr, warm_up_steps)
        for g in optim.param_groups:
            g["lr"] = lr
        if steps % log_steps == 0:
            torch.cuda.synchronize()
            elapsed_time_s = time.perf_counter() - start
            start = time.perf_counter()
            print(
                steps / log_steps,
                max_steps / log_steps,
                loss.item(),
                (elapsed_time_s / 60),
            )
            save_checkpoint(
                checkpoint_path,
                model,
                optim,
                steps,
                lr,
                loss,
                max_steps,
                log_steps,
                min_lr,
                max_lr,
                warm_up_steps,
                dataset_name,
            )
        xb, yb = batch_fn(split_, data_config)
        with (
            sdpa_kernel(SDPBackend.FLASH_ATTENTION),
            torch.autocast(device_type="cuda", dtype=torch.bfloat16),
        ):
            logits, loss = model(xb, yb)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()

    lr = optim.param_groups[0]["lr"]
    save_checkpoint(
        checkpoint_path,
        model,
        optim,
        max_steps,
        lr,
        loss,
        max_steps,
        log_steps,
        min_lr,
        max_lr,
        warm_up_steps,
        dataset_name,
    )
    return loss

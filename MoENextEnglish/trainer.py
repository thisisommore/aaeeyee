import math
import time

import torch
import torch.nn as nn
from torch.nn.attention import SDPBackend, sdpa_kernel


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
):
    loss = torch.zeros(1)
    start = time.perf_counter()
    for steps in range(max_steps):
        lr = get_lr(steps, max_steps, min_lr, max_lr, warm_up_steps)
        for g in optim.param_groups:
            g["lr"] = lr
        xb, yb = batch_fn(split_, data_config)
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

        with (
            sdpa_kernel(SDPBackend.FLASH_ATTENTION),
            torch.autocast(device_type="cuda", dtype=torch.bfloat16),
        ):
            logits, loss = model(xb, yb)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
    return loss

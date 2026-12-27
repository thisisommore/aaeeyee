from pathlib import Path

import torch
from arch import LLM
from config import (
    CHECKPOINT_PATH,
    CHECKPOINT_PATHS,
    LATEST_WEIGHTS_PATH,
    LOAD_WEIGHTS,
    LOAD_WEIGHTS_PATH,
    RESUME_CHECKPOINT_PATH,
    RESUME_TRAINING,
    TRAIN_DATASETS,
    data_config,
    device,
    enc,
    log_steps,
    log_steps_for_convo_train,
    max_lr,
    max_steps,
    max_steps_for_convo_train,
    min_lr,
    model_config,
    vocab_size,
    warm_up_steps,
)
from data import (
    get_batch,
    get_batch_convo,
    load_finewiki,
    load_soda,
    load_stories,
)
from trainer import load_weights, save_weights, train

llm = LLM(vocab_size, model_config)
llm = llm.to(device)
if LOAD_WEIGHTS:
    load_weights(llm, LOAD_WEIGHTS_PATH, device)
    print(f"Loaded weights from {LOAD_WEIGHTS_PATH}")
torch.set_float32_matmul_precision("high")
llm.compile()

print(device)

genration = llm.generate(torch.zeros((1, 1), dtype=torch.long, device=device), 118)
print(enc.decode(genration[0].tolist()))

optim = llm.otims()

dataset_configs = {
    "stories": (load_stories, get_batch, max_steps, log_steps),
    "soda": (
        load_soda,
        get_batch_convo,
        max_steps_for_convo_train,
        log_steps_for_convo_train,
    ),
    "finewiki": (load_finewiki, get_batch, max_steps, log_steps),
}

for dataset_name in TRAIN_DATASETS:
    load_data, batch_fn, steps, log_every = dataset_configs[dataset_name]
    data = load_data()
    resume_path = None
    if RESUME_TRAINING:
        candidate = RESUME_CHECKPOINT_PATH or CHECKPOINT_PATH
        if Path(candidate).exists():
            resume_path = candidate
    loss = train(
        llm,
        optim,
        batch_fn,
        data,
        data_config,
        steps,
        log_every,
        min_lr,
        max_lr,
        warm_up_steps,
        checkpoint_path=CHECKPOINT_PATH,
        dataset_name=dataset_name,
        resume_path=resume_path,
    )
    print(loss)
    save_weights(llm, CHECKPOINT_PATHS[dataset_name])
    save_weights(llm, LATEST_WEIGHTS_PATH)

inputs = torch.tensor(enc.encode("He said", disallowed_special=()), device=device).view(
    1, -1
)
genration = llm.generate(inputs, 100)
print(len(genration[0]))
print(enc.decode(genration[0].tolist()))

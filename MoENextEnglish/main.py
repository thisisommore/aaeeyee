import math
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
    RESULTS_DIR,
    TRAIN_DATASETS,
    data_config,
    device,
    enc,
    eot_token_id,
    eot_token_sequence,
    log_steps,
    log_steps_for_convo_train,
    log_steps_for_smoltalk,
    max_lr,
    max_steps,
    max_steps_for_convo_train,
    min_lr,
    model_config,
    smoltalk_passes,
    vocab_size,
    warm_up_steps,
)
from data import (
    encode_soda_prompt,
    get_batch,
    get_batch_convo,
    load_finewiki,
    load_smoltalk,
    load_soda,
    load_stories,
)
from trainer import save_weights, train

llm = LLM(vocab_size, model_config)
llm = llm.to(device)
torch.set_float32_matmul_precision("high")
llm.compile()

print(device)
optim = llm.otims()

SPECIAL_TOKENS = ("<|endoftext|>", "[USER]", "[AI]")


def generate_for_log():
    model = llm._orig_mod if hasattr(llm, "_orig_mod") else llm
    inputs = torch.tensor(
        encode_soda_prompt("How are you", enc), dtype=torch.long, device=device
    ).view(1, -1)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            generation = model.generate(
                inputs,
                100,
                eos_token_id=eot_token_id,
                stop_sequences=[eot_token_sequence],
            )
    finally:
        model.train(was_training)
    response = enc.decode(generation[0, inputs.shape[1] :].tolist())
    for token in SPECIAL_TOKENS:
        response = response.replace(token, "")
    return response.strip()


dataset_configs = {
    "stories": (load_stories, get_batch, max_steps, log_steps),
    "soda": (
        load_soda,
        get_batch_convo,
        max_steps_for_convo_train,
        log_steps_for_convo_train,
    ),
    "finewiki": (load_finewiki, get_batch, max_steps, log_steps),
    "smoltalk": (
        load_smoltalk,
        get_batch_convo,
        None,
        log_steps_for_smoltalk,
    ),
}

weights_ready = False
for dataset_name in TRAIN_DATASETS:
    load_data, batch_fn, steps, log_every = dataset_configs[dataset_name]
    data = load_data()
    if steps is None:
        steps = math.ceil(
            len(data) / data_config.batch_size * smoltalk_passes
        )
    print(f"Training on {dataset_name}: {len(data)} examples, {steps} steps")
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
        log_path=Path(RESULTS_DIR) / f"{dataset_name}.json",
        sample_fn=generate_for_log,
        fallback_weights_path=(
            LOAD_WEIGHTS_PATH if LOAD_WEIGHTS and not weights_ready else None
        ),
    )
    weights_ready = True
    print(loss)
    save_weights(llm, CHECKPOINT_PATHS[dataset_name])
    save_weights(llm, LATEST_WEIGHTS_PATH)

inputs = torch.tensor(
    encode_soda_prompt("He said", enc), dtype=torch.long, device=device
).view(1, -1)
genration = llm.generate(
    inputs,
    100,
    eos_token_id=eot_token_id,
    stop_sequences=[eot_token_sequence],
)
print(len(genration[0]))
print(enc.decode(genration[0].tolist()))

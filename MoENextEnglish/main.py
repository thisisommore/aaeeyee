import torch
from arch import LLM
from config import (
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
    load_soda,
    load_stories,
)
from trainer import train

data = load_stories()

print(device)


xs, ys = get_batch(data, data_config)
print(ys.shape)

# LLM works starts

llm = LLM(vocab_size, model_config)
llm = llm.to(device)
torch.set_float32_matmul_precision("high")
llm.compile()

genration = llm.generate(torch.zeros((1, 1), dtype=torch.long, device=device), 118)
print(enc.decode(genration[0].tolist()))

optim = llm.otims()

loss = train(
    llm,
    optim,
    get_batch,
    data,
    data_config,
    max_steps,
    log_steps,
    min_lr,
    max_lr,
    warm_up_steps,
)
print(loss)

torch.save(llm.state_dict(), "llm_tiny_and_simple_stories.pth")

inputs = torch.tensor(enc.encode("He said", disallowed_special=()), device=device).view(
    1, -1
)
genration = llm.generate(inputs, 100)
print(len(genration[0]))
print(enc.decode(genration[0].tolist()))

SODA = load_soda()

loss = train(
    llm,
    optim,
    get_batch_convo,
    SODA,
    data_config,
    max_steps_for_convo_train,
    log_steps_for_convo_train,
    min_lr,
    max_lr,
    warm_up_steps,
)

torch.save(llm.state_dict(), "llm_tiny_and_simple_stories_SODA.pth")

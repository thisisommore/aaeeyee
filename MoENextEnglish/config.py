import tiktoken
import torch

from arch import ModelConfig
from data import DataConfig


enc = tiktoken.get_encoding("gpt2")
vocab_size = enc.n_vocab
vocab_size = 50304

block_size = 64

batch_size = 64
split = 0.2
blocks_n = 12
n_embd = 768
heads_n = 4
dropout = 0.2
log_steps = 1000
max_steps = 100000
device = "cuda" if torch.cuda.is_available() else "cpu"

min_lr = 6e-5
max_lr = 6e-4
warm_up_steps = 715

max_steps_for_convo_train = 1000
log_steps_for_convo_train = 10

data_config = DataConfig(
    enc=enc,
    block_size=block_size,
    batch_size=batch_size,
    device=device,
)
model_config = ModelConfig(
    n_embd=n_embd,
    heads_n=heads_n,
    dropout=dropout,
    block_size=block_size,
    blocks_n=blocks_n,
    device=device,
    min_lr=min_lr,
)

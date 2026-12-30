import tiktoken
import torch
from arch import ModelConfig
from data import DataConfig

# Datasets to train on, in order.
# Options: "stories" (TinyStories + SimpleStories), "soda", "finewiki", "smoltalk"
TRAIN_DATASETS = ["smoltalk"]

# Load existing weights before training instead of starting from scratch.
LOAD_WEIGHTS = True
LOAD_WEIGHTS_PATH = "out/llm_finewiki.pth"

# Output paths for checkpoints.
OUT_DIR = "out"
RESULTS_DIR = f"{OUT_DIR}/results"
LATEST_WEIGHTS_PATH = f"{OUT_DIR}/weights.pth"
CHECKPOINT_PATHS = {
    "stories": f"{OUT_DIR}/llm_tiny_and_simple_stories.pth",
    "soda": f"{OUT_DIR}/llm_tiny_and_simple_stories_SODA.pth",
    "finewiki": f"{OUT_DIR}/llm_finewiki.pth",
    "smoltalk": f"{OUT_DIR}/llm_smoltalk.pth",
}

# Full training checkpoint saved every log step (model, optimizer, RNG, lr, step).
CHECKPOINT_DIR = f"{OUT_DIR}/checkpoints"
CHECKPOINT_PATH = f"{CHECKPOINT_DIR}/checkpoint.pt"
RESUME_TRAINING = True
# Set to a path to force a specific checkpoint, or None to use CHECKPOINT_PATH.
RESUME_CHECKPOINT_PATH = None

enc = tiktoken.get_encoding("gpt2")
vocab_size = enc.n_vocab
vocab_size = 50304
eot_token_id = enc.eot_token
# SODA data currently uses the literal "<|endoftext|>" string tokenized as
# ordinary tokens, so stop on both the special token id and that sequence.
eot_token_sequence = enc.encode_ordinary(enc.decode([eot_token_id]))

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

# Filtered smoltalk has ~26.6k rows; batch_size 64 => ~416 steps/pass.
# Sampling is random with replacement, so ~12 passes (~5000 steps) is needed
# to see essentially the entire filtered dataset.
max_steps_for_convo_train = 5000
log_steps_for_convo_train = 100

# Smoltalk steps are computed from its filtered size and this many passes.
smoltalk_passes = 12
log_steps_for_smoltalk = 1000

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

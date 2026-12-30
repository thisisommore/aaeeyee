import torch
from arch import LLM
from config import (
    device,
    enc,
    eot_token_id,
    eot_token_sequence,
    model_config,
    vocab_size,
)
from data import encode_soda_prompt

# MODEL_PATH = "out/weights.pth"
# MODEL_PATH = "out/llm_smoltalk.pth"
MODEL_PATH = "out/checkpoints/checkpoint.pt"
MAX_TOKENS = 100
SPECIAL_TOKENS = ("<|endoftext|>", "[USER]", "[AI]")


llm = LLM(vocab_size, model_config)
checkpoint = torch.load(MODEL_PATH, map_location="cpu")
if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    print(
        f"Loaded checkpoint: dataset={checkpoint.get('dataset_name')} "
        f"step={checkpoint.get('step')} loss={checkpoint.get('loss')}"
    )
    state = checkpoint["model_state_dict"]
else:
    state = checkpoint
state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
llm.load_state_dict(state)
del checkpoint, state
llm = llm.to(device)
llm.eval()
torch.set_float32_matmul_precision("high")

while True:
    print("Input :- ", end="")
    prompt = input("")
    if prompt.strip().lower() in {"exit", "quit"}:
        break
    if not prompt:
        continue

    inputs = torch.tensor(
        encode_soda_prompt(prompt, enc), dtype=torch.long, device=device
    ).view(1, -1)
    genration = llm.generate(
        inputs,
        MAX_TOKENS,
        eos_token_id=eot_token_id,
        stop_sequences=[eot_token_sequence],
    )
    response = enc.decode(genration[0, inputs.shape[1] :].tolist())
    for token in SPECIAL_TOKENS:
        response = response.replace(token, "")
    print(">")
    print(response.strip())

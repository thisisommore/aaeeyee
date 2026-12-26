import torch
from arch import LLM
from config import device, enc, model_config, vocab_size

# MODEL_PATH = "out/llm_tiny_and_simple_stories.pth"
MODEL_PATH = "out/llm_tiny_and_simple_stories_SODA.pth"
MAX_TOKENS = 100


llm = LLM(vocab_size, model_config)
llm.load_state_dict(torch.load(MODEL_PATH, map_location=device))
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
        enc.encode(prompt, disallowed_special=()), device=device
    ).view(1, -1)
    genration = llm.generate(inputs, MAX_TOKENS)
    print(">")
    print(enc.decode(genration[0].tolist()))

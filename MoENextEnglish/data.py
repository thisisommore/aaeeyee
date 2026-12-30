import os
from dataclasses import dataclass
from pathlib import Path

import pyarrow.dataset as ds
import pyarrow.parquet as pq
import torch
from datasets import concatenate_datasets, load_dataset

SMOLTALK_DIR = "/home/om/Downloads/datasets/smol-smoltalk/data"


@dataclass
class DataConfig:
    enc: object
    block_size: int
    batch_size: int
    device: str


def load_stories():
    simpleStories = lambda a: (
        f"/home/om/Downloads/datasets/SimpleStories/data/train-0000{a}-of-00007.parquet"
    )
    file_paths = [simpleStories(i) for i in range(6)]
    simpleStories = load_dataset(
        "parquet", data_files=file_paths, split="train"
    ).select_columns(["story"])

    tinyStories = [
        str(f)
        for f in Path("/home/om/Downloads/datasets/TinyStories/data/").iterdir()
        if f.is_file()
    ]
    tinyStories = load_dataset(
        "parquet", data_files=tinyStories, split="train"
    ).select_columns(["text"])
    tinyStories = tinyStories.rename_column("text", "story")
    data = concatenate_datasets([simpleStories, tinyStories]).shuffle()["story"]
    return data


def inspect_soda():
    soda = lambda: f"/home/om/Downloads/datasets/SODA/train.parquet"
    print(pq.read_schema(soda()).names)
    load_dataset("parquet", data_files=[soda()], split="train")
    print()


def load_soda():
    SODAs = "/home/om/Downloads/datasets/SODA/train.parquet"
    SODA = load_dataset("parquet", data_files=SODAs, split="train")["dialogue"]
    return SODA


def load_finewiki():
    file_paths = sorted(
        str(f)
        for f in Path("/home/om/Downloads/finewiki/data/enwiki/").glob("*.parquet")
    )
    finewiki = load_dataset(
        "parquet", data_files=file_paths, split="train"
    ).select_columns(["text"])
    return finewiki["text"]


def load_smoltalk():
    file_paths = sorted(str(f) for f in Path(SMOLTALK_DIR).glob("train-*.parquet"))
    dataset = ds.dataset(file_paths, format="parquet")
    table = dataset.to_table(columns=["messages"])

    dialogues = []
    for row in table.to_pylist():
        messages = row["messages"]
        if not messages or len(messages) % 2 != 0:
            continue
        roles = [m["role"] for m in messages]
        expected_roles = [
            "user" if i % 2 == 0 else "assistant" for i in range(len(roles))
        ]
        if roles != expected_roles:
            continue

        texts = [m["content"].strip() for m in messages]
        if any(not text for text in texts):
            continue
        dialogues.append(texts)

    return dialogues


def get_str_from_soda(ssda, enc):
    turn = "[USER]"
    r = ""
    for i in ssda:
        r += turn + i + enc.decode([enc.eot_token])
        turn = "[AI]" if turn == "[USER]" else "[USER]"
    return r


def encode_soda_prompt(user_message, enc):
    eot = enc.decode([enc.eot_token])
    return enc.encode_ordinary(f"[USER]{user_message}{eot}") + enc.encode_ordinary(
        "[AI]"
    )


def get_batch(split_, config):
    enc = config.enc
    block_size = config.block_size
    batch_size = config.batch_size
    device = config.device

    stories_index = torch.randint(len(split_), (batch_size,))
    splits = split_[stories_index]
    splits = enc.encode_ordinary_batch(splits, num_threads=os.cpu_count())
    for i, s in enumerate(splits):
        if len(s) < block_size + 1:
            e = (block_size + 1) - len(s)
            splits[i] = splits[i] + ([enc.eot_token] * e)
    splits_idx = [torch.randint(len(j) - block_size, (1,)) for j in splits]
    splits = [splits[iis][d : d + block_size] for iis, d in enumerate(splits_idx)]
    # ["ello","axwell"]
    splits = torch.stack([torch.tensor(s, device=device) for s in splits])
    xs = splits[:, :-1].contiguous()
    ys = splits[:, 1:].contiguous()
    return xs, ys


def get_soda_tokens(ssda, enc):
    eot = enc.decode([enc.eot_token])
    tokens = []
    target_mask = []
    for i, utterance in enumerate(ssda):
        is_ai = i % 2 == 1
        marker = "[AI]" if is_ai else "[USER]"
        turn_tokens = enc.encode_ordinary(marker + utterance + eot)
        tokens.extend(turn_tokens)
        target_mask.extend([is_ai] * len(turn_tokens))
    return tokens, target_mask


def get_batch_convo(split_, config):
    enc = config.enc
    block_size = config.block_size
    batch_size = config.batch_size
    device = config.device

    xs = []
    ys = []
    for _ in range(batch_size):
        while True:
            dialogue = split_[torch.randint(len(split_), (1,)).item()]
            tokens, target_mask = get_soda_tokens(dialogue, enc)
            ai_positions = [
                i for i in range(1, len(target_mask)) if target_mask[i]
            ]
            if ai_positions:
                break

        if len(tokens) < block_size + 1:
            pad = (block_size + 1) - len(tokens)
            tokens.extend([enc.eot_token] * pad)
            target_mask.extend([False] * pad)

        max_start = len(tokens) - block_size - 1
        ai_pos = ai_positions[torch.randint(len(ai_positions), (1,)).item()]
        low = max(0, ai_pos - block_size)
        high = min(max_start, ai_pos - 1)
        start = torch.randint(low, high + 1, (1,)).item()

        window = tokens[start : start + block_size + 1]
        window_mask = target_mask[start : start + block_size + 1]
        xs.append(window[:-1])
        ys.append(
            [
                token if is_target else -100
                for token, is_target in zip(window[1:], window_mask[1:])
            ]
        )

    xs = torch.tensor(xs, dtype=torch.long, device=device)
    ys = torch.tensor(ys, dtype=torch.long, device=device)
    return xs, ys

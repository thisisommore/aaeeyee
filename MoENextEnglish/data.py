import os
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
import torch
from datasets import concatenate_datasets, load_dataset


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


def get_str_from_soda(ssda, enc):
    turn = "[USER]"
    r = ""
    for i in ssda:
        r += turn + i + enc.decode([enc.eot_token])
        turn = "[AI]" if turn == "[USER]" else "[USER]"
    return r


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


def get_batch_convo(split_, config):
    enc = config.enc
    block_size = config.block_size
    batch_size = config.batch_size
    device = config.device

    stories_index = torch.randint(len(split_), (batch_size,))
    splits = split_[stories_index]
    splits = [get_str_from_soda(s, enc) for s in splits]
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

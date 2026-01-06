#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
from typing import Any, Dict, List, Tuple

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer


def require_file(path: str) -> None:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing required file: {path}")


def validate_sst2(df: pd.DataFrame, name: str, require_label: bool = True) -> None:
    if "sentence" not in df.columns:
        raise ValueError(f"{name} missing 'sentence' column")
    if require_label and "label" not in df.columns:
        raise ValueError(f"{name} missing 'label' column")

    if require_label:
        df["label"] = df["label"].astype(int)
        if not df["label"].isin([0, 1]).all():
            raise ValueError(f"{name} contains labels outside 0/1")


def load_sst2_splits(cfg: dict) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_path = os.path.join(cfg["data_dir"], "train.tsv")
    dev_path = os.path.join(cfg["data_dir"], "dev.tsv")
    test_path = os.path.join(cfg["data_dir"], "test.tsv")

    require_file(train_path)
    require_file(dev_path)
    require_file(test_path)

    train_df_full = pd.read_csv(train_path, sep="\t")
    dev_df = pd.read_csv(dev_path, sep="\t")
    test_df_raw = pd.read_csv(test_path, sep="\t")

    validate_sst2(train_df_full, "train.tsv", require_label=True)
    validate_sst2(dev_df, "dev.tsv", require_label=True)

    if "label" in test_df_raw.columns:
        validate_sst2(test_df_raw, "test.tsv", require_label=True)
        train_df = train_df_full
        test_df = test_df_raw
    else:
        train_df, test_df = train_test_split(
            train_df_full,
            test_size=0.1,
            random_state=cfg["seed"],
            stratify=train_df_full["label"]
        )

    return train_df, dev_df, test_df


class SST2Dataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.texts = df["sentence"].astype(str).tolist()
        self.labels = df["label"].astype(int).tolist()

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {"text": self.texts[idx], "label": self.labels[idx]}


def make_tokenizer(cfg: dict):
    return AutoTokenizer.from_pretrained(cfg["model_name"])


def make_collate_fn(tokenizer, cfg: dict):
    def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        texts = [b["text"] for b in batch]
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)

        padding_mode = "max_length" if cfg.get("use_fixed_padding", False) else True

        enc = tokenizer(
            texts,
            truncation=True,
            padding=padding_mode,
            max_length=cfg["max_len"],
            return_tensors="pt"
        )

        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": labels
        }

    return collate_fn


def make_loaders(train_df, val_df, test_df, tokenizer, cfg: dict):
    collate_fn = make_collate_fn(tokenizer, cfg)

    train_loader = DataLoader(
        SST2Dataset(train_df),
        batch_size=cfg["train_batch_size"],
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=cfg["num_workers"]
    )

    val_loader = DataLoader(
        SST2Dataset(val_df),
        batch_size=cfg["eval_batch_size"],
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=cfg["num_workers"]
    )

    test_loader = DataLoader(
        SST2Dataset(test_df),
        batch_size=cfg["eval_batch_size"],
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=cfg["num_workers"]
    )

    return train_loader, val_loader, test_loader


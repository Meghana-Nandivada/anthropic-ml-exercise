#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import argparse
import os
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from tqdm import tqdm

from part1_implementation.data import load_sst2_splits, make_tokenizer, make_loaders
from part1_implementation.model import load_model


def load_weights(model: torch.nn.Module, ckpt_path: str, device: torch.device) -> None:
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])


def evaluate(model: torch.nn.Module, loader, device: torch.device) -> Tuple[float, float, float]:
    model.eval()
    losses: List[float] = []
    preds_all: List[int] = []
    labels_all: List[int] = []

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            losses.append(float(out.loss.item()))
            preds = torch.argmax(out.logits, dim=-1).detach().cpu().numpy().tolist()
            preds_all.extend(preds)
            labels_all.extend(batch["labels"].detach().cpu().numpy().tolist())

    avg_loss = float(np.mean(losses)) if losses else 0.0
    acc = float(accuracy_score(labels_all, preds_all))
    f1 = float(f1_score(labels_all, preds_all))
    return avg_loss, acc, f1


def collect_probs_preds_labels(model: torch.nn.Module, loader, device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    probs_list: List[np.ndarray] = []
    preds_all: List[int] = []
    labels_all: List[int] = []

    with torch.no_grad():
        for batch in loader:
            batch_dev = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch_dev)
            probs = torch.softmax(out.logits, dim=-1).detach().cpu().numpy()
            preds = probs.argmax(axis=1)

            probs_list.append(probs)
            preds_all.extend(preds.tolist())
            labels_all.extend(batch["labels"].detach().cpu().numpy().tolist())

    return np.concatenate(probs_list, axis=0), np.array(preds_all), np.array(labels_all)


def main(config_path: str, checkpoint_path: str) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df, val_df, test_df = load_sst2_splits(cfg)
    tokenizer = make_tokenizer(cfg)
    _, val_loader, test_loader = make_loaders(train_df, val_df, test_df, tokenizer, cfg)

    model = load_model(cfg, device)
    load_weights(model, checkpoint_path, device)

    val_loss, val_acc, val_f1 = evaluate(model, val_loader, device)
    test_loss, test_acc, test_f1 = evaluate(model, test_loader, device)

    val_ppl = float(np.exp(val_loss))
    test_ppl = float(np.exp(test_loss))

    print("Validation loss:", round(val_loss, 4), "acc:", round(val_acc, 4), "f1:", round(val_f1, 4), "perplexity:", round(val_ppl, 4))
    print("Test loss:", round(test_loss, 4), "acc:", round(test_acc, 4), "f1:", round(test_f1, 4), "perplexity:", round(test_ppl, 4))

    probs_val, preds_val, labels_val = collect_probs_preds_labels(model, val_loader, device)

    cm = confusion_matrix(labels_val, preds_val)
    print("Confusion matrix (val):")
    print(cm)
    print(classification_report(labels_val, preds_val, target_names=["neg", "pos"]))

    val_texts = val_df["sentence"].astype(str).tolist()
    conf = probs_val.max(axis=1)
    wrong_idx = np.where(preds_val != labels_val)[0]
    wrong_sorted = wrong_idx[np.argsort(-conf[wrong_idx])]

    print("Top confident wrong predictions:")
    for i in wrong_sorted[:10]:
        print("Index:", int(i))
        print("Confidence:", round(float(conf[i]), 4))
        print("True:", int(labels_val[i]), "Pred:", int(preds_val[i]))
        print("Probs:", np.round(probs_val[i], 4))
        print("Text:", val_texts[i])
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="part1_implementation/config.yaml")
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/best_model.pt")
    args = parser.parse_args()
    main(args.config, args.checkpoint)


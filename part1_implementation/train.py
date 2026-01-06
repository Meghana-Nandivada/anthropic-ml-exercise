#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import argparse
import os
import random
import time
from typing import List, Tuple

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, f1_score

from part1_implementation.data import load_sst2_splits, make_tokenizer, make_loaders
from part1_implementation.model import load_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dirs(cfg: dict) -> None:
    os.makedirs(cfg["output_dir"], exist_ok=True)
    os.makedirs(os.path.join(cfg["output_dir"], "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(cfg["output_dir"], "figures"), exist_ok=True)
    os.makedirs("runs", exist_ok=True)


def save_checkpoint(path: str, model, optimizer, scheduler, epoch: int, best_f1: float) -> None:
    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "epoch": epoch,
        "best_f1": best_f1
    }, path)


def load_checkpoint(path: str, model, optimizer, scheduler, device: torch.device) -> Tuple[int, float]:
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    scheduler.load_state_dict(ckpt["scheduler_state"])
    return int(ckpt["epoch"]), float(ckpt["best_f1"])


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


def main(config_path: str) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ensure_dirs(cfg)
    set_seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df, val_df, test_df = load_sst2_splits(cfg)
    tokenizer = make_tokenizer(cfg)
    train_loader, val_loader, test_loader = make_loaders(train_df, val_df, test_df, tokenizer, cfg)

    model = load_model(cfg, device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"]
    )

    total_steps = cfg["epochs"] * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(cfg["warmup_ratio"] * total_steps),
        num_training_steps=total_steps
    )

    run_dir = os.path.join("runs", cfg["run_name"])
    writer = SummaryWriter(log_dir=run_dir)

    best_ckpt_path = os.path.join(cfg["output_dir"], "checkpoints", "best_model.pt")
    last_ckpt_path = os.path.join(cfg["output_dir"], "checkpoints", "last_model.pt")

    start_epoch = 0
    best_f1 = -1.0

    resume_path = str(cfg.get("resume_checkpoint", "")).strip()
    if resume_path:
        if not os.path.exists(resume_path):
            raise FileNotFoundError(f"resume_checkpoint not found: {resume_path}")
        start_epoch, best_f1 = load_checkpoint(resume_path, model, optimizer, scheduler, device)

    bad_epochs = 0
    total_start = time.time()

    for epoch in range(start_epoch + 1, cfg["epochs"] + 1):
        epoch_start = time.time()

        model.train()
        train_losses: List[float] = []

        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{cfg['epochs']}"):
            batch = {k: v.to(device) for k, v in batch.items()}

            optimizer.zero_grad(set_to_none=True)
            out = model(**batch)
            loss = out.loss
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()
            scheduler.step()

            train_losses.append(float(loss.item()))

        train_loss = float(np.mean(train_losses)) if train_losses else 0.0
        val_loss, val_acc, val_f1 = evaluate(model, val_loader, device)

        epoch_time = time.time() - epoch_start
        total_time = time.time() - total_start

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("acc/val", val_acc, epoch)
        writer.add_scalar("f1/val", val_f1, epoch)
        writer.add_scalar("time/epoch_sec", epoch_time, epoch)
        writer.add_scalar("time/total_sec", total_time, epoch)

        save_checkpoint(last_ckpt_path, model, optimizer, scheduler, epoch, best_f1)

        if val_f1 > best_f1:
            best_f1 = val_f1
            bad_epochs = 0
            save_checkpoint(best_ckpt_path, model, optimizer, scheduler, epoch, best_f1)
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["patience"]:
                break

    writer.close()

    val_loss, val_acc, val_f1 = evaluate(model, val_loader, device)
    test_loss, test_acc, test_f1 = evaluate(model, test_loader, device)

    print("Runs:", run_dir)
    print("Best checkpoint:", best_ckpt_path)
    print("Last checkpoint:", last_ckpt_path)
    print("Validation loss:", round(val_loss, 4), "acc:", round(val_acc, 4), "f1:", round(val_f1, 4))
    print("Test loss:", round(test_loss, 4), "acc:", round(test_acc, 4), "f1:", round(test_f1, 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="part1_implementation/config.yaml")
    args = parser.parse_args()
    main(args.config)


#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
import math
import time
import random
from dataclasses import dataclass
from typing import Iterable, Tuple, Optional, Dict

import numpy as np
import torch
import torch.nn as nn


# Best practices
def set_seed(seed: int = 42, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@dataclass
class TrainConfig:
    epochs: int = 10
    lr: float = 3e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    log_every: int = 50
    eval_every: int = 500
    use_amp: bool = True
    warmup_steps: int = 500
    total_steps: Optional[int] = None  # set if known
    save_dir: str = "./checkpoints"
    seed: int = 42
    deterministic: bool = False
    use_compile: bool = False


class TransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        max_seq_len: int,
        dropout: float = 0.1,
        pad_id: int = 0,
        tie_weights: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.pad_id = pad_id
        self.max_seq_len = max_seq_len

        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        if tie_weights:
            self.lm_head.weight = self.token_emb.weight

        self._mask_cache: Dict[int, torch.Tensor] = {}

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        m = self._mask_cache.get(seq_len)
        if m is None or m.device != device:
            mask = torch.full((seq_len, seq_len), float("-inf"), device=device)
            mask = torch.triu(mask, diagonal=1)
            self._mask_cache[seq_len] = mask
            return mask
        return m

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if x.dtype != torch.long:
            raise TypeError(f"x must be torch.long token IDs, got {x.dtype}")

        bsz, seq_len = x.shape
        if seq_len > self.max_seq_len:
            raise ValueError(f"seq_len={seq_len} exceeds max_seq_len={self.max_seq_len}")

        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.bool()

        device = x.device
        pos = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, seq_len)

        h = self.token_emb(x) * math.sqrt(self.d_model) + self.pos_emb(pos)
        attn_mask = self._causal_mask(seq_len, device)

        h = self.transformer(h, mask=attn_mask, src_key_padding_mask=key_padding_mask)
        h = self.ln_f(h)
        return self.lm_head(h)


# Scheduler (warmup + cosine)
def lr_schedule(step: int, base_lr: float, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return base_lr * (step / max(1, warmup_steps))
    # cosine decay after warmup
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


# Eval
@torch.no_grad()
def evaluate(model: nn.Module, data: Iterable, pad_id: int, device: torch.device) -> Tuple[float, float]:
    model.eval()
    loss_fn = nn.CrossEntropyLoss(ignore_index=pad_id)

    total_loss = 0.0
    total_tokens = 0

    for batch in data:
        if len(batch) == 2:
            inputs, targets = batch
            key_padding_mask = (inputs == pad_id)
        else:
            inputs, targets, key_padding_mask = batch
            if key_padding_mask is None:
                key_padding_mask = (inputs == pad_id)

        inputs = inputs.to(device)
        targets = targets.to(device)
        key_padding_mask = key_padding_mask.to(device).bool()

        logits = model(inputs, key_padding_mask=key_padding_mask)

        loss = loss_fn(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

        # non-pad targets for a fair average
        nonpad = (targets != pad_id).sum().item()
        total_loss += loss.item() * max(1, nonpad)
        total_tokens += max(1, nonpad)

    avg_loss = total_loss / max(1, total_tokens)
    ppl = math.exp(min(20.0, avg_loss))  # exp to avoid inf
    model.train()
    return avg_loss, ppl


# Checkpointing
def save_checkpoint(path: str, model, optimizer, scaler, step: int, best_val: float):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "step": step,
            "best_val": best_val,
        },
        path,
    )


# Training
def train_model(
    model: nn.Module,
    train_data: Iterable,
    val_data: Optional[Iterable] = None,
    cfg: TrainConfig = TrainConfig(),
    pad_id: int = 0,
    device: Optional[torch.device] = None,
):
    set_seed(cfg.seed, deterministic=cfg.deterministic)

    device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    model.to(device)

    if cfg.use_compile and hasattr(torch, "compile"):
        model = torch.compile(model)

    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    use_amp = bool(cfg.use_amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    loss_fn = nn.CrossEntropyLoss(ignore_index=pad_id)

    os.makedirs(cfg.save_dir, exist_ok=True)
    best_val = float("inf")

    step = 0
    running = 0.0
    start_time = time.time()

    # total_steps are required
    total_steps = cfg.total_steps or (cfg.epochs * 10000)

    for epoch in range(cfg.epochs):
        for batch in train_data:
            if len(batch) == 2:
                inputs, targets = batch
                key_padding_mask = (inputs == pad_id)
            else:
                inputs, targets, key_padding_mask = batch
                if key_padding_mask is None:
                    key_padding_mask = (inputs == pad_id)

            # Basic checks
            if inputs.shape != targets.shape:
                raise ValueError(f"inputs shape {inputs.shape} must match targets shape {targets.shape}")

            inputs = inputs.to(device)
            targets = targets.to(device)
            key_padding_mask = key_padding_mask.to(device).bool()

            # update LR
            step += 1
            lr = lr_schedule(step, cfg.lr, cfg.warmup_steps, total_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(inputs, key_padding_mask=key_padding_mask)
                loss = loss_fn(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

            scaler.scale(loss).backward()

            # grad clip
            if cfg.max_grad_norm is not None:
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            else:
                grad_norm = torch.tensor(0.0)

            scaler.step(optimizer)
            scaler.update()

            running += loss.item()

            # logging
            if step % cfg.log_every == 0:
                dt = time.time() - start_time
                avg = running / cfg.log_every
                print(f"epoch {epoch+1} step {step} | loss {avg:.4f} | lr {lr:.2e} | grad_norm {float(grad_norm):.2f} | {dt:.1f}s")
                running = 0.0

            # evaluation + checkpoint
            if val_data is not None and step % cfg.eval_every == 0:
                val_loss, val_ppl = evaluate(model, val_data, pad_id=pad_id, device=device)
                print(f"[val] step {step} | val_loss {val_loss:.4f} | val_ppl {val_ppl:.2f}")

                # save best
                if val_loss < best_val:
                    best_val = val_loss
                    save_checkpoint(
                        os.path.join(cfg.save_dir, "best.pt"),
                        model, optimizer, scaler, step, best_val
                    )

                # save latest
                save_checkpoint(
                    os.path.join(cfg.save_dir, "last.pt"),
                    model, optimizer, scaler, step, best_val
                )

    return model


# In[ ]:


vocab_size = 10000
pad_id = 0

model = TransformerLM(
    vocab_size=vocab_size,
    d_model=512,
    nhead=8,
    num_layers=6,
    max_seq_len=256,
    pad_id=pad_id
)

cfg = TrainConfig(
    epochs=5,
    log_every=50,
    eval_every=200,
    warmup_steps=200,
    total_steps=5000,   # num_batches_per_epoch * epochs
    use_amp=True,
    use_compile=False
)

train_model(model, train_data=train_data, val_data=val_data, cfg=cfg, pad_id=pad_id)


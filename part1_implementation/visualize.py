#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import argparse
import os
from typing import List, Tuple

import numpy as np
import torch
import yaml
import matplotlib.pyplot as plt

from part1_implementation.data import load_sst2_splits, make_tokenizer
from part1_implementation.model import load_model


def load_weights(model: torch.nn.Module, ckpt_path: str, device: torch.device) -> None:
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])


def classifier_weight_plots(model: torch.nn.Module, out_dir: str) -> None:
    w = model.classifier.weight.detach().cpu().numpy()
    b = model.classifier.bias.detach().cpu().numpy()

    plt.figure(figsize=(6, 3))
    plt.bar([0, 1], b)
    plt.xticks([0, 1], ["neg", "pos"])
    plt.title("Classifier bias")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "classifier_bias.png"))
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.hist(w.flatten(), bins=50)
    plt.title("Classifier weight distribution")
    plt.xlabel("Weight value")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "classifier_weight_hist.png"))
    plt.close()


def get_attentions_and_tokens(model, tokenizer, text: str, device: torch.device, max_len: int):
    model.eval()
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_len)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attention_mask, output_attentions=True)

    tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][0].tolist())
    return tokens, out.attentions


def plot_token_attention_importance(model, tokenizer, text: str, out_dir: str, device: torch.device, max_len: int, layer: int):
    tokens, attentions = get_attentions_and_tokens(model, tokenizer, text, device, max_len)
    attn = attentions[layer][0]            # heads, seq, seq
    attn_avg = attn.mean(dim=0)            # seq, seq
    token_importance = attn_avg.sum(dim=0).detach().cpu().numpy()

    plt.figure(figsize=(10, 4))
    plt.bar(range(len(tokens)), token_importance)
    plt.xticks(range(len(tokens)), tokens, rotation=90)
    plt.ylabel("Total attention received")
    plt.title("Token attention importance")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "token_attention_importance.png"))
    plt.close()


def attention_entropy(attn: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(attn, eps, 1.0)
    return float(-(p * np.log(p)).sum(axis=-1).mean())


def plot_head_entropy(model, tokenizer, text: str, out_dir: str, device: torch.device, max_len: int, layer: int):
    tokens, attentions = get_attentions_and_tokens(model, tokenizer, text, device, max_len)
    layer_attn = attentions[layer][0].detach().cpu().numpy()  # heads, seq, seq

    entropies = [attention_entropy(layer_attn[h]) for h in range(layer_attn.shape[0])]

    plt.figure(figsize=(8, 4))
    plt.bar(range(len(entropies)), entropies)
    plt.xlabel("Head index")
    plt.ylabel("Entropy (lower means more focused)")
    plt.title("Attention head focus")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "head_entropy.png"))
    plt.close()


def plot_attention_by_position(model, tokenizer, text: str, out_dir: str, device: torch.device, max_len: int, layer: int):
    tokens, attentions = get_attentions_and_tokens(model, tokenizer, text, device, max_len)
    attn = attentions[layer][0].mean(dim=0).detach().cpu().numpy()  # seq, seq
    pos_attention = attn.sum(axis=0)

    plt.figure(figsize=(8, 4))
    plt.plot(pos_attention, marker="o")
    plt.xlabel("Token position")
    plt.ylabel("Total attention")
    plt.title("Attention distribution over positions")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "attention_by_position.png"))
    plt.close()


def plot_head_focus_across_layers(model, tokenizer, text: str, out_dir: str, device: torch.device, max_len: int, head: int):
    tokens, attentions = get_attentions_and_tokens(model, tokenizer, text, device, max_len)

    entropies = []
    for layer in range(len(attentions)):
        layer_attn = attentions[layer][0].detach().cpu().numpy()
        entropies.append(attention_entropy(layer_attn[head]))

    plt.figure(figsize=(8, 4))
    plt.plot(entropies, marker="o")
    plt.xlabel("Layer index")
    plt.ylabel("Entropy")
    plt.title(f"Head focus across layers (head {head})")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "head_focus_across_layers.png"))
    plt.close()


def main(config_path: str, checkpoint_path: str, text: str) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(cfg["output_dir"], "figures")
    os.makedirs(out_dir, exist_ok=True)

    tokenizer = make_tokenizer(cfg)
    model = load_model(cfg, device)
    load_weights(model, checkpoint_path, device)

    classifier_weight_plots(model, out_dir)

    layer = 8
    plot_token_attention_importance(model, tokenizer, text, out_dir, device, cfg["max_len"], layer)
    plot_head_entropy(model, tokenizer, text, out_dir, device, cfg["max_len"], layer)
    plot_attention_by_position(model, tokenizer, text, out_dir, device, cfg["max_len"], layer)
    plot_head_focus_across_layers(model, tokenizer, text, out_dir, device, cfg["max_len"], head=0)

    print("Saved figures to:", out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="part1_implementation/config.yaml")
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/best_model.pt")
    parser.add_argument("--text", type=str, default="I expected it to be good, but it was not.")
    args = parser.parse_args()
    main(args.config, args.checkpoint, args.text)


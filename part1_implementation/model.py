#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import torch
from transformers import AutoModelForSequenceClassification


def load_model(cfg: dict, device: torch.device) -> torch.nn.Module:
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model_name"],
        num_labels=2,
        attn_implementation="eager"
    )
    return model.to(device)


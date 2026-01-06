# Anthropic ML Exercise – Sentiment Classification with BERT

This repository contains an end-to-end Transformer-based sentiment
classification pipeline implemented using PyTorch and HuggingFace
Transformers. The project fine-tunes a pretrained BERT model on the
SST-2 dataset and includes training, evaluation, checkpointing,
TensorBoard logging, and extensive attention-based interpretability
analysis.

The project is designed to be executed entirely from the terminal
using a module-based entrypoint.

# Repository Structure

anthropic_ml_exercise/          (ROOT)
│
├── part1_implementation/
│   ├── __init__.py
│   ├── config.yaml             # Experiment configuration
│   ├── train.py                # Training entrypoint
│   ├── evaluate.py             # Evaluation utilities
│   ├── model.py                # Model construction
│   ├── visualize.py            # Attention & analysis plots
│   └── __pycache__/
|   ├── report.md
|
├── data/                       # Dataset directory (SST-2)
│
├── runs/                       # TensorBoard logs (created at runtime)
├── outputs/
│   ├── checkpoints/            # Model checkpoints
│   ├── figures/                # Generated plots
│   └── ablation_results.csv    # Ablation study results
│
├── requirements.txt
└── README.md

# Key Features

- Fine-tuning BERT for binary sentiment classification
- Clean module-based project layout
- Reproducible experiments via YAML configuration
- AdamW optimizer with linear warmup scheduling
- Early stopping using validation F1 score
- Automatic checkpoint saving and resume support
- TensorBoard logging
- Confusion matrix and classification report
- Detailed attention visualization and interpretability tools
- Simple ablation study support


# Requirements

- Python 3.8 or higher
- pip
- CUDA (optional)

Main libraries used:
- torch
- transformers
- scikit-learn
- pandas
- numpy
- matplotlib
- seaborn
- tqdm
- pyyaml
- tensorboard


# Installation (From Root)

From inside `anthropic_ml_exercise/`:

1) Install
  pip install -r requirements.txt


2) Train
   python -m part1_implementation.train --config part1_implementation/config.yaml


3) Evaluate using best checkpoint
   python -m part1_implementation.evaluate --config part1_implementation/config.yaml --checkpoint outputs/checkpoints/best_model.pt


4) Create extra visualizations
   python -m part1_implementation.visualize --config part1_implementation/config.yaml --checkpoint outputs/checkpoints/best_model.pt --text "I expected it to be good, but it was not."


5) View TensorBoard logs
    python -m tensorboard --logdir runs



# Dataset Setup (SST-2)

The project expects the SST-2 dataset in TSV format inside:

   part1_implementation/data/

Required files:
- train.tsv
- dev.tsv
- test.tsv

Required columns:
- sentence
- label  (0 = negative, 1 = positive)

If `test.tsv` does not contain labels, the training script automatically
creates a test split from `train.tsv`.


# Configuration

All experiment settings are controlled via:

   part1_implementation/config.yaml

This file defines:
- model_name (e.g., bert-base-uncased)
- max_len
- train_batch_size / eval_batch_size
- learning_rate, weight_decay
- epochs, patience, warmup_ratio
- random seed
- output directories
- TensorBoard run name
- optional resume checkpoint


# TensorBoard

Logs are written to the `runs/` directory.

# Checkpoints

Checkpoints are saved to:

   outputs/checkpoints/

- best_model.pt : Best model based on validation F1
- last_model.pt : Last training state

To resume training, set in config.yaml:

   resume_checkpoint: outputs/checkpoints/last_model.pt


# Evaluation & Metrics

The evaluation pipeline reports:
- Loss
- Accuracy
- F1 score
- Confusion matrix
- Full classification report

Results are printed directly to the terminal.

# Attention & Interpretability

The project includes multiple interpretability tools implemented in
`visualize.py`, including:

- Single-head attention heatmaps
- Multi-head attention visualization
- Average attention per layer
- Attention rollout across all layers
- Attention entropy analysis per head

These tools help analyze what the model attends to when making
predictions.


# Ablation Study

A small ablation experiment compares different maximum sequence
lengths. Results are saved to:

   outputs/ablation_results.csv


# Troubleshooting

- CUDA out-of-memory:
  Reduce train_batch_size or max_len in config.yaml

- Slow training:
  Use GPU if available or reduce batch size

- Dataset errors:
  Ensure TSV files contain the required columns

# Acknowledgments

- PyTorch
- HuggingFace Transformers
- TensorBoard
- scikit-learn


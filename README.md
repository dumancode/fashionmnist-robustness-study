# FashionMNIST Robustness Study

A compact computer vision project for six-class FashionMNIST classification with PyTorch and PyTorch Lightning. The project focuses not only on training a classifier, but also on testing model robustness under image rotations and data augmentation choices.

## Project Overview

This project implements a reproducible image classification pipeline for a filtered FashionMNIST dataset containing six classes:

- T-shirt/top
- Trouser
- Pullover
- Sneaker
- Bag
- Ankle Boot

The pipeline includes a custom `torch.utils.data.Dataset` class, CNN and MLP models, a PyTorch Lightning training module, early stopping, checkpointing, TensorBoard logging, and augmentation experiments.

## Key Results

- Baseline CNN test accuracy: approximately **97.3%**
- Test-time rotations without rotation-aware training dropped accuracy to approximately **35.7%**
- Training with rotation augmentation recovered performance to approximately **95.0%**
- Random horizontal flip augmentation slightly reduced performance to approximately **94.6%**, showing that augmentation should match the data domain

## Figures

### Test Accuracy

![Test accuracy comparison](figures/test_accuracy.png)

### Validation Accuracy

![Validation accuracy](figures/val_accuracy.png)

### Training Loss

![Training loss](figures/train_loss.png)

## Repository Structure

```text
.
├── fmnist.py                 # Custom FashionMNIST dataset wrapper
├── networks.py               # CNN and MLP model definitions
├── networks_lightning.py     # PyTorch Lightning module
├── project_main.py           # CLI training/evaluation entry point
├── figures/                  # Experiment visualizations
├── requirements.txt
└── README.md
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Example Commands

Train a CNN model:

```bash
python project_main.py --train --model cnn --epochs 20
```

Evaluate from a checkpoint:

```bash
python project_main.py --evaluate --checkpoint model_checkpoints/best_model.ckpt --model cnn
```

Train and evaluate with test-time rotations:

```bash
python project_main.py --train --evaluate --rotate-test --model cnn
```

Train with rotation augmentation and evaluate on rotated test images:

```bash
python project_main.py --train --evaluate --rotate-train --rotate-test --model cnn
```

## Tech Stack

- Python
- PyTorch
- PyTorch Lightning
- Torchvision
- TensorBoard
- Matplotlib
- NumPy

## Notes

This project was originally developed as an academic machine learning project and later cleaned up for portfolio use.

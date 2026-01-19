# CIFAR-10 Image Classifier

A PyTorch neural network for classifying images in the CIFAR-10 dataset, developed as part of the Udacity AI Programming Nanodegree.

## Project Overview

This project evaluates whether to build an in-house object detection solution or purchase one from a vendor (Detectocorp, claiming 70% accuracy). The classifier is trained on CIFAR-10, a benchmark dataset containing 60,000 32x32 color images across 10 classes.

### CIFAR-10 Classes
- airplane, automobile, bird, cat, deer
- dog, frog, horse, ship, truck

## Requirements

- Python 3.8+
- PyTorch 2.0+
- torchvision
- matplotlib
- numpy

Install dependencies:
```bash
pip install torch torchvision matplotlib numpy
```

## Project Structure

```
├── cifar10_classifier.py    # Main training script
├── requirements.txt         # Python dependencies
├── README.md               # This file
├── data/                   # CIFAR-10 dataset (auto-downloaded)
├── sample_images.png       # Visualization of training samples
├── training_loss.png       # Training loss curve
├── cifar10_model.pth       # Saved model weights
└── recommendation.txt      # Build vs Buy recommendation
```

## Model Architecture

Custom CNN with:
- 3 Convolutional blocks (32 → 64 → 128 channels)
- Batch Normalization after each conv layer
- MaxPooling (2x2) and Dropout (0.25) for regularization
- 2 Fully Connected layers (512 → 10)
- Softmax output for 10-class probabilities

Total parameters: ~1.1M (trainable)

## Usage

Run the complete training pipeline:

```bash
python cifar10_classifier.py
```

This will:
1. Download CIFAR-10 dataset (if not present)
2. Apply data augmentation (flip, rotation, crop)
3. Train the CNN for 25 epochs
4. Evaluate on test set
5. Save model weights
6. Generate build vs. buy recommendation

## Data Augmentation

Training transforms include:
- Random horizontal flip (p=0.5)
- Random rotation (±10°)
- Random crop with padding
- Normalization (mean=0.5, std=0.5)

## Results

The model typically achieves **70-75% accuracy** on the test set after 25 epochs of training, meeting or exceeding Detectocorp's claimed 70% benchmark.

## Hardware Support

Automatically detects and uses:
- CUDA (NVIDIA GPUs)
- MPS (Apple Silicon M1/M2/M3/M4)
- CPU (fallback)

## Benchmark Reference

| Model | Accuracy | Year |
|-------|----------|------|
| Our CNN | ~72% | 2025 |
| Detectocorp | 70% | - |
| Deep Belief Networks | 78.9% | 2010 |
| Maxout Networks | 90.6% | 2013 |
| Wide ResNets | 96.0% | 2016 |
| GPipe | 99.0% | 2018 |

## License

This project is for educational purposes as part of the Udacity AI Programming Nanodegree.

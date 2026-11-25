# Autoencoder & Variational Autoencoder Comparison — Car Logos

A PyTorch implementation comparing a **Convolutional Autoencoder** and a **Convolutional Variational Autoencoder** on a 34-class vehicle logo dataset. The project aims to evaluate reconstruction quality (MSE), generate synthetic samples from the VAE latent space N(0, I), and visualizes 2D PCA projections of the learned latent spaces.

---

## Project Structure

```text
.
├── ConvAutoEncoder.py              # AE model
├── VarAutoEncoder.py               # VAE model
├── test_and_visualize_model.py     # Test MSE evaluation, reconstruction plots, and VAE prior sampling
├── visualize_latent_space.py       # 2D Latent space plot
├── dataset/            # Expected dataset folder
│   ├── train/
│   ├── valid/
│   └── test/
├── best_AE_64_weights.pth          # Saved AE checkpoint
└── best_VAE_64_weights.pth         # Saved VAE checkpoint
```

---

## Requirements and libraries

- Python 3.9+
- PyTorch & Torchvision (CUDA supported automatically if available)
- NumPy
- Matplotlib
- scikit-learn

Install dependencies via pip:

```bash
pip install torch torchvision numpy matplotlib scikit-learn
```

---

## How to Run

### 1. Prepare the Dataset
Place your split image dataset in `./dataset` with `train/`, `valid/`, and `test/` subdirectories organized by class name. Images are automatically resized to 224 x 224.

### 2. Run The Autoencoder
```bash
python ConvAutoEncoder.py
```
When prompted (Select Y for training, N for test (Y/N):):
- Enter *Y* to train for 100 epochs
- Enter *N* to load existing saved weights and run test evaluation/visualizations

---
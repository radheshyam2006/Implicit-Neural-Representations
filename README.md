# Implicit Neural Representations using Fourier and Polynomial Features

Learning continuous image representations with MLPs using **Fourier feature mappings** and **polynomial feature mappings** to overcome spectral bias, enabling high-fidelity image reconstruction from coordinate inputs.

## Overview

Neural networks struggle to learn high-frequency details when mapping raw (x, y) coordinates to pixel values — this is known as **spectral bias**. This project explores how **input feature mappings** solve this problem:

1. **Raw coordinates** — Baseline MLP with (x, y) input → blurry reconstructions
2. **Polynomial features** — Maps (x, y) to polynomial terms up to order N
3. **Fourier features** — Maps (x, y) to sin/cos of multiple frequencies

The key insight: lifting low-dimensional coordinates into a higher-dimensional feature space enables the network to learn fine details.

## Architecture

```
Input: (x, y) normalized pixel coordinates
         │
    ┌────────────────────────────┐
    │   Feature Mapping          │
    │  ├─ Raw: [x, y]           │
    │  ├─ Polynomial: [x, y,    │
    │  │   x², xy, y², ...]     │
    │  └─ Fourier: [sin(2πfx),  │
    │      cos(2πfx), ...]      │
    └────────────────────────────┘
         │
    ┌────────────────────────────┐
    │       MLP Backbone         │
    │  Hidden: (64, 128, 128)    │
    │  Activation: Tanh          │
    └────────────────────────────┘
         │
    Output: RGB pixel value (3 channels)
```

## Results

### Comparison Across Feature Mappings

| Method | Input Dim | Parameters | Image Quality |
|--------|-----------|-----------|---------------|
| Raw (x, y) | 2 | Smallest | Blurry, misses fine detail |
| Polynomial (order=15) | ~136 | Medium | Good detail recovery |
| Fourier (freq=15) | ~62 | Medium | Best high-frequency detail |

### Key Findings
- **Raw coordinates** fail to reconstruct high-frequency texture and edges
- **Fourier features** excel at capturing periodic patterns and sharp edges
- **Polynomial features** provide good all-around reconstruction
- Higher frequencies/orders → more detail but risk overfitting
- **Early stopping** prevents overfitting on noisy or blurred images

## Project Structure

```
├── Implicit_Neural_Representations.ipynb  # Complete implementation & experiments
└── README.md
```

## Quick Start

### 1. Clone
```bash
git clone https://github.com/radheshyam2006/Implicit-Neural-Representations.git
cd Implicit-Neural-Representations
```

### 2. Install Dependencies
```bash
pip install torch numpy matplotlib Pillow pandas
```

### 3. Run
Open `Implicit_Neural_Representations.ipynb` in Jupyter or Google Colab and run all cells.

## Technical Details

### Spectral Bias Problem
Standard MLPs with ReLU/Tanh activations learn low-frequency functions first and high-frequency components slowly or not at all. This means:
- Smooth regions: ✅ Learned quickly
- Edges, textures: ❌ Lost or blurry

### Fourier Feature Mapping
```
γ(x) = [sin(2πf₁x), cos(2πf₁x), sin(2πf₂x), cos(2πf₂x), ...]
```
Maps coordinates to sinusoidal bases at multiple frequencies, enabling the network to represent high-frequency content.

### Polynomial Feature Mapping
```
γ(x, y) = [x, y, x², xy, y², x³, x²y, xy², y³, ...]
```
Creates polynomial terms up to a given order, expanding the input space for capturing non-linear relationships.

### Experiments
- **Image reconstruction**: RGB images (cat, smiley) from pixel coordinates
- **Blur robustness**: Training on progressively blurred images (σ = 0 to 10)
- **Comparison**: Raw vs Polynomial vs Fourier across multiple architectures
- **GIF generation**: Epoch-by-epoch reconstruction visualization

## References
- Tancik et al., [*Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains*](https://arxiv.org/abs/2006.10739), NeurIPS 2020
- Mildenhall et al., [*NeRF: Representing Scenes as Neural Radiance Fields*](https://arxiv.org/abs/2003.08934), ECCV 2020

## Author

**Radheshyam Modampuri**  
IIIT Hyderabad

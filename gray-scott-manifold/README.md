# Spatiotemporal Manifold Geometry in Neural Representations of Reaction-Diffusion Systems

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/[YOUR_USERNAME]/gray-scott-manifold/blob/main/notebook/gray_scott_manifold.ipynb)

Companion code for the paper of the same name, posted on Zenodo.

## Overview

This repository probes whether a simple autoencoder trained on 2D+time reaction-diffusion data (Gray-Scott system) spontaneously discovers low-dimensional manifold structure in its latent representations — and what that tells us about spatiotemporal neural representations.

**Key finding:** A 16-dimensional bottleneck produces representations with intrinsic dimension ≈ 3.2, consistent with the ~2-parameter structure of the Gray-Scott system.

## Quickstart

```bash
git clone https://github.com/[YOUR_USERNAME]/gray-scott-manifold
cd gray-scott-manifold
pip install numpy matplotlib scikit-learn tqdm
python src/experiment.py
```

Or open the Colab notebook: `notebook/gray_scott_manifold.ipynb`

## Requirements

- Python 3.8+
- numpy
- matplotlib
- scikit-learn
- tqdm

No GPU required. No deep learning framework required. Runtime: ~15–20 minutes on CPU.

## Repository Structure

```
gray-scott-manifold/
├── src/
│   └── experiment.py        # Full experiment pipeline
├── notebook/
│   └── gray_scott_manifold.ipynb   # Colab notebook
├── figures/                 # Generated figures (after running)
├── results.json             # Numerical results (after running)
├── paper.md                 # Paper (Markdown source)
└── README.md
```

## Results

| Metric | Value |
|---|---|
| Intrinsic dim (TwoNN) | 3.20 |
| PCA dims @ 90% variance | 2 |
| PCA dims @ 95% variance | 4 |
| Bottleneck dim | 16 |
| AE classification accuracy | 32% ± 6% |
| Hand-crafted accuracy | 39% ± 5% |
| Chance level | 20% |

## Citation

If you use this code, please cite the Zenodo record:

```
[Author]. (2026). Spatiotemporal Manifold Geometry in Neural Representations 
of Reaction-Diffusion Systems. Zenodo. https://doi.org/[DOI]
```

## License

CC BY 4.0

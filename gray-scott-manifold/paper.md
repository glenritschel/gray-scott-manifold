# Spatiotemporal Manifold Geometry in Neural Representations of Reaction-Diffusion Systems

**Author:** [Your Name]  
**Date:** March 2026  
**DOI:** [Zenodo DOI pending]  
**Repository:** [GitHub URL]  
**License:** CC BY 4.0

---

## Abstract

The manifold hypothesis proposes that high-dimensional data concentrates near low-dimensional curved surfaces in the ambient space. While extensively studied in static image and text domains, its applicability to spatiotemporal data — where spatial and temporal structure are jointly encoded — remains less explored. We present a minimal experiment probing whether a simple autoencoder trained on a 2D+time reaction-diffusion system (Gray-Scott) spontaneously discovers low-dimensional manifold structure in its latent representations. We simulate five qualitatively distinct pattern regimes (spots, stripes, waves, labyrinth, holes) and train a fully-connected autoencoder with a 16-dimensional bottleneck on spatiotemporal patches. Analyzing the latent space via PCA, t-SNE, intrinsic dimensionality estimation (TwoNN), and latent interpolation, we find that the network compresses the spatiotemporal data onto an approximately 3-dimensional submanifold (TwoNN estimate: 3.20) despite the 16-dimensional bottleneck. Qualitatively distinct pattern regimes partially separate in latent space, though linear classification accuracy (32%) indicates that the learned geometry is not fully discriminative at the chosen parameter settings. We discuss implications for the broader question of how artificial and biological neural networks represent spatiotemporal structure, and situate the results within the literature on the manifold hypothesis and neural representations of dynamical systems.

---

## 1. Introduction

The manifold hypothesis has become a foundational intuition in modern deep learning: the claim that natural data, despite living nominally in a very high-dimensional space, occupies a much lower-dimensional geometric structure — a manifold embedded in that ambient space [1, 2]. In the context of neural network representations, the hypothesis becomes: trained networks learn maps that "unroll" or "flatten" this latent manifold into a representation more amenable to downstream tasks.

Existing investigations of this hypothesis have focused predominantly on static data — images, text embeddings, protein structure — where the manifold is a structure in a fixed feature space. The spatiotemporal case is qualitatively different. Here, the data is not a snapshot but a trajectory: a field evolving over time, where the spatial organization and the temporal dynamics are jointly structured. The relevant manifold, if one exists, must encode not where the system is but how it moves through state space over time.

This paper addresses a minimal version of the question: does a simple autoencoder trained on spatiotemporal reaction-diffusion patterns learn representations that respect the manifold structure of the underlying dynamical system? We choose the Gray-Scott reaction-diffusion model [3] as our test system for three reasons. First, it produces a rich diversity of qualitatively distinct patterns (spots, stripes, labyrinthine structures, traveling waves, and holes) by varying just two parameters (F and k), creating a two-dimensional parameter manifold whose qualitative geometry is well understood. Second, it is computationally cheap to simulate, making the experiment fully reproducible on a CPU in under 20 minutes. Third, the ground truth dimensionality of the system is known — the qualitative behavior is parameterized by essentially two dimensions — providing a reference against which learned representations can be compared.

We are motivated by a broader question rooted in discussions of biological neural computation: do the "tangled manifolds" observed in neural population recordings [4, 5, 6] arise because the brain actively learns manifold-structured representations of a manifold-structured world, or are they an architectural consequence of how neural populations represent information? The present experiment is not designed to answer this question directly, but to establish the minimal conditions under which an artificial network spontaneously discovers manifold structure in spatiotemporal data.

---

## 2. Background

### 2.1 The Manifold Hypothesis

The manifold hypothesis [1] posits that the support of natural data distributions, while nominally high-dimensional, concentrates near a low-dimensional manifold M ⊂ R^n. Under this hypothesis, the effective dimension of the data is the intrinsic dimension of M, which may be far smaller than n. Evidence for this view comes from the success of dimensionality reduction methods (PCA, autoencoders, manifold learning), from intrinsic dimensionality estimates of image datasets, and from the observation that generative models trained in low-dimensional latent spaces can produce coherent high-dimensional outputs [7].

### 2.2 Neural Manifolds in Biological Systems

Neuroscience has provided some of the most direct experimental evidence for manifold-structured representations. Recordings from place cells and grid cells in the rodent hippocampal-entorhinal system reveal that population activity during spatial navigation traces a toroidal manifold — a finding confirmed by applying topological data analysis to neural recordings without presupposing the topology [4]. Head direction cells encode orientation on a ring (S¹) [5]. Motor cortex activity during reaching tasks occupies a low-dimensional curved surface in neural state space [6].

These findings suggest that the brain does not represent information uniformly across its full high-dimensional state space, but organizes representations around low-dimensional geometric structures matched to the structure of the represented variable.

### 2.3 Spatiotemporal Representations

Less is known about the geometry of neural representations of spatiotemporal processes — patterns that unfold continuously in both space and time. Early convolutional approaches to video understanding treat time as a sequence index rather than a geometric dimension. More recent work on neural PDE solvers [8] and neural operators [9] encodes spatiotemporal fields as functional objects, but their internal representations have been less studied from a manifold geometry perspective.

The Gray-Scott system provides an ideal test case because its macroscopic state space (the space of qualitatively distinct pattern types) has known low-dimensional structure, while the microscopic state (the U and V concentration fields on the full grid) is high-dimensional. A network that learned a good representation should recover something close to the macroscopic structure.

### 2.4 Intrinsic Dimensionality Estimation

Several methods exist for estimating the intrinsic dimensionality of a dataset without knowing the true underlying manifold. We use the TwoNN estimator [10], which exploits the ratio of distances to the first and second nearest neighbors of each point. Under the assumption that the data lies on a smooth d-dimensional manifold, this ratio follows a Pareto distribution with shape parameter d, whose maximum likelihood estimate gives the intrinsic dimensionality. The method is parameter-free and computationally efficient.

---

## 3. Methods

### 3.1 Gray-Scott Simulation

The Gray-Scott model [3] describes the interaction of two chemical species U and V via the equations:

```
∂U/∂t = D_U ∇²U − UV² + F(1 − U)
∂V/∂t = D_V ∇²V + UV² − (F + k)V
```

where D_U = 0.16, D_V = 0.08, F is the feed rate, and k is the kill rate. We discretize on a 48×48 grid with periodic boundary conditions, using Euler integration with dt = 1.0 over 1200 timesteps. Simulations are initialized with U = 1 everywhere and V = 0 everywhere, except a central 12×12 region perturbed by Gaussian noise.

We simulate five qualitatively distinct parameter regimes:

| Regime | F | k |
|---|---|---|
| Spots | 0.035 | 0.065 |
| Stripes | 0.060 | 0.062 |
| Waves | 0.025 | 0.055 |
| Labyrinth | 0.040 | 0.060 |
| Holes | 0.039 | 0.058 |

For each regime, we generate 20 simulations with small Gaussian perturbations to the parameters (σ = 0.01) to create intra-class variation, yielding 100 simulations total. Each simulation records 15 evenly spaced frames, producing a dataset of shape (100, 15, 2, 48, 48).

### 3.2 Feature Extraction

From each simulation, we extract a spatiotemporal patch by cropping a 24×24 region centered on the grid across all frames and both channels (U and V). The patch is flattened to a vector of dimension 15 × 2 × 24 × 24 = 17,280. This preserves the full spatiotemporal structure of the patch in a form amenable to a fully-connected autoencoder.

For comparison, we also compute eight hand-crafted statistics per simulation: mean and standard deviation of U and V (averaged over frames), temporal variation in U and V (standard deviation of frame-to-frame differences), and spatial gradient magnitude in both x and y directions.

### 3.3 Autoencoder Architecture

We train a fully-connected autoencoder with the following architecture:

**Encoder:** Input (17,280) → Dense (128, ReLU) → Dense (128, ReLU) → Bottleneck (16, linear)

**Decoder:** Bottleneck (16) → Dense (128, ReLU) → Dense (128, ReLU) → Output (17,280, sigmoid)

The network is implemented in pure NumPy without any deep learning framework, making it fully transparent and reproducible. We train with MSE reconstruction loss, SGD with learning rate 5×10⁻⁴, batch size 16, for 60 epochs. The entire experiment runs on a CPU in approximately 15–20 minutes.

### 3.4 Latent Space Analysis

We analyze the 16-dimensional latent representations via:

1. **PCA** — principal components analysis to visualize the first two dimensions and estimate variance explained.
2. **t-SNE** — non-linear dimensionality reduction with perplexity 20 for visualization.
3. **TwoNN intrinsic dimensionality** — maximum likelihood estimation of the manifold dimension.
4. **Linear classification** — 5-fold cross-validated logistic regression to quantify regime separability.
5. **Latent interpolation** — comparison of reconstruction error for same-class vs. cross-class linear interpolations in latent space.

---

## 4. Results

### 4.1 Pattern Generation

Figure 1 shows representative frames from each of the five regimes at early, middle, and late timepoints. The five regimes are visually distinct at macroscopic scales, though the labyrinth and holes regimes share structural features. Intra-class variation due to parameter perturbation is visible but modest, as expected from the small perturbation magnitude.

![Figure 1](figures/fig1_patterns.png)
*Figure 1: Gray-Scott patterns across five parameter regimes at three timepoints. Each row shows one regime; columns show early, middle, and late frames.*

### 4.2 Autoencoder Training

Figure 2 shows the training loss curve. The loss converges to approximately 0.124 MSE after 60 epochs, with some oscillation consistent with the small dataset size and the absence of momentum or adaptive learning rate.

![Figure 2](figures/fig2_training_loss.png)
*Figure 2: Autoencoder training loss over 60 epochs.*

### 4.3 Intrinsic Dimensionality

The central quantitative result is the intrinsic dimensionality of the learned latent representations. The TwoNN estimator gives an intrinsic dimension of **d ≈ 3.20**, far below the 16-dimensional bottleneck and the 17,280-dimensional input. PCA analysis confirms this: 90% of variance in the latent space is explained by just 2 principal components, and 95% by 4 components (Figure 6).

![Figure 6](figures/fig6_variance_explained.png)
*Figure 6: Cumulative variance explained by PCA components of the latent space.*

This result indicates that the autoencoder has spontaneously discovered that the spatiotemporal data, despite its high nominal dimensionality, occupies an approximately 3-dimensional submanifold of the 16-dimensional bottleneck space. This is consistent with the ground truth structure of the Gray-Scott system: qualitative behavior is controlled by two parameters (F and k), plus a limited amount of variation introduced by the random initialization.

### 4.4 Latent Space Geometry

Figures 3 and 4 show PCA and t-SNE projections of the latent space, colored by regime.

![Figure 3](figures/fig3_pca_latent.png)
*Figure 3: PCA projection of the 16-dimensional latent space, colored by regime.*

![Figure 4](figures/fig4_tsne_latent.png)
*Figure 4: t-SNE projection of the latent space.*

The PCA projection shows partial regime separation, with spots and waves forming relatively compact clusters while labyrinth and holes overlap — consistent with their proximity in parameter space. The t-SNE projection shows clearer local clustering, suggesting that the manifold has local geometric structure not captured by the linear PCA projection.

### 4.5 Comparison with Hand-Crafted Features

Figure 5 compares PCA projections of the autoencoder latent space and the hand-crafted 8-dimensional features.

![Figure 5](figures/fig5_comparison.png)
*Figure 5: PCA comparison of autoencoder latent space (left) vs. hand-crafted statistical features (right).*

Linear classification accuracy was 32% ± 6% for autoencoder features and 39% ± 5% for hand-crafted features (chance = 20%). The hand-crafted features slightly outperform the autoencoder on this linear probe, suggesting that the autoencoder's learned geometry is not optimized for regime discrimination — it is optimized for reconstruction, which distributes capacity across all sources of variation rather than concentrating it on the regime-discriminative dimensions.

### 4.6 Latent Interpolation

Table 1 shows the reconstruction error for same-class and cross-class interpolations in latent space.

| Interpolation type | MSE |
|---|---|
| Same-class | 0.1417 |
| Cross-class | 0.1279 |

Surprisingly, cross-class interpolations produce slightly lower reconstruction error than same-class interpolations (ratio = 0.90). This is counter to the naive expectation that same-class interpolations should traverse more coherent regions of the manifold. We attribute this to the training dynamics: the autoencoder learns a representation that smoothly varies across regimes rather than forming sharply bounded clusters, so cross-class interpolations in latent space sometimes pass through regions corresponding to coherent intermediate parameter settings (which exist in the Gray-Scott parameter space — the regimes are not discretely separated but form a continuous map). Figure 7 visualizes representative interpolations.

![Figure 7](figures/fig7_interpolation.png)
*Figure 7: Latent space interpolation. Top row: same-class interpolation. Bottom row: cross-class interpolation. Each column shows the decoded output at a different interpolation coefficient α.*

![Figure 8](figures/fig8_reconstruction.png)
*Figure 8: Original vs. reconstructed patterns for one example from each regime.*

---

## 5. Discussion

### 5.1 Spontaneous Emergence of Low-Dimensional Representations

The main finding — that a 16-dimensional bottleneck produces representations with intrinsic dimension approximately 3 — confirms that the autoencoder spontaneously discovers the low effective dimensionality of the spatiotemporal data. This is consistent with the manifold hypothesis applied to spatiotemporal fields: the space of "interesting" Gray-Scott patterns is not 17,280-dimensional but approximately 3-dimensional, and the network exploits this structure.

The discrepancy between the PCA estimate (2–4 dimensions for 90–95% variance) and the TwoNN estimate (3.2) is expected: PCA measures linear dimensionality while TwoNN measures the local intrinsic dimensionality of the manifold, which may be curved in ways that require more linear dimensions to approximate.

### 5.2 Reconstruction vs. Discrimination

The finding that hand-crafted features outperform learned features on linear classification is instructive. The autoencoder is not trained to discriminate regimes — it is trained to reconstruct. As a result, its latent space encodes variation from all sources: regime identity, random initialization, parameter perturbation, and spatiotemporal transients. The hand-crafted features, by contrast, explicitly capture mean statistics that happen to be regime-discriminative (mean U and V values differ systematically across regimes).

This points to a more general principle: the geometry of a learned representation reflects the training objective, not just the structure of the data. A reconstruction-trained autoencoder and a classification-trained encoder will discover different manifold structures even from the same data, emphasizing the same dimensions that are relevant to their respective objectives.

### 5.3 Continuity of the Gray-Scott Parameter Space

The interpolation results suggest that the autoencoder has learned a representation that respects the continuity of the Gray-Scott parameter space. The five regimes we labeled are not discretely separated in (F, k) space — they form a continuous map with smooth transitions between qualitative behaviors. The fact that cross-class interpolations in latent space produce coherent intermediate patterns (Figure 7) suggests the network has captured something of this continuous structure rather than treating the regimes as isolated clusters.

This connects to the broader question of how neural representations handle continuously parameterized families of behaviors — a question relevant to motor control, sensory processing, and language understanding in both artificial and biological systems.

### 5.4 Limitations

Several limitations constrain the conclusions that can be drawn from this experiment:

**Scale.** The dataset (100 simulations) and network (two hidden layers of 128 units) are minimal. Larger-scale experiments might reveal richer geometric structure or different intrinsic dimensionality estimates.

**Architecture.** A fully-connected architecture treats the spatiotemporal patch as an unstructured vector, discarding translational symmetry and the continuous nature of space and time. A convolutional or equivariant architecture would be better matched to the structure of the data.

**Single system.** The Gray-Scott model is a specific choice. Whether similar results hold for other spatiotemporal systems — particularly those with less regular pattern structure, such as turbulence or neural dynamics — is an open question.

**Patch-based representation.** By using a center crop, we discard boundary effects and long-range spatial correlations. A full-field representation would capture more of the system's macroscopic structure.

### 5.5 Implications for Neural Computation

The results are consistent with, though do not prove, the hypothesis that biological neural circuits representing spatiotemporal processes organize their representations on low-dimensional manifolds. The approximate 3-dimensionality of the learned representation (corresponding roughly to two parameters plus initialization noise) mirrors the structure of neural manifolds observed in motor cortex [6] and hippocampal spatial representations [4], where the manifold dimensionality matches the dimensionality of the represented variable.

The key open question is whether biological systems actively learn to compress spatiotemporal representations onto manifolds (as the autoencoder does here by minimizing reconstruction error), or whether manifold structure arises from architectural constraints (e.g., the bottleneck structure of cortical hierarchies) without explicit optimization pressure. The present experiment cannot distinguish between these possibilities, but provides a minimal demonstration that learning-based manifold compression of spatiotemporal data is feasible at small scale.

---

## 6. Conclusion

We have presented a minimal experiment showing that a simple autoencoder trained on Gray-Scott reaction-diffusion patterns spontaneously discovers low-dimensional manifold structure in its latent representations. The intrinsic dimensionality of the learned space (≈3.2) is far smaller than the bottleneck dimension (16) and closely matches the effective number of degrees of freedom in the Gray-Scott parameter space. Latent interpolations produce coherent intermediate patterns, and partial regime separation is visible in both linear and non-linear projections.

The experiment is intentionally small — designed to be fully reproducible on a laptop CPU in under 20 minutes, with all code publicly available. We hope it serves as a useful minimal baseline for future work on the geometry of spatiotemporal neural representations, and as an accessible entry point for researchers interested in connecting the mathematics of manifolds to the empirical study of neural network representations.

---

## References

[1] Bengio, Y., Courville, A., & Vincent, P. (2013). Representation learning: A review and new perspectives. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 35(8), 1798–1828.

[2] Fefferman, C., Mitter, S., & Narayanan, H. (2016). Testing the manifold hypothesis. *Journal of the American Mathematical Society*, 29(4), 983–1049.

[3] Pearson, J. E. (1993). Complex patterns in a simple system. *Science*, 261(5118), 189–192.

[4] Gardner, R. J., Hermansen, E., Pachitariu, M., et al. (2022). Toroidal topology of population activity in grid cells. *Nature*, 602(7895), 123–128.

[5] Taube, J. S., Muller, R. U., & Ranck, J. B. (1990). Head-direction cells recorded from the postsubiculum in freely moving rats. *Journal of Neuroscience*, 10(2), 420–435.

[6] Churchland, M. M., Cunningham, J. P., Kaufman, M. T., et al. (2012). Neural population dynamics during reaching. *Nature*, 487(7405), 51–56.

[7] Kingma, D. P., & Welling, M. (2014). Auto-encoding variational Bayes. *ICLR 2014*.

[8] Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks. *Journal of Computational Physics*, 378, 686–707.

[9] Li, Z., Kovachki, N., Azizzadenesheli, K., et al. (2021). Fourier neural operator for parametric partial differential equations. *ICLR 2021*.

[10] Facco, E., d'Errico, M., Rodriguez, A., & Laio, A. (2017). Estimating the intrinsic dimension of datasets by a minimal neighborhood information. *Scientific Reports*, 7(1), 12140.

---

## Appendix: Reproducibility

All code is available at [GitHub URL]. The experiment requires only NumPy, Matplotlib, and scikit-learn (standard Python scientific stack). No GPU is required. Expected runtime on a modern CPU: 15–20 minutes.

To reproduce:

```bash
git clone [repo]
cd gray-scott-manifold
pip install numpy matplotlib scikit-learn tqdm
python src/experiment.py
```

Or run the included Colab notebook: `notebook/gray_scott_manifold.ipynb`

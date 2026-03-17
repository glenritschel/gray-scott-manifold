"""
Spatiotemporal Manifold Geometry in Neural Representations of Reaction-Diffusion Systems
=========================================================================================
Full experiment pipeline — pure numpy + sklearn, no deep learning framework required.
Runs on CPU in ~10-20 minutes. Designed for Google Colab.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import os
import json
from tqdm import tqdm

SEED = 42
np.random.seed(SEED)
FIGURE_DIR = "figures"
os.makedirs(FIGURE_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. GRAY-SCOTT SIMULATION
# ---------------------------------------------------------------------------

PARAM_REGIMES = {
    "spots":        {"F": 0.035, "k": 0.065},
    "stripes":      {"F": 0.060, "k": 0.062},
    "waves":        {"F": 0.025, "k": 0.055},
    "labyrinth":    {"F": 0.040, "k": 0.060},
    "holes":        {"F": 0.039, "k": 0.058},
}

def simulate_gray_scott(F, k, n=64, steps=2000, dt=1.0, Du=0.16, Dv=0.08,
                         n_frames=20, seed=None):
    """
    Simulate Gray-Scott reaction-diffusion on an n×n grid.
    Returns array of shape (n_frames, 2, n, n) — U and V channels.
    """
    if seed is not None:
        np.random.seed(seed)

    U = np.ones((n, n))
    V = np.zeros((n, n))

    # Random seed perturbation in centre
    r = n // 8
    cx, cy = n // 2, n // 2
    U[cx-r:cx+r, cy-r:cy+r] = 0.5 + 0.1 * np.random.randn(2*r, 2*r)
    V[cx-r:cx+r, cy-r:cy+r] = 0.25 + 0.1 * np.random.randn(2*r, 2*r)
    U = np.clip(U, 0, 1)
    V = np.clip(V, 0, 1)

    def laplacian(Z):
        return (np.roll(Z, 1, 0) + np.roll(Z, -1, 0) +
                np.roll(Z, 1, 1) + np.roll(Z, -1, 1) - 4 * Z)

    frames = []
    record_every = steps // n_frames

    for i in range(steps):
        uvv = U * V * V
        U += dt * (Du * laplacian(U) - uvv + F * (1 - U))
        V += dt * (Dv * laplacian(V) + uvv - (F + k) * V)
        U = np.clip(U, 0, 1)
        V = np.clip(V, 0, 1)
        if (i + 1) % record_every == 0:
            frames.append(np.stack([U.copy(), V.copy()]))

    return np.array(frames[:n_frames])  # (n_frames, 2, n, n)


def generate_dataset(n_sims_per_class=30, n=64, steps=2000, n_frames=20,
                     noise_std=0.02):
    """Generate dataset across all parameter regimes with slight parameter noise."""
    print("Generating Gray-Scott dataset...")
    all_sims = []
    all_labels = []
    all_params = []
    label_names = list(PARAM_REGIMES.keys())

    for label_idx, (name, params) in enumerate(PARAM_REGIMES.items()):
        F_base, k_base = params["F"], params["k"]
        for sim_idx in tqdm(range(n_sims_per_class), desc=name):
            # Small parameter perturbation to create intra-class variation
            F = F_base + noise_std * 0.5 * np.random.randn()
            k = k_base + noise_std * 0.5 * np.random.randn()
            F = np.clip(F, 0.01, 0.1)
            k = np.clip(k, 0.04, 0.08)
            frames = simulate_gray_scott(F, k, n=n, steps=steps,
                                          n_frames=n_frames,
                                          seed=SEED + label_idx * 100 + sim_idx)
            all_sims.append(frames)
            all_labels.append(label_idx)
            all_params.append({"F": F, "k": k, "name": name})

    sims = np.array(all_sims)   # (N, n_frames, 2, n, n)
    labels = np.array(all_labels)
    print(f"Dataset shape: {sims.shape}")
    return sims, labels, all_params, label_names


# ---------------------------------------------------------------------------
# 2. AUTOENCODER (numpy, no framework)
# ---------------------------------------------------------------------------

def relu(x):
    return np.maximum(0, x)

def relu_grad(x):
    return (x > 0).astype(float)

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


class NumpyAutoencoder:
    """
    Small fully-connected autoencoder.
    Input: flattened spatiotemporal patch (n_frames * 2 * patch * patch)
    Bottleneck: latent_dim
    """

    def __init__(self, input_dim, hidden_dim=256, latent_dim=16, lr=1e-3):
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.lr = lr

        # Encoder weights
        scale1 = np.sqrt(2.0 / input_dim)
        scale2 = np.sqrt(2.0 / hidden_dim)
        scale3 = np.sqrt(2.0 / hidden_dim)

        self.W1 = np.random.randn(input_dim, hidden_dim) * scale1
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.random.randn(hidden_dim, hidden_dim) * scale2
        self.b2 = np.zeros(hidden_dim)
        self.W_enc = np.random.randn(hidden_dim, latent_dim) * scale3
        self.b_enc = np.zeros(latent_dim)

        # Decoder weights
        self.W_dec = np.random.randn(latent_dim, hidden_dim) * scale3
        self.b_dec = np.zeros(hidden_dim)
        self.W3 = np.random.randn(hidden_dim, hidden_dim) * scale2
        self.b3 = np.zeros(hidden_dim)
        self.W4 = np.random.randn(hidden_dim, input_dim) * scale1
        self.b4 = np.zeros(input_dim)

        self.train_losses = []

    def encode(self, X):
        """X: (batch, input_dim) -> (batch, latent_dim)"""
        h1 = relu(X @ self.W1 + self.b1)
        h2 = relu(h1 @ self.W2 + self.b2)
        z  = h2 @ self.W_enc + self.b_enc
        return z, (h1, h2)

    def decode(self, z):
        h3 = relu(z  @ self.W_dec + self.b_dec)
        h4 = relu(h3 @ self.W3   + self.b3)
        x_hat = sigmoid(h4 @ self.W4 + self.b4)
        return x_hat, (h3, h4)

    def forward(self, X):
        z, enc_cache = self.encode(X)
        x_hat, dec_cache = self.decode(z)
        return x_hat, z, enc_cache, dec_cache

    def loss(self, X, x_hat):
        return np.mean((X - x_hat) ** 2)

    def train_step(self, X):
        """One minibatch gradient descent step."""
        x_hat, z, (h1, h2), (h3, h4) = self.forward(X)
        batch = X.shape[0]

        # MSE gradient
        dL = 2.0 * (x_hat - X) / (batch * self.input_dim)

        # Decoder backward
        dh4 = dL * sigmoid(h4 @ self.W4 + self.b4) * (1 - sigmoid(h4 @ self.W4 + self.b4))
        # simpler: backprop through sigmoid output
        dsig = x_hat * (1 - x_hat)
        dout = dL * dsig
        dW4 = h4.T @ dout
        db4 = dout.sum(0)
        dh4 = dout @ self.W4.T * relu_grad(h4 @ self.W3 + self.b3)

        dW3 = h3.T @ dh4
        db3 = dh4.sum(0)
        dh3 = dh4 @ self.W3.T * relu_grad(z @ self.W_dec + self.b_dec)

        dW_dec = z.T @ dh3
        db_dec = dh3.sum(0)
        dz = dh3 @ self.W_dec.T

        # Encoder backward
        dW_enc = h2.T @ dz
        db_enc = dz.sum(0)
        dh2 = dz @ self.W_enc.T * relu_grad(h1 @ self.W2 + self.b2)

        dW2 = h1.T @ dh2
        db2 = dh2.sum(0)
        dh1 = dh2 @ self.W2.T * relu_grad(X @ self.W1 + self.b1)

        dW1 = X.T @ dh1
        db1 = dh1.sum(0)

        # Gradient descent
        for param, grad in [
            (self.W1, dW1), (self.b1, db1),
            (self.W2, dW2), (self.b2, db2),
            (self.W_enc, dW_enc), (self.b_enc, db_enc),
            (self.W_dec, dW_dec), (self.b_dec, db_dec),
            (self.W3, dW3), (self.b3, db3),
            (self.W4, dW4), (self.b4, db4),
        ]:
            param -= self.lr * grad

        return self.loss(X, x_hat)

    def fit(self, X_train, epochs=50, batch_size=32):
        N = X_train.shape[0]
        for epoch in range(epochs):
            idx = np.random.permutation(N)
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, N, batch_size):
                batch = X_train[idx[start:start + batch_size]]
                loss = self.train_step(batch)
                epoch_loss += loss
                n_batches += 1
            avg = epoch_loss / n_batches
            self.train_losses.append(avg)
            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1:3d}/{epochs}  loss={avg:.6f}")
        return self


# ---------------------------------------------------------------------------
# 3. FEATURE EXTRACTION
# ---------------------------------------------------------------------------

def extract_features(sims, patch=32):
    """
    Extract spatiotemporal features from simulations.
    Strategy: flatten a center crop across all frames and both channels.
    sims: (N, n_frames, 2, n, n)
    returns: (N, n_frames * 2 * patch * patch)
    """
    N, n_frames, C, n, _ = sims.shape
    cx = n // 2
    half = patch // 2
    crops = sims[:, :, :, cx-half:cx+half, cx-half:cx+half]
    return crops.reshape(N, -1).astype(np.float32)


def compute_temporal_statistics(sims):
    """
    Compute hand-crafted spatiotemporal statistics for comparison.
    Returns (N, n_features) array.
    """
    N = sims.shape[0]
    feats = []
    for i in range(N):
        sim = sims[i]  # (n_frames, 2, n, n)
        U = sim[:, 0]  # (n_frames, n, n)
        V = sim[:, 1]

        # Spatial statistics per frame, averaged
        u_mean = U.mean()
        u_std  = U.std()
        v_mean = V.mean()
        v_std  = V.std()

        # Temporal variation
        u_temporal_var = np.diff(U, axis=0).std()
        v_temporal_var = np.diff(V, axis=0).std()

        # Spatial gradient magnitude (proxy for pattern sharpness)
        ux = np.diff(U, axis=1).std()
        uy = np.diff(U, axis=2).std()

        feats.append([u_mean, u_std, v_mean, v_std,
                      u_temporal_var, v_temporal_var, ux, uy])
    return np.array(feats)


# ---------------------------------------------------------------------------
# 4. INTRINSIC DIMENSIONALITY ESTIMATE (Two-NN method)
# ---------------------------------------------------------------------------

def estimate_intrinsic_dim(Z, n_neighbors=10):
    """
    Estimate intrinsic dimensionality via the TwoNN estimator
    (Facco et al. 2017, simplified version).
    """
    from sklearn.neighbors import NearestNeighbors
    nbrs = NearestNeighbors(n_neighbors=n_neighbors+1).fit(Z)
    distances, _ = nbrs.kneighbors(Z)
    r1 = distances[:, 1]
    r2 = distances[:, 2]
    # Avoid log(0)
    mask = (r1 > 0) & (r2 > 0) & (r2 > r1)
    mu = r2[mask] / r1[mask]
    # MLE estimate
    d = 1.0 / (np.log(mu).mean())
    return d


# ---------------------------------------------------------------------------
# 5. INTERPOLATION EXPERIMENT
# ---------------------------------------------------------------------------

def latent_interpolation_quality(ae, X, labels, label_names, n_pairs=20):
    """
    Test whether interpolating in latent space between same-class examples
    gives lower reconstruction error than between different-class examples.
    Returns dict of results.
    """
    Z, _ = ae.encode(X)
    results = {"same_class_loss": [], "diff_class_loss": []}

    rng = np.random.RandomState(SEED)
    for _ in range(n_pairs):
        # Same class pair
        cls = rng.randint(0, len(label_names))
        idx = np.where(labels == cls)[0]
        if len(idx) < 2:
            continue
        i, j = rng.choice(idx, 2, replace=False)
        alpha = rng.uniform(0, 1)
        z_interp = alpha * Z[i] + (1 - alpha) * Z[j]
        x_hat, _ = ae.decode(z_interp[None])
        x_mid = alpha * X[i] + (1 - alpha) * X[j]
        results["same_class_loss"].append(np.mean((x_mid - x_hat) ** 2))

        # Different class pair
        cls2 = rng.randint(0, len(label_names))
        while cls2 == cls:
            cls2 = rng.randint(0, len(label_names))
        idx2 = np.where(labels == cls2)[0]
        k = rng.choice(idx2)
        z_interp2 = alpha * Z[i] + (1 - alpha) * Z[k]
        x_hat2, _ = ae.decode(z_interp2[None])
        x_mid2 = alpha * X[i] + (1 - alpha) * X[k]
        results["diff_class_loss"].append(np.mean((x_mid2 - x_hat2) ** 2))

    results["same_class_mean"] = float(np.mean(results["same_class_loss"]))
    results["diff_class_mean"] = float(np.mean(results["diff_class_loss"]))
    return results


# ---------------------------------------------------------------------------
# 6. FIGURES
# ---------------------------------------------------------------------------

COLORS = ['#e41a1c', '#377eb8', '#4daf4a', '#ff7f00', '#984ea3']

def fig_sample_patterns(sims, labels, label_names):
    """Figure 1: Sample patterns from each regime at 3 timepoints."""
    fig, axes = plt.subplots(len(label_names), 3, figsize=(8, 10))
    n_frames = sims.shape[1]
    frame_idx = [n_frames//5, n_frames//2, n_frames-1]

    for row, name in enumerate(label_names):
        idx = np.where(labels == row)[0][0]
        for col, fi in enumerate(frame_idx):
            ax = axes[row, col]
            ax.imshow(sims[idx, fi, 0], cmap='RdBu_r', vmin=0, vmax=1,
                      interpolation='nearest')
            ax.axis('off')
            if col == 0:
                ax.set_ylabel(name, fontsize=11, rotation=90, labelpad=40,
                              va='center')
            if row == 0:
                ax.set_title(f't={fi}', fontsize=10)

    fig.suptitle('Figure 1: Gray-Scott Patterns Across Regimes', fontsize=13,
                 fontweight='bold', y=1.01)
    plt.tight_layout()
    path = f"{FIGURE_DIR}/fig1_patterns.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved {path}")


def fig_training_loss(ae):
    """Figure 2: Autoencoder training loss."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ae.train_losses, color='#377eb8', lw=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('MSE Loss', fontsize=12)
    ax.set_title('Figure 2: Autoencoder Training Loss', fontsize=13,
                 fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = f"{FIGURE_DIR}/fig2_training_loss.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


def fig_pca_latent(Z, labels, label_names):
    """Figure 3: PCA of latent space coloured by regime."""
    pca = PCA(n_components=2)
    Z2 = pca.fit_transform(Z)

    fig, ax = plt.subplots(figsize=(8, 6))
    for i, name in enumerate(label_names):
        mask = labels == i
        ax.scatter(Z2[mask, 0], Z2[mask, 1], c=COLORS[i], label=name,
                   s=60, alpha=0.8, edgecolors='white', linewidths=0.3)

    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontsize=12)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', fontsize=12)
    ax.set_title('Figure 3: PCA of Latent Space', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    path = f"{FIGURE_DIR}/fig3_pca_latent.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")
    return pca


def fig_tsne_latent(Z, labels, label_names):
    """Figure 4: t-SNE of latent space."""
    print("  Computing t-SNE...")
    tsne = TSNE(n_components=2, perplexity=20, random_state=SEED, max_iter=1000)
    Z2 = tsne.fit_transform(Z)

    fig, ax = plt.subplots(figsize=(8, 6))
    for i, name in enumerate(label_names):
        mask = labels == i
        ax.scatter(Z2[mask, 0], Z2[mask, 1], c=COLORS[i], label=name,
                   s=60, alpha=0.8, edgecolors='white', linewidths=0.3)

    ax.set_xlabel('t-SNE 1', fontsize=12)
    ax.set_ylabel('t-SNE 2', fontsize=12)
    ax.set_title('Figure 4: t-SNE of Latent Space', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    path = f"{FIGURE_DIR}/fig4_tsne_latent.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


def fig_pca_comparison(Z_ae, Z_hand, labels, label_names):
    """Figure 5: PCA comparison — autoencoder vs hand-crafted features."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, Z, title in zip(axes,
                             [Z_ae, Z_hand],
                             ['Autoencoder Latent', 'Hand-crafted Features']):
        pca = PCA(n_components=2)
        Z2 = pca.fit_transform(StandardScaler().fit_transform(Z))
        for i, name in enumerate(label_names):
            mask = labels == i
            ax.scatter(Z2[mask, 0], Z2[mask, 1], c=COLORS[i], label=name,
                       s=50, alpha=0.8, edgecolors='white', linewidths=0.3)
        ax.set_title(f'Figure 5: {title}\n'
                     f'(PC1={pca.explained_variance_ratio_[0]*100:.1f}%, '
                     f'PC2={pca.explained_variance_ratio_[1]*100:.1f}%)',
                     fontsize=11, fontweight='bold')
        ax.set_xlabel('PC1', fontsize=11)
        ax.set_ylabel('PC2', fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.2)

    plt.tight_layout()
    path = f"{FIGURE_DIR}/fig5_comparison.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


def fig_variance_explained(Z, label):
    """Figure 6: Cumulative variance explained by PCA dims."""
    pca = PCA()
    pca.fit(Z)
    cum_var = np.cumsum(pca.explained_variance_ratio_)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(1, len(cum_var)+1), cum_var * 100,
            color='#4daf4a', lw=2, marker='o', markersize=4)
    ax.axhline(90, color='gray', ls='--', lw=1, label='90% threshold')
    ax.axhline(95, color='red',  ls='--', lw=1, label='95% threshold')

    # Mark where 90% and 95% are reached
    d90 = np.searchsorted(cum_var, 0.90) + 1
    d95 = np.searchsorted(cum_var, 0.95) + 1
    ax.axvline(d90, color='gray', ls=':', lw=1)
    ax.axvline(d95, color='red',  ls=':', lw=1)
    ax.text(d90+0.2, 50, f'd={d90}', color='gray', fontsize=9)
    ax.text(d95+0.2, 40, f'd={d95}', color='red',  fontsize=9)

    ax.set_xlabel('Number of PCA Components', fontsize=12)
    ax.set_ylabel('Cumulative Variance Explained (%)', fontsize=12)
    ax.set_title(f'Figure 6: Intrinsic Dimensionality — {label}',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = f"{FIGURE_DIR}/fig6_variance_explained.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")
    return d90, d95


def fig_interpolation(ae, X, labels, label_names):
    """Figure 7: Latent space interpolation — same vs cross class."""
    Z, _ = ae.encode(X)
    rng = np.random.RandomState(SEED + 1)

    fig, axes = plt.subplots(2, 6, figsize=(14, 5))
    alphas = np.linspace(0, 1, 6)

    for row, (title, same_class) in enumerate(
            [('Same-class interpolation', True),
             ('Cross-class interpolation', False)]):

        cls1 = 0
        idx1 = np.where(labels == cls1)[0]
        i = rng.choice(idx1)

        if same_class:
            j = rng.choice([x for x in idx1 if x != i])
        else:
            cls2 = 2
            idx2 = np.where(labels == cls2)[0]
            j = rng.choice(idx2)

        for col, alpha in enumerate(alphas):
            z_interp = (1 - alpha) * Z[i] + alpha * Z[j]
            x_hat, _ = ae.decode(z_interp[None])
            # Reshape to spatial — use first frame of U channel
            patch = int(np.sqrt(x_hat.shape[1] // (20 * 2)))
            frame0 = x_hat[0, :patch*patch].reshape(patch, patch)
            axes[row, col].imshow(frame0, cmap='RdBu_r', vmin=0, vmax=1)
            axes[row, col].axis('off')
            axes[row, col].set_title(f'α={alpha:.1f}', fontsize=8)

        axes[row, 0].set_ylabel(title, fontsize=9, rotation=90, labelpad=40,
                                va='center')

    fig.suptitle('Figure 7: Latent Space Interpolation', fontsize=13,
                 fontweight='bold')
    plt.tight_layout()
    path = f"{FIGURE_DIR}/fig7_interpolation.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved {path}")


def fig_reconstruction(ae, X, sims, labels, label_names):
    """Figure 8: Original vs reconstructed patterns."""
    Z, _ = ae.encode(X)
    X_hat, _ = ae.decode(Z)

    patch = int(np.sqrt(X.shape[1] // (20 * 2)))
    n = sims.shape[3]

    fig, axes = plt.subplots(len(label_names), 2, figsize=(6, 10))
    for row, name in enumerate(label_names):
        idx = np.where(labels == row)[0][0]
        # Original final frame U
        orig = sims[idx, -1, 0]
        axes[row, 0].imshow(orig, cmap='RdBu_r', vmin=0, vmax=1)
        axes[row, 0].axis('off')
        if row == 0:
            axes[row, 0].set_title('Original', fontsize=11)
        axes[row, 0].set_ylabel(name, fontsize=10, rotation=90, labelpad=40,
                                va='center')

        # Reconstructed patch
        rec = X_hat[idx, :patch*patch].reshape(patch, patch)
        axes[row, 1].imshow(rec, cmap='RdBu_r', vmin=0, vmax=1)
        axes[row, 1].axis('off')
        if row == 0:
            axes[row, 1].set_title('Reconstructed', fontsize=11)

    fig.suptitle('Figure 8: Original vs Reconstructed Patterns', fontsize=13,
                 fontweight='bold')
    plt.tight_layout()
    path = f"{FIGURE_DIR}/fig8_reconstruction.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# 7. CLASSIFICATION EXPERIMENT
# ---------------------------------------------------------------------------

def classification_experiment(Z_ae, Z_hand, labels):
    """
    Simple linear classification from latent features.
    Reports accuracy for autoencoder vs hand-crafted.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score

    results = {}
    for name, Z in [("autoencoder", Z_ae), ("handcrafted", Z_hand)]:
        Z_scaled = StandardScaler().fit_transform(Z)
        clf = LogisticRegression(max_iter=1000, random_state=SEED)
        scores = cross_val_score(clf, Z_scaled, labels, cv=5, scoring='accuracy')
        results[name] = {
            "mean_accuracy": float(scores.mean()),
            "std_accuracy":  float(scores.std()),
        }
        print(f"  {name}: {scores.mean()*100:.1f}% ± {scores.std()*100:.1f}%")
    return results


# ---------------------------------------------------------------------------
# 8. MAIN PIPELINE
# ---------------------------------------------------------------------------

def run_all():
    results = {}

    # --- Data generation ---
    sims, labels, params, label_names = generate_dataset(
        n_sims_per_class=30, n=64, steps=2000, n_frames=20)
    print(f"\nClasses: {label_names}")
    print(f"Simulations per class: 30, Total: {len(labels)}\n")

    # --- Figure 1 ---
    fig_sample_patterns(sims, labels, label_names)

    # --- Feature extraction ---
    print("Extracting spatiotemporal features...")
    X_flat = extract_features(sims, patch=32)
    X_hand = compute_temporal_statistics(sims)
    print(f"Flat feature dim: {X_flat.shape[1]}")
    print(f"Hand-crafted feature dim: {X_hand.shape[1]}\n")

    # --- Autoencoder training ---
    input_dim = X_flat.shape[1]
    latent_dim = 16
    print(f"Training autoencoder (input={input_dim}, latent={latent_dim})...")
    ae = NumpyAutoencoder(input_dim=input_dim, hidden_dim=128,
                          latent_dim=latent_dim, lr=5e-4)
    ae.fit(X_flat, epochs=80, batch_size=16)

    # --- Figure 2 ---
    fig_training_loss(ae)

    # --- Encode everything ---
    Z_ae, _ = ae.encode(X_flat)
    print(f"\nLatent space shape: {Z_ae.shape}")

    # --- Figures 3–4 ---
    fig_pca_latent(Z_ae, labels, label_names)
    fig_tsne_latent(Z_ae, labels, label_names)

    # --- Figure 5 ---
    fig_pca_comparison(Z_ae, X_hand, labels, label_names)

    # --- Figure 6: Intrinsic dimensionality ---
    print("\nEstimating intrinsic dimensionality...")
    d90, d95 = fig_variance_explained(Z_ae, "Autoencoder Latent Space")
    id_est = estimate_intrinsic_dim(Z_ae)
    print(f"  PCA dims for 90% variance: {d90}")
    print(f"  PCA dims for 95% variance: {d95}")
    print(f"  TwoNN intrinsic dim estimate: {id_est:.2f}")
    results["intrinsic_dim"] = {
        "pca_90pct": int(d90),
        "pca_95pct": int(d95),
        "twoNN_estimate": float(id_est),
        "latent_dim": int(latent_dim),
    }

    # --- Figure 7: Interpolation ---
    print("\nRunning interpolation experiment...")
    fig_interpolation(ae, X_flat, labels, label_names)
    interp_results = latent_interpolation_quality(ae, X_flat, labels, label_names)
    print(f"  Same-class interp loss:  {interp_results['same_class_mean']:.6f}")
    print(f"  Cross-class interp loss: {interp_results['diff_class_mean']:.6f}")
    results["interpolation"] = {
        "same_class_mse":  interp_results["same_class_mean"],
        "diff_class_mse":  interp_results["diff_class_mean"],
        "ratio": interp_results["diff_class_mean"] / max(interp_results["same_class_mean"], 1e-10),
    }

    # --- Figure 8 ---
    fig_reconstruction(ae, X_flat, sims, labels, label_names)

    # --- Classification ---
    print("\nLinear classification experiment...")
    clf_results = classification_experiment(Z_ae, X_hand, labels)
    results["classification"] = clf_results

    # --- Final reconstruction loss ---
    X_hat, _ = ae.decode(Z_ae)
    recon_loss = float(np.mean((X_flat - X_hat) ** 2))
    results["reconstruction_mse"] = recon_loss
    print(f"\nFinal reconstruction MSE: {recon_loss:.6f}")

    # --- Save results ---
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nResults saved to results.json")
    print("\n=== EXPERIMENT COMPLETE ===")
    print(f"Figures saved to {FIGURE_DIR}/")
    return results, ae, sims, labels, label_names, Z_ae, X_flat


if __name__ == "__main__":
    results, ae, sims, labels, label_names, Z_ae, X_flat = run_all()
    print("\nKey Results Summary:")
    print(f"  Intrinsic dim (TwoNN): {results['intrinsic_dim']['twoNN_estimate']:.2f} / {16} latent dims")
    print(f"  PCA dims @ 90% var:    {results['intrinsic_dim']['pca_90pct']}")
    print(f"  Interp ratio (cross/same): {results['interpolation']['ratio']:.3f}")
    print(f"  AE classification acc: {results['classification']['autoencoder']['mean_accuracy']*100:.1f}%")
    print(f"  HC classification acc: {results['classification']['handcrafted']['mean_accuracy']*100:.1f}%")

"""Covariance-variance pass and k-means mask for the meta-modal representation loss (paper eq. 6-9).

For every whitened layer of the meta encoder, the covariance of the SAR and the optical features of
each tile is taken (eq. 4), the variance between the two is S = 1/2 [(S_sar - mu)^2 + (S_opt - mu)^2]
with mu their mean (eq. 6-7), and S is averaged over the tiles seen (eq. 8). The upper-triangular
entries are clustered with 1-D k-means; the mask keeps the "modality-sensitive" entries (eq. 9).
Everything runs under no_grad with the encoder in eval mode, as the official conduct_mask_matrix.

Official choices kept: k = 10 clusters and the mask = every entry outside the lowest-variance
cluster (mmr.py: num_sensitive = n - count(cluster 0)). `rule="highest"` instead keeps only the
top cluster, the literal reading of eq. 9. Both cluster the upper triangle alone with Lloyd's
iterations from quantile seeds. `rule="official"` reproduces the official computation exactly: it
clusters the whole C x C matrix (zeros off the upper triangle included), which keeps far more entries
(about 86-94% of the stage-1/2 pairs vs 63-70% for the default rule), with the exact kmeans1d package when it is
installed and a three-start Lloyd fallback otherwise (masks.pt records which).
"""

import numpy as np
import torch

from sar_optical_prototype.baselines.metars.losses import covariance


def kmeans_1d(x, k, iters=200):
    """Labels of 1-D values `x` in k clusters, numbered in increasing centroid order."""
    x = np.asarray(x, dtype=np.float64)
    centroids = np.quantile(x, (np.arange(k) + 0.5) / k)
    for _ in range(iters):
        labels = np.abs(x[:, None] - centroids[None]).argmin(1)
        new = np.array([x[labels == j].mean() if (labels == j).any() else centroids[j] for j in range(k)])
        if np.allclose(new, centroids):
            break
        centroids = new
    order = np.argsort(centroids)
    rank = np.empty(k, dtype=np.int64)
    rank[order] = np.arange(k)
    return rank[labels], centroids[order]


def kmeans_1d_best(x, k, iters=300):
    """1-D k-means labels (increasing centroid order): the exact `kmeans1d` package the official code uses
    when it is installed, else the lowest-SSE of three deterministic Lloyd starts. The starts matter for
    the official rule, whose input is about half exact zeros, where quantile seeds alone coincide."""
    x = np.asarray(x, dtype=np.float64)
    try:
        import kmeans1d
        labels, _ = kmeans1d.cluster(x, k)
        return np.asarray(labels, dtype=np.int64), "kmeans1d"
    except ImportError:
        pass
    uniq = np.unique(x)
    starts = [np.quantile(x, (np.arange(k) + 0.5) / k), np.quantile(uniq, (np.arange(k) + 0.5) / k),
              np.linspace(x.min(), x.max(), k)]
    best = None
    for c in starts:
        c = np.sort(c)
        for _ in range(iters):
            labels = np.searchsorted((c[1:] + c[:-1]) / 2, x)          # nearest centroid, centroids sorted
            new = np.sort([x[labels == j].mean() if (labels == j).any() else c[j] for j in range(k)])
            if np.allclose(new, c):
                break
            c = new
        labels = np.searchsorted((c[1:] + c[:-1]) / 2, x)
        sse = float(((x - c[labels]) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, labels)
    return best[1], "lloyd"


def official_mask(var, k=10):
    """The official CovMatrix_mmr.set_mask_matrix: the strict upper triangle of the variance with zeros
    everywhere else, k-means over all C x C values, num_sensitive = C^2 - |cluster 0|, and the mask = the
    num_sensitive largest values. The zeros (about half the matrix) pull cluster 0 towards 0, so far more
    entries are kept than by clustering the upper triangle alone. The mask is upper-triangular as the
    official one; L_mmr divides by its sum, so with a symmetric covariance the loss equals the official."""
    c = var.shape[0]
    iu = np.triu_indices(c, 1)
    full = np.zeros((c, c))
    full[iu] = np.asarray(var, dtype=np.float64)[iu]
    flat = full.ravel()
    labels, method = kmeans_1d_best(flat, k)
    n_sensitive = int(flat.size - (labels == 0).sum())
    mask = np.zeros(flat.size, np.float32)
    mask[np.argsort(-flat, kind="stable")[:n_sensitive]] = 1               # torch.topk(var_flatten, n_sensitive)
    return torch.from_numpy(mask.reshape(c, c)), method


def mask_from_variance(var, k=10, rule="all_but_lowest"):
    """(C, C) variance-of-covariance -> 0/1 mask over the off-diagonal entries (symmetric, or upper-triangular
    for rule="official")."""
    if rule == "official":
        return official_mask(var, k)[0]
    c = var.shape[0]
    iu = np.triu_indices(c, 1)
    labels, _ = kmeans_1d(np.asarray(var, dtype=np.float64)[iu], k)
    if rule == "all_but_lowest":
        keep = labels > 0
    elif rule == "highest":
        keep = labels == k - 1
    else:
        raise ValueError(f"unknown mask rule {rule!r}; use all_but_lowest, highest or official")
    mask = np.zeros((c, c), np.float32)
    mask[iu] = keep
    return torch.from_numpy(mask + mask.T)


def pair_variance(w_sar, w_rgb):
    """(B, C, C) variance between the SAR and optical covariances of each sample (eq. 6-7)."""
    cs, co = covariance(w_sar), covariance(w_rgb)
    mu = (cs + co) / 2
    return ((cs - mu) ** 2 + (co - mu) ** 2) / 2


@torch.no_grad()
def covariance_variance(model, loader, device, amp_dtype=None):
    """Average variance-of-covariance per whitened layer over every tile of `loader` (eq. 8).

    `model.whitened(sar, rgb)` must return the two lists of instance-normalised maps.
    """
    was_training = model.training
    model.eval()
    total, count = None, 0
    for batch in loader:
        sar, rgb = batch["sar"].to(device), batch["rgb"].to(device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            w_sar, w_rgb = model.whitened(sar, rgb)
        var = [pair_variance(a, b).sum(0).cpu() for a, b in zip(w_sar, w_rgb)]
        total = var if total is None else [t + v for t, v in zip(total, var)]
        count += sar.shape[0]
    model.train(was_training)
    return [t / count for t in total]


def compute_masks(model, loader, device, clusters=10, rule="all_but_lowest", amp_dtype=None):
    """Variance pass + clustering; returns a dict that can be saved with torch.save."""
    variance = covariance_variance(model, loader, device, amp_dtype)
    if rule == "official":
        made = [official_mask(v.numpy(), clusters) for v in variance]
        masks, kmeans = [m for m, _ in made], made[0][1] if made else None
    else:
        masks, kmeans = [mask_from_variance(v.numpy(), clusters, rule) for v in variance], "lloyd"
    # share of the upper-triangle entries kept (symmetric masks: the same as over both triangles)
    fraction = [float(m[tuple(torch.triu_indices(m.shape[0], m.shape[0], 1))].mean()) for m in masks]
    return {"masks": masks, "variance": variance, "clusters": clusters, "rule": rule, "kmeans": kmeans,
            "fraction": fraction}

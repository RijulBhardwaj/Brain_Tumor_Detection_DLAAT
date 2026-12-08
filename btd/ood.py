"""Out-of-distribution scores on pooled embeddings / logits: Mahalanobis distance and energy."""
from __future__ import annotations

import numpy as np


def energy_score(logits: np.ndarray, t: float = 1.0) -> np.ndarray:
    """Negative free energy -T*logsumexp(logits/T); HIGHER = more out-of-distribution."""
    z = logits / t
    m = z.max(axis=1)
    return -t * (m + np.log(np.exp(z - m[:, None]).sum(axis=1)))


def fit_mahalanobis(emb: np.ndarray, y: np.ndarray, n_classes: int, shrink: float = 1e-2) -> dict:
    """Class-conditional means with one tied, shrunk covariance (Lee et al. 2018)."""
    means = np.stack([emb[y == c].mean(0) for c in range(n_classes)])
    centred = emb - means[y]
    cov = centred.T @ centred / len(emb)
    cov = (1 - shrink) * cov + shrink * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
    return {"means": means.astype(np.float32), "precision": np.linalg.inv(cov).astype(np.float32)}


def mahalanobis_score(emb: np.ndarray, stats: dict) -> np.ndarray:
    """Squared Mahalanobis distance to the closest class mean; HIGHER = more out-of-distribution."""
    d = emb[:, None, :] - stats["means"][None]
    return np.einsum("nci,ij,ncj->nc", d, stats["precision"], d).min(axis=1)

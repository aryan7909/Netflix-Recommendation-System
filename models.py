"""Collaborative-filtering and matrix-factorisation models built on
NumPy / SciPy / scikit-learn (no Surprise dependency)."""
import numpy as np
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD


def keep_top_k(sim, k):
    """Keep only the top-k largest similarities per row; zero out the rest."""
    if k >= sim.shape[1]:
        return sim
    out = np.zeros_like(sim)
    top_idx = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
    row_idx = np.arange(sim.shape[0])[:, None]
    out[row_idx, top_idx] = sim[row_idx, top_idx]
    return out


def user_based_cf(R_dense, mask, user_means, k=40):
    """Return a dense (users x movies) prediction matrix from user-based CF."""
    R_centered = (R_dense - user_means[:, None]) * mask
    sim = cosine_similarity(R_centered).astype(np.float32)
    np.fill_diagonal(sim, 0.0)
    sim = keep_top_k(sim, k)
    numer = sim @ R_centered
    denom = np.abs(sim) @ mask
    pred = user_means[:, None] + np.divide(numer, denom,
                                           out=np.zeros_like(numer), where=denom > 0)
    return np.clip(pred, 1, 5)


def item_based_cf(R_sparse, R_dense, mask, item_means, k=40):
    """Return a dense prediction matrix from item-based CF (sparse similarity input)."""
    sim = cosine_similarity(R_sparse.T).astype(np.float32)
    np.fill_diagonal(sim, 0.0)
    sim = keep_top_k(sim, k)
    centered = (R_dense - item_means[None, :]) * mask
    numer = centered @ sim
    denom = mask @ np.abs(sim)
    pred = item_means[None, :] + np.divide(numer, denom,
                                           out=np.zeros_like(numer), where=denom > 0)
    return np.clip(pred, 1, 5), sim


def svd_mf(R_centered, user_means, n_factors=50, seed=42):
    """Matrix factorisation via TruncatedSVD on the user-mean-centred matrix."""
    svd = TruncatedSVD(n_components=n_factors, random_state=seed)
    user_factors = svd.fit_transform(R_centered)
    item_factors = svd.components_
    pred = user_means[:, None] + user_factors @ item_factors
    return np.clip(pred, 1, 5)

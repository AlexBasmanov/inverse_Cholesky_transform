import numpy as np
from scipy.signal import fftconvolve


def fractal_noise(n: int, H: float, rng) -> np.ndarray:
    j = np.arange(1, n, dtype=float)
    k = np.r_[1.0, np.cumprod((j - 1 + H - 0.5) / j)]
    return fftconvolve(rng.standard_normal(n), k, mode="full")[:n]


def gamma_rank_replace(X: np.ndarray, mean_target: float, std_target: float, rng) -> np.ndarray:
    a = 1.0 / (std_target / mean_target) ** 2
    b = mean_target / a
    G = rng.gamma(shape=a, scale=b, size=X.shape)

    x = np.ravel(np.asarray(X, float))
    g = np.ravel(G)
    idx_x = np.argsort(x)
    idx_g = np.argsort(g)
    out = np.empty_like(x)
    out[idx_x] = g[idx_g]
    return out.reshape(X.shape)

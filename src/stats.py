import numpy as np


def zscore(x: np.ndarray, axis: int = 0, ddof: int = 1) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    valid = np.isfinite(x)
    n = np.sum(valid, axis=axis, keepdims=True)
    mu = np.sum(np.where(valid, x, 0.0), axis=axis, keepdims=True) / np.maximum(n, 1)

    centered = np.zeros_like(x)
    np.subtract(x, mu, out=centered, where=valid)
    sd = np.sqrt(np.sum(centered**2, axis=axis, keepdims=True) / np.maximum(n - ddof, 1))

    out = np.full_like(x, np.nan)
    ok = valid & (n >= 2) & (n > ddof)
    np.divide(centered, sd, out=out, where=ok & (sd > 0))
    out[ok & (sd == 0)] = 0.0
    return out


def corr_pairwise(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 2:
        return np.nan
    x0 = x[m] - np.mean(x[m])
    y0 = y[m] - np.mean(y[m])
    den = np.sqrt(np.dot(x0, x0) * np.dot(y0, y0))
    return float(np.dot(x0, y0) / den) if den > 0 else np.nan


def corr_complete_rows(X: np.ndarray) -> np.ndarray:
    row_ok = np.all(np.isfinite(X), axis=1)
    Xc = X[row_ok]
    if Xc.shape[0] < 3:
        return np.full((X.shape[1], X.shape[1]), np.nan)
    R = np.corrcoef(Xc, rowvar=False)
    R = np.asarray(R, float)
    R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 1.0)
    return R


def trend_score(Ywin: np.ndarray) -> np.ndarray:
    Y = np.asarray(Ywin, float)
    Lw, N = Y.shape
    out = np.full(N, np.nan, dtype=float)

    good = np.all(np.isfinite(Y), axis=0)
    if not np.any(good):
        return out

    x = np.arange(Lw, dtype=float)
    xc = x - x.mean()
    den = np.sum(xc ** 2)

    Yg = Y[:, good]
    b = (xc[:, None] * (Yg - Yg.mean(axis=0)[None, :])).sum(axis=0) / den
    a = Yg.mean(axis=0) - b * x.mean()

    regr = a[None, :] + b[None, :] * x[:, None]
    delta = regr[-1, :] - regr[0, :]
    sigma = np.std(Yg - regr, axis=0, ddof=1)

    ok = np.isfinite(sigma) & (sigma > 0)
    vals = np.full(Yg.shape[1], np.nan, dtype=float)
    vals[ok] = delta[ok] / sigma[ok]

    out[good] = vals
    return out


def dfa2(x: np.ndarray, s_min: int = 6, s_max: int = None, n_scales: int = 14):
    x = np.asarray(x, dtype=float)
    valid = np.flatnonzero(np.isfinite(x))
    x = x[valid[0]:valid[-1] + 1]

    n = x.size
    upper = min(n // 4, s_max if s_max is not None else n // 4)
    scales = np.unique(np.geomspace(s_min, upper, n_scales).astype(int))
    profile = np.cumsum(x - np.mean(x))
    fluct = np.empty(scales.size)

    for i, s in enumerate(scales):
        windows = profile[:(n // s) * s].reshape(-1, s)
        t = np.linspace(-1, 1, s)
        design = np.column_stack([np.ones(s), t, t**2])
        trend = (design @ np.linalg.lstsq(design, windows.T, rcond=None)[0]).T
        fluct[i] = np.sqrt(np.mean((windows - trend)**2))

    good = np.isfinite(fluct) & (fluct > 0)
    scales, fluct = scales[good], fluct[good]
    H_hat = float(np.polyfit(np.log(scales), np.log(fluct), 1)[0])
    return scales, fluct, H_hat
import io
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from py_banshee.rankcorr import NormalTransform
from py_banshee.prediction import inference


def icd(x: np.ndarray, r: np.ndarray) -> np.ndarray:
    w = cholesky(r, lower=False, check_finite=False)
    return solve_triangular(w.swapaxes(-1, -2), x.swapaxes(-1, -2), lower=True, check_finite=False).swapaxes(-1, -2)


def npbn(stats0: np.ndarray, X: np.ndarray, sample_size: int = 10000) -> np.ndarray:
    T, N = X.shape
    p = stats0.shape[1]
    n_cell = p + 1
    stats_rep = np.tile(stats0, (N, 1))
    trw_vec = np.reshape(X, (-1, 1), order="F")
    stats1 = np.hstack([stats_rep, trw_vec])

    idx_tree = np.tile(np.arange(N), (T, 1)).reshape(-1, order="F")
    idx_date = np.tile(np.arange(T, dtype=int), N)
    row_ok = np.all(np.isfinite(stats1), axis=1)
    if not np.any(row_ok):
        return np.full_like(X, np.nan)

    stats1_used = stats1[row_ok]
    idx_tree_ok = idx_tree[row_ok]
    idx_date_ok = idx_date[row_ok]
    colnames = [f"C{j:02d}" for j in range(1, p + 1)] + ["TRW"]
    stats1_df = pd.DataFrame(stats1_used, columns=colnames)
    values_np = stats1_df.iloc[:, :-1].to_numpy()

    Z, _ = NormalTransform(stats1_df)
    R_Banshee = (6 / np.pi) * np.arcsin(
        np.corrcoef(Z.to_numpy(), rowvar=False) / 2
    )
    with redirect_stdout(io.StringIO()):
        F = inference(
            Nodes=list(range(0, n_cell - 1)),
            Values=values_np,
            R=R_Banshee,
            DATA=stats1_df,
            Output="mean",
            SampleSize=sample_size,
            Interp="next",
        )

    X_climate_attr = np.full_like(X, np.nan)
    X_climate_attr[idx_date_ok, idx_tree_ok] = np.asarray(F, float).reshape(-1)
    return X_climate_attr
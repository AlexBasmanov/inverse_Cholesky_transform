from pathlib import Path

import numpy as np
import pandas as pd


def parse_climdiv(path: Path) -> pd.DataFrame:
    rows = []
    miss_value = -9.99 if "pcpn" in path.name.lower() else -99.90

    with open(path, encoding="utf-8") as f:
        for line in f:
            if len(line) < 94 or not line[:10].isdigit():
                continue

            values = np.array([float(line[i:i + 7]) for i in range(10, 94, 7)])
            values[values == miss_value] = np.nan
            rows.append([int(line[:2]), int(line[2:4]), int(line[4:6]), int(line[6:10]), *values])

    return (pd.DataFrame(rows, columns=["state", "division", "element", "year", *range(1, 13)])
            .sort_values(["state", "division", "element", "year"])
            .reset_index(drop=True))


def sep_aug(M: np.ndarray) -> np.ndarray:
    vec = M.T.flatten(order="F")
    vec = vec[8:-4]
    return np.reshape(vec, (12, -1), order="F").T


def monthly_blocks(M: np.ndarray, max_lag: int = 4) -> np.ndarray:
    T = M.shape[0]
    return np.hstack([
        np.vstack([np.full((lag, 12), np.nan), M[:T - lag]]) if lag > 0 else M.copy()
        for lag in range(max_lag, -1, -1)
    ])

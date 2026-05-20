import io
from contextlib import redirect_stdout

import pandas as pd

from py_banshee.rankcorr import bn_rankcorr
from py_banshee.prediction import inference

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from scipy.linalg import cholesky, solve_triangular
from scipy.signal import fftconvolve

# config

SAVE_OUTPUTS = True

SEED = 9

N_TREES = 64
N_FACTORS = 16
L = 2**8

H_TRW = 1.0
H_FACTOR = 0.7

TRW_MEAN = 100.0
TRW_STD = 50.0

R_CLIM = 0.2

PULSE_AMP = -2 * np.array([1.0, 0.5, 0.9, 1.0, 0.6, 1.0, 0.6, 0.9, 0.3], float)

PULSE_START_FRAC = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], float)

PULSE_WIDTH = 10

NPBN_SAMPLE_SIZE = 10000

C_REF = "k"
C_IC = "#d95f02"
C_NPBN = "#8c2d04"

C_BASE = "#1f78b4"
C_BASE_LIGHT = "#cfe8f3"

# paths

def resolve_root() -> Path:
    cwd = Path.cwd().resolve()
    if cwd.name == "scripts":
        return cwd.parent
    return cwd

ROOT = resolve_root()

RESULTS = ROOT / "results" / "SYNT_IC_NPBN"
RESULTS.mkdir(parents=True, exist_ok=True)

# helpers

def zscore_nan(x: np.ndarray, axis: int = 0, ddof: int = 1) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=float)

    if x.ndim == 1:
        m = np.isfinite(x)
        if m.sum() < 2:
            return out
        mu = np.mean(x[m])
        sd = np.std(x[m], ddof=ddof)
        if (not np.isfinite(sd)) or (sd == 0):
            out[m] = 0.0
        else:
            out[m] = (x[m] - mu) / sd
        return out

    n = np.sum(np.isfinite(x), axis=axis, keepdims=True)
    mu = np.nanmean(x, axis=axis, keepdims=True)
    sd = np.nanstd(x, axis=axis, ddof=ddof, keepdims=True)

    ok = (n >= 2) & np.isfinite(sd) & (sd > 0)
    out = (x - mu) / np.where(ok, sd, 1.0)
    out = np.where(ok, out, np.nan)

    zero = (n >= 2) & np.isfinite(sd) & (sd == 0)
    out = np.where(zero & np.isfinite(x), 0.0, out)

    return out

def corr_1d_pairwise(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 2:
        return np.nan
    x0 = x[m] - np.mean(x[m])
    y0 = y[m] - np.mean(y[m])
    den = np.sqrt(np.dot(x0, x0) * np.dot(y0, y0))
    return float(np.dot(x0, y0) / den) if den > 0 else np.nan

def long_memory_noise(n: int, H: float, rng: np.random.Generator) -> np.ndarray:
    if H == 0.5:
        return rng.standard_normal(n)
    k = (H - 0.5) * (np.arange(1, n + 1, dtype=float) ** (H - 1.5))
    return fftconvolve(rng.standard_normal(n), k, mode="full")[:n]

def ic_mult(X: np.ndarray, R: np.ndarray) -> np.ndarray:
    U = cholesky(R, lower=False, check_finite=False)
    return np.asarray(X, float) @ U

def ic(x: np.ndarray, r: np.ndarray) -> np.ndarray:
    w = cholesky(r, lower=False, check_finite=False)
    return solve_triangular(w.T, x.T, lower=True, check_finite=False).T

def npbn(stats0: np.ndarray,
         X: np.ndarray,
         sample_size: int = 10000) -> np.ndarray:

    T, N = X.shape
    p = stats0.shape[1]
    n_cell = p + 1
    ParentCell = [list(range(k)) for k in range(n_cell)]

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

    R_Banshee = bn_rankcorr(
        parent_cell=ParentCell,
        data=stats1_df,
        is_data=True,
        var_names=colnames,
        plot=False,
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

def rank_replace_with_gamma(X: np.ndarray, mean_target: float, std_target: float,
                            rng: np.random.Generator) -> np.ndarray:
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

def draw_boxgroups(ax, vals, labels, ylabel, title) -> None:
    data_box = []

    for v in vals:
        v = np.asarray(v, dtype=float).ravel()
        data_box.append(v[np.isfinite(v)])

    pos = np.arange(1, len(data_box) + 1)

    ax.boxplot(
        data_box,
        positions=pos,
        widths=0.4,
        patch_artist=True,
        showfliers=True,
        whis=1.5,
        boxprops=dict(facecolor=C_BASE_LIGHT, edgecolor=C_BASE, linewidth=1.2, alpha=1.0),
        whiskerprops=dict(color=C_BASE, linewidth=1.1),
        capprops=dict(color=C_BASE, linewidth=1.1),
        medianprops=dict(color=C_IC, linewidth=1.4),
        flierprops=dict(marker="+", markeredgecolor=C_IC, markersize=7, alpha=0.85),
    )

    ax.set_xticks(pos)
    ax.set_xticklabels(labels)
    ax.set_xlim(0.5, len(data_box) + 0.5)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    
# generate synthetic data

rng = np.random.RandomState(SEED)

X = np.column_stack([long_memory_noise(L, H_TRW, rng) for _ in range(N_TREES)])

R0 = np.eye(N_TREES, dtype=float)
for n in range(1, N_TREES):
    v = 0.5 * (1.0 - n / (N_TREES - 1))
    R0 += np.diag(np.full(N_TREES - n, v, dtype=float), k=n)
    R0 += np.diag(np.full(N_TREES - n, v, dtype=float), k=-n)

X = ic_mult(X, R0)
X = rank_replace_with_gamma(X, TRW_MEAN, TRW_STD, rng)
X = zscore_nan(X, axis=0, ddof=1)

Y = np.column_stack([long_memory_noise(L, H_FACTOR, rng) for _ in range(N_FACTORS)])
Y = zscore_nan(Y, axis=0, ddof=1)

X1 = np.concatenate(
    [np.repeat(Y[:, :, None], N_TREES, axis=2), X[:, None, :]],
    axis=1,
)

R1 = np.eye(N_FACTORS + 1, dtype=float)
R1[:N_FACTORS, -1] = R_CLIM
R1[-1, :N_FACTORS] = R_CLIM
# cholesky(R1, lower=False, check_finite=False)

data1 = np.empty_like(X1)
for n in range(N_TREES):
    data1[:, :, n] = ic_mult(X1[:, :, n], R1)

Xa = np.zeros(L, dtype=float)
pulse_start = np.round(PULSE_START_FRAC * L).astype(int) - 1

for a, s in zip(PULSE_AMP, pulse_start):
    i0 = max(0, int(s))
    i1 = min(L, i0 + PULSE_WIDTH)
    Xa[i0:i1] = a

data1[:, -1, :] += Xa[:, None]

data = data1[:, -1, :]
dates = np.arange(1, L + 1, dtype=int)

# IC climate rectification

X_reconstr = np.full_like(data, np.nan, dtype=float)

corr_raw = np.full(N_TREES, np.nan, dtype=float)
corr_ic = np.full(N_TREES, np.nan, dtype=float)

Xa_z = zscore_nan(Xa, axis=0, ddof=1)

for n in range(N_TREES):
    x_raw = data[:, n]
    x_raw_z = zscore_nan(x_raw, axis=0, ddof=1)

    corr_raw[n] = corr_1d_pairwise(x_raw_z, Xa_z)

    M = zscore_nan(data1[:, :, n], axis=0, ddof=1)
    R = np.corrcoef(M, rowvar=False)

    Z = ic(M, R)
    X_reconstr[:, n] = Z[:, -1]

    x_ic = X_reconstr[:, n]
    x_ic_z = zscore_nan(x_ic, axis=0, ddof=1)

    corr_ic[n] = corr_1d_pairwise(x_ic_z, Xa_z)

# NPBN climate rectification

X_npbn_attr = np.full_like(data, np.nan, dtype=float)
X_npbn = np.full_like(data, np.nan, dtype=float)

corr_npbn = np.full(N_TREES, np.nan, dtype=float)

for n in range(N_TREES):
    stats_n = zscore_nan(data1[:, :N_FACTORS, n], axis=0, ddof=1)
    x_n = zscore_nan(data[:, [n]], axis=0, ddof=1)

    X_npbn_attr[:, n] = npbn(
        stats0=stats_n,
        X=x_n,
        sample_size=NPBN_SAMPLE_SIZE,
    )[:, 0]

    X_npbn[:, n] = x_n[:, 0] - X_npbn_attr[:, n]

    x_npbn_z = zscore_nan(X_npbn[:, n], axis=0, ddof=1)

    corr_npbn[n] = corr_1d_pairwise(x_npbn_z, Xa_z)

# score consensus and residual climate dependence

mean_raw = np.nanmean(data, axis=1)
mean_npbn = np.nanmean(X_npbn, axis=1)
mean_ic = np.nanmean(X_reconstr, axis=1)
impact = Xa - np.nanmean(Xa)

abs_clim_raw = []
abs_clim_npbn = []
abs_clim_ic = []

for n in range(N_TREES):
    for f in range(N_FACTORS):
        abs_clim_raw.append(abs(corr_1d_pairwise(data[:, n], data1[:, f, n])))
        abs_clim_npbn.append(abs(corr_1d_pairwise(X_npbn[:, n], data1[:, f, n])))
        abs_clim_ic.append(abs(corr_1d_pairwise(X_reconstr[:, n], data1[:, f, n])))

# diagnostics

print(f"Median corr before rectification = {np.nanmedian(corr_raw):.4f}")
print(f"Median corr after NPBN           = {np.nanmedian(corr_npbn):.4f}")
print(f"Median corr after Pearson IC     = {np.nanmedian(corr_ic):.4f}")

print(f"Median |climate corr| before rectification = {np.nanmedian(abs_clim_raw):.4f}")
print(f"Median |climate corr| after NPBN           = {np.nanmedian(abs_clim_npbn):.4f}")
print(f"Median |climate corr| after Pearson IC     = {np.nanmedian(abs_clim_ic):.4f}")

# plot/save

fig = plt.figure(figsize=(14, 8), constrained_layout=True)
gs = fig.add_gridspec(2, 2, height_ratios=[2.2, 1.15])

ax0 = fig.add_subplot(gs[0, :])

for n in range(N_TREES):
    ax0.plot(
        dates,
        data[:, n],
        lw=1.0,
        alpha=0.10,
        zorder=1,
    )

ax0.plot(
    dates,
    mean_raw,
    color=C_BASE,
    lw=2.0,
    alpha=0.85,
    zorder=3,
)

ax0.plot(
    dates,
    mean_npbn,
    color=C_NPBN,
    lw=2.1,
    alpha=0.95,
    zorder=4,
)

ax0.plot(
    dates,
    mean_ic,
    color=C_IC,
    lw=2.2,
    zorder=5,
)

ax0.plot(
    dates,
    impact,
    color=C_REF,
    lw=2.0,
    ls="--",
    zorder=6,
)

handles = [
    Line2D([0], [0], color="0.45", lw=5.0, alpha=0.18),
    Line2D([0], [0], color=C_BASE, lw=2.0, alpha=0.85),
    Line2D([0], [0], color=C_NPBN, lw=2.1, alpha=0.95),
    Line2D([0], [0], color=C_IC, lw=2.2),
    Line2D([0], [0], color=C_REF, lw=2.0, ls="--"),
]

labels = [
    "Individual surrogate series",
    "Mean surrogate raw",
    "Mean NPBN result",
    "Mean IC result",
    "True intervention",
]

ax0.set_ylabel("Signal value")
ax0.set_title("Simulated TRW records and consensus intervention response")
leg = ax0.legend(handles, labels, loc="best", framealpha=0.90)
leg.set_zorder(100)
leg.get_frame().set_facecolor("white")

ax1 = fig.add_subplot(gs[1, 0])
draw_boxgroups(
    ax1,
    [corr_raw, corr_npbn, corr_ic],
    labels=["Raw surrogate", "NPBN result", "IC result"],
    ylabel="Pearson correlation with true intervention",
    title="Tree-wise correlation before and after climate rectification",
)

ax2 = fig.add_subplot(gs[1, 1])
draw_boxgroups(
    ax2,
    [abs_clim_raw, abs_clim_npbn, abs_clim_ic],
    labels=["Raw surrogate", "NPBN result", "IC result"],
    ylabel="|Pearson correlation with factor|",
    title="Residual dependence on general variability factors",
)

if SAVE_OUTPUTS:
    fig.savefig(RESULTS / "SYNT_IC_NPBN_panel.pdf", dpi=200, bbox_inches="tight")

plt.show()
# (0) Session setup

from pathlib import Path
import io
import os
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.cbook import boxplot_stats
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Patch

from scipy.linalg import cholesky, solve_triangular
from StatTools.analysis.dpcca import dpcca

from py_banshee.rankcorr import bn_rankcorr
from py_banshee.prediction import inference

SAVE_OUTPUTS = True

METHOD = "IC"   # "IC" | "NPBN"
SITE = "DMJ"  # "DMJ" | "EFK"

LAST_FIG_CLIMATE_WINDOW_ONLY = True

DEFOL_MAX_REDUCTION = -1.28
DEFOL_DURATION_YEARS = 8
DEFOL_BRIDGE_EVENTS = True
DEFOL_SERIES_END = True

OBR_FILTER_PERC = 25.0
OBR_FILTER_MIN_SERIES = 3
OBR_FILTER_MIN_DEFOL = 1

CLIM_N_MONTHS = 24

S = np.arange(5, 50, 2, dtype=int)

CONSENSUS_SCALES = 0
#   0  -> Pearson correlation
# < 0  -> DPCCA best/consensus by % defoliated correlation
# > 0  -> DPCCA best/consensus by median individual-tree correlation against ref-based NGSI

NPBN_SAMPLE_SIZE = 10000

C_RAW = "#32cd32"
C_REF = "k"
C_CORR = "#1b9e77"
C_DPCCA = "#7570b3"
C_FINAL = "#d95f02"

C_BASE = "#1f78b4"
C_BASE_LIGHT = "#cfe8f3"
C_GRID = "0.85"

def resolve_root() -> Path:
    env = os.environ.get("BCS_ROOT", "")
    if env:
        p = Path(env).resolve()
        if (p / "data").exists():
            return p

    cwd = Path.cwd().resolve()
    if cwd.name == "scripts" and (cwd.parent / "data").exists():
        return cwd.parent
    if (cwd / "data").exists() and (cwd / "scripts").exists():
        return cwd
    return cwd.parent

ROOT = resolve_root()

DATA_CLIMDIV = ROOT / "data" / "climdiv"

RESULTS = ROOT / "results" / f"{SITE.upper()}_{METHOD.upper()}"
RESULTS.mkdir(parents=True, exist_ok=True)

SITE_CONFIG = {
    "DMJ": {
        "data_dir": ROOT / "data" / "DMJ",
        "prefix": "dmj",
        "state": 5,
        "division": 5,
    },
    "EFK": {
        "data_dir": ROOT / "data" / "EFK",
        "prefix": "efk",
        "state": 29,
        "division": 2,
    },
}

def find_first(folder: Path, patterns: list[str]) -> Path:
    hits = []
    for pat in patterns:
        hits.extend(sorted(folder.glob(pat)))
    hits = list(dict.fromkeys(hits))
    if not hits:
        raise FileNotFoundError(f"No files found for patterns: {patterns}")
    return hits[0]
    
def corr_1d_pairwise(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 2:
        return np.nan
    x0 = x[m] - np.nanmean(x[m])
    y0 = y[m] - np.nanmean(y[m])
    den = np.sqrt(np.dot(x0, x0) * np.dot(y0, y0))
    return float(np.dot(x0, y0) / den) if den > 0 else np.nan

def rmse_1d_pairwise(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 2:
        return np.nan
    return float(np.sqrt(np.mean((x[m] - y[m]) ** 2)))

def monthly_to_sep_aug(M: np.ndarray) -> np.ndarray:
    vec = M.T.flatten(order="F")
    vec = vec[8:-4]
    return np.reshape(vec, (12, -1), order="F").T

def multi_year_monthly_blocks(M: np.ndarray, max_lag: int = 4) -> np.ndarray:
    T = M.shape[0]
    return np.hstack([
        np.vstack([np.full((lag, 12), np.nan), M[:T - lag]]) if lag > 0 else M.copy()
        for lag in range(max_lag, -1, -1)
    ])

def ic(x: np.ndarray, r: np.ndarray) -> np.ndarray:
    w = cholesky(r, lower=False, check_finite=False)
    return solve_triangular(w.T, x.T, lower=True, check_finite=False).T

def corr_complete_rows(X: np.ndarray) -> np.ndarray:
    row_ok = np.all(np.isfinite(X), axis=1)
    Xc = X[row_ok]
    if Xc.shape[0] < max(3, X.shape[1]):
        return np.full((X.shape[1], X.shape[1]), np.nan)
    R = np.corrcoef(Xc, rowvar=False)
    R = np.asarray(R, float)
    R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 1.0)
    return R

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
    
def mask_to_intervals(mask: np.ndarray) -> list[tuple[int, int]]:
    if mask.size == 0 or not np.any(mask):
        return []

    d = np.diff(mask.astype(int))
    starts = np.where(np.r_[mask[0], d == 1])[0]
    ends = np.where(np.r_[d == -1, mask[-1]])[0]

    return [(int(s), int(e)) for s, e in zip(starts, ends)]

def parse_climdiv_monthly_file(path: Path) -> pd.DataFrame:
    rows = []

    is_precip = "pcpn" in path.name.lower()
    miss_value = -9.99 if is_precip else -99.90

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if len(line) < 94:
                continue

            key = line[0:10]
            if not key.isdigit():
                continue

            state = int(line[0:2])
            division = int(line[2:4])
            element = int(line[4:6])
            year = int(line[6:10])

            vals = []
            ok = True
            for start in range(10, 94, 7):
                field = line[start:start + 7].strip()
                try:
                    v = float(field)
                except ValueError:
                    ok = False
                    break
                if np.isclose(v, miss_value):
                    v = np.nan
                vals.append(v)

            if (not ok) or (len(vals) != 12):
                continue

            rec = {
                "state": state,
                "division": division,
                "element": element,
                "year": year,
            }
            for m, v in enumerate(vals, start=1):
                rec[m] = v

            rows.append(rec)

    if not rows:
        raise ValueError(f"No valid monthly rows parsed from {path}")

    return (
        pd.DataFrame(rows)
        .sort_values(["state", "division", "element", "year"])
        .reset_index(drop=True)
    )
    
def mark_defoliation_events_from_z(x_z: np.ndarray,
                                   threshold: float = -1.28,
                                   duration_years: int = 8,
                                   bridge_events: bool = False,
                                   series_end_event: bool = False) -> np.ndarray:
    status_full = np.full(x_z.shape, np.nan, dtype=object)
    finite = np.isfinite(x_z)
    x_comp = x_z[finite]

    if x_comp.size == 0:
        return status_full

    status_comp = np.full(x_comp.shape, "nd", dtype=object)
    event_labels = {"defol", "max_defol", "bridge_defol", "series_end_defol"}

    neg = x_comp < 0
    if not np.any(neg):
        status_full[finite] = status_comp
        return status_full

    run_vals = []
    run_lens = []
    cur = bool(neg[0])
    ln = 1

    for v in neg[1:]:
        v = bool(v)
        if v == cur:
            ln += 1
        else:
            run_vals.append(cur)
            run_lens.append(ln)
            cur = v
            ln = 1

    run_vals.append(cur)
    run_lens.append(ln)

    run_ends = np.cumsum(run_lens) - 1
    run_starts = np.r_[0, run_ends[:-1] + 1]

    neg_run_idx = np.where(np.asarray(run_vals, dtype=bool))[0]
    starts = run_starts[neg_run_idx]
    ends = run_ends[neg_run_idx]

    for y in range(len(starts)):
        event_seq = np.arange(starts[y], ends[y] + 1)

        if np.any(np.isin(status_comp[event_seq], list(event_labels))):
            continue

        max_red = event_seq[np.argmin(x_comp[event_seq])]
        if x_comp[max_red] > threshold:
            continue

        # dfoliatR-compatible behavior:
        # adjacent negative runs separated by one positive year are evaluated together
        # regardless of bridge_events; bridge_events only labels the gap year.
        prev_flag = False
        if y > 0 and (event_seq.min() - ends[y - 1] == 2):
            prev_seq = np.arange(starts[y - 1], ends[y - 1] + 1)
            if not np.any(np.isin(status_comp[prev_seq], list(event_labels))):
                event_seq = np.arange(starts[y - 1], event_seq.max() + 1)
                prev_flag = True

        if y < len(starts) - 1 and (starts[y + 1] - event_seq.max() == 2):
            next_seq = np.arange(starts[y + 1], ends[y + 1] + 1)

            if np.min(x_comp[event_seq]) > np.min(x_comp[next_seq]):
                continue

            if (not prev_flag) and (y < len(starts) - 2):
                if starts[y + 2] - ends[y + 1] == 2:
                    next2_seq = np.arange(starts[y + 2], ends[y + 2] + 1)
                    if np.min(x_comp[event_seq]) > np.min(x_comp[next2_seq]):
                        continue

            event_seq = np.arange(event_seq.min(), ends[y + 1] + 1)

        se_flag = False
        if y == len(starts) - 1:
            if series_end_event:
                if (x_comp.size - 1 - ends[y]) < 2:
                    event_seq = np.arange(event_seq.min(), x_comp.size)
                    se_flag = True

                if (not se_flag) and (len(event_seq) < duration_years):
                    continue
            else:
                if len(event_seq) < duration_years:
                    continue
        else:
            if len(event_seq) < duration_years:
                continue

        status_comp[event_seq] = "defol"
        status_comp[max_red] = "max_defol"

        if se_flag:
            m = status_comp[event_seq] == "defol"
            status_comp[event_seq[m]] = "series_end_defol"
            
        # In dfoliatR, the gap year is labeled bridge_defol only when bridge_events=True.
        if y > 0 and bridge_events:
            left = event_seq.min()
            if left - 2 >= 0 and status_comp[left - 2] in event_labels:
                status_comp[left - 1] = "bridge_defol"

    status_full[finite] = status_comp
    return status_full
    
def site_outbreak_from_tree_matrix(years: np.ndarray,
                                   X: np.ndarray,
                                   threshold: float,
                                   duration_years: int,
                                   bridge_events: bool,
                                   series_end_event: bool,
                                   filter_perc: float,
                                   filter_min_series: int,
                                   filter_min_defol: int) -> tuple[pd.DataFrame, np.ndarray]:
    T, N = X.shape

    tree_z = np.full((T, N), np.nan, dtype=float)
    tree_status = np.full((T, N), np.nan, dtype=object)

    defol_events = ["defol", "max_defol", "bridge_defol", "series_end_defol"]

    for j in range(N):
        x_z = zscore_nan(X[:, j], axis=0, ddof=1)
        tree_z[:, j] = x_z

        if np.sum(np.isfinite(x_z)) < 3:
            continue

        tree_status[:, j] = mark_defoliation_events_from_z(
            x_z,
            threshold=threshold,
            duration_years=duration_years,
            bridge_events=bridge_events,
            series_end_event=series_end_event,
        )

    samp_depth = np.sum(np.isfinite(X), axis=1)

    is_defol = np.isin(tree_status, defol_events)

    num_defol = np.sum(is_defol, axis=1)
    num_max_defol = np.sum(tree_status == "max_defol", axis=1)

    perc_defol = np.full(T, np.nan, dtype=float)
    perc_max_defol = np.full(T, np.nan, dtype=float)

    np.divide(num_defol, samp_depth, out=perc_defol, where=samp_depth > 0)
    np.divide(num_max_defol, samp_depth, out=perc_max_defol, where=samp_depth > 0)

    perc_defol *= 100.0
    perc_max_defol *= 100.0

    mean_result = np.ma.mean(
        np.ma.masked_invalid(tree_z),
        axis=1
    ).filled(np.nan)

    strict_outbreak = (
        (perc_defol >= filter_perc) &
        (samp_depth >= filter_min_series) &
        (num_defol >= filter_min_defol)
    )

    outbreak_status = np.where(strict_outbreak, "outbreak", "not_obr").astype(object)

    if np.any(tree_status == "series_end_defol"):
        ev = mask_to_intervals(outbreak_status == "outbreak")
        if ev:
            last_start, last_end = ev[-1]
            if ((T - (last_end + 1)) < 3) and np.all(num_defol[last_end:T] > 0):
                outbreak_status[last_start:T] = "se_outbreak"

    outbreak_bool = np.isin(outbreak_status, ["outbreak", "se_outbreak"])

    tree_defol = np.full((T, N), np.nan, dtype=float)
    tree_defol[np.isfinite(X)] = 0.0
    tree_defol[is_defol] = 1.0

    outbreak_df = pd.DataFrame({
        "year": years,
        "samp_depth": samp_depth,
        "num_defol": num_defol,
        "perc_defol": perc_defol,
        "num_max_defol": num_max_defol,
        "perc_max_defol": perc_max_defol,
        "mean_result": mean_result,
        "outbreak_status": outbreak_status,
        "outbreak_bool": outbreak_bool,
    })

    return outbreak_df, tree_defol
    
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
    
class MiniBoxLegend:
    def __init__(self,
                 facecolor: str,
                 edgecolor: str,
                 mediancolor: str,
                 alpha: float = 1.0,
                 width_frac: float = 0.40) -> None:
        self.facecolor = facecolor
        self.edgecolor = edgecolor
        self.mediancolor = mediancolor
        self.alpha = alpha
        self.width_frac = width_frac
    
def plot_dpcca_scale_diagnostics(tree_corr_baseline: np.ndarray,
                                 tree_corr_dpcca: np.ndarray,
                                 scale_df: pd.DataFrame,
                                 corr_baseline: float,
                                 scales: np.ndarray,
                                 selected_scales: list[int] | None,
                                 title: str,
                                 save_name: str | None = None) -> None:

    class HandlerMiniBoxLegend(HandlerBase):
        def create_artists(self, legend, orig_handle,
                           xdescent, ydescent, width, height,
                           fontsize, trans):
            box_w = orig_handle.width_frac * width
            box_h = 0.42 * height
            box_x = xdescent + 0.5 * (width - box_w)
            box_y = ydescent + 0.5 * (height - box_h)
            y_mid = box_y + 0.5 * box_h

            rect = Rectangle(
                (box_x, box_y),
                box_w,
                box_h,
                facecolor=orig_handle.facecolor,
                edgecolor=orig_handle.edgecolor,
                linewidth=1.2,
                alpha=orig_handle.alpha,
                transform=trans,
            )

            med = Line2D(
                [box_x, box_x + box_w],
                [y_mid, y_mid],
                color=orig_handle.mediancolor,
                lw=1.4,
                transform=trans,
            )

            return [rect, med]

    fig, axes = plt.subplots(1, 2, figsize=(17, 5), constrained_layout=True)

    ax = axes[0]
    pos = np.arange(1, len(scales) + 1)
    xmin_bg = 0.45
    xmax_bg = len(scales) + 0.55

    base_vals = np.asarray(tree_corr_baseline, float)
    base_vals = base_vals[np.isfinite(base_vals)]

    if base_vals.size > 0:
        base_stats = boxplot_stats([base_vals], whis=1.5)[0]

        q1 = float(base_stats["q1"])
        med = float(base_stats["med"])
        q3 = float(base_stats["q3"])
        whislo = float(base_stats["whislo"])
        whishi = float(base_stats["whishi"])
        fliers = np.asarray(base_stats["fliers"], float)

        ax.add_patch(
            Rectangle(
                (xmin_bg, q1),
                xmax_bg - xmin_bg,
                q3 - q1,
                facecolor=C_BASE,
                edgecolor=C_BASE,
                linewidth=1.2,
                alpha=0.16,
                zorder=0,
            )
        )

        ax.hlines(
            [whislo, whishi],
            xmin_bg,
            xmax_bg,
            color=C_BASE,
            linewidth=1.1,
            zorder=0.4,
        )

        ax.hlines(
            med,
            xmin_bg,
            xmax_bg,
            color=C_FINAL,
            linewidth=1.4,
            zorder=0.5,
        )

        if fliers.size > 0:
            ax.hlines(
                fliers,
                xmin_bg,
                xmax_bg,
                color=C_FINAL,
                linewidth=0.7,
                alpha=0.75,
                zorder=0.3,
            )

    box_data = [
        np.asarray(tree_corr_dpcca[:, i], float)[np.isfinite(tree_corr_dpcca[:, i])]
        for i in range(tree_corr_dpcca.shape[1])
    ]

    bp = ax.boxplot(
        box_data,
        positions=pos,
        widths=0.55,
        patch_artist=True,
        showfliers=True,
        whis=1.5,
        manage_ticks=False,
        boxprops=dict(facecolor=C_BASE_LIGHT, edgecolor=C_BASE, linewidth=1.2, alpha=1.0),
        whiskerprops=dict(color=C_BASE, linewidth=1.1),
        capprops=dict(color=C_BASE, linewidth=1.1),
        medianprops=dict(color=C_FINAL, linewidth=1.4),
        flierprops=dict(marker="+", markeredgecolor=C_FINAL, markersize=7, alpha=0.85),
    )

    selected_scales = [] if selected_scales is None else [int(s) for s in selected_scales]
    scale_to_pos = {int(s): i + 1 for i, s in enumerate(scales)}

    for s in selected_scales:
        p = scale_to_pos.get(int(s))
        if p is None:
            continue

        box_idx = p - 1
        bp["boxes"][box_idx].set_facecolor(C_FINAL)
        bp["boxes"][box_idx].set_edgecolor(C_FINAL)
        bp["boxes"][box_idx].set_alpha(0.45)
        bp["medians"][box_idx].set_color("k")
        bp["medians"][box_idx].set_linewidth(1.6)

    y_vis = np.r_[base_vals, np.asarray(tree_corr_dpcca, float).ravel()]
    y_vis = y_vis[np.isfinite(y_vis)]

    if y_vis.size > 0:
        ymin = np.nanmin(y_vis)
        ymax = np.nanmax(y_vis)
        pad = 0.06 * (ymax - ymin) if ymax > ymin else 0.05
        ax.set_ylim(max(-1.0, ymin - pad), min(1.0, ymax + pad))

    ax.set_xticks(pos)
    ax.set_xticklabels([str(int(s)) for s in scales])
    ax.set_xlabel("Scale s")
    ax.set_ylabel("Pearson correlation")
    ax.set_title("Individual-tree correlation by IC mode")

    legend_handles = [
        MiniBoxLegend(
            facecolor=C_BASE_LIGHT,
            edgecolor=C_BASE,
            mediancolor=C_FINAL,
            alpha=1.0,
            width_frac=0.38,
        ),
        MiniBoxLegend(
            facecolor=C_BASE,
            edgecolor=C_BASE,
            mediancolor=C_FINAL,
            alpha=0.16,
            width_frac=0.82,
        ),
        Line2D([0], [0], color=C_FINAL, lw=0.8),
        Line2D([0], [0], marker="+", color=C_FINAL, linestyle="None",
               markersize=7, markeredgewidth=1.0),
    ]

    legend_labels = [
        "DPCCA IC",
        "Pearson IC",
        "Pearson IC outliers",
        "DPCCA IC outliers",
    ]

    ax.legend(
        legend_handles,
        legend_labels,
        handler_map={MiniBoxLegend: HandlerMiniBoxLegend()},
        loc="best",
    )

    ax = axes[1]

    x = scale_df["scale"].to_numpy(dtype=float)
    y = scale_df["perc_corr"].to_numpy(dtype=float)

    y_vis = y[np.isfinite(y)]
    if np.isfinite(corr_baseline):
        y_vis = np.r_[y_vis, corr_baseline]

    ymin = np.nanmin(y_vis)
    ymax = np.nanmax(y_vis)
    pad = 0.06 * (ymax - ymin) if (ymax > ymin) else 0.05
    ax.set_ylim(ymin - pad, ymax + pad)

    ybase = ax.get_ylim()[0]

    for xi, yi in zip(x, y):
        if np.isfinite(yi):
            ax.vlines(xi, ybase, yi, color=C_DPCCA, linewidth=1.2, alpha=0.9, zorder=1)

    ax.scatter(
        x,
        y,
        s=55,
        color=C_DPCCA,
        label="DPCCA IC",
        zorder=3,
    )

    if selected_scales:
        sel = scale_df["scale"].isin(selected_scales)
        ax.scatter(
            scale_df.loc[sel, "scale"],
            scale_df.loc[sel, "perc_corr"],
            s=90,
            color=C_FINAL,
            edgecolor="k",
            zorder=4,
            label="Selected scale(s)"
        )

    if np.isfinite(corr_baseline):
        ax.axhline(
            corr_baseline,
            color=C_CORR,
            lw=2,
            ls="--",
            label="Pearson IC"
        )

    ax.set_xticks(x)
    ax.set_xticklabels([str(int(v)) for v in x])
    ax.margins(x=0.15)

    ax.set_xlabel("Scale s")
    ax.set_ylabel("Pearson correlation with ref-based % defoliated")
    ax.set_title("% defoliated Pearson IC vs DPCCA IC")
    ax.legend(loc="best")

    fig.suptitle(title, fontsize=14)

    if SAVE_OUTPUTS and save_name:
        fig.savefig(RESULTS / Path(save_name).with_suffix(".pdf"), dpi=200, bbox_inches="tight")

    plt.show()

def plot_comparison(years_full: np.ndarray,
                                  ref_mean_ngsi_full: np.ndarray,
                                  ref_perc_defol_full: np.ndarray,
                                  ref_outbreak_full: np.ndarray,
                                  years_active: np.ndarray,
                                  raw_outbreak_active: np.ndarray | None,
                                  raw_perc_defol_active: np.ndarray | None,
                                  final_outbreak_active: np.ndarray,
                                  final_perc_defol_active: np.ndarray,
                                  final_label: str,
                                  raw_mean_result_active: np.ndarray | None = None,
                                  final_mean_result_active: np.ndarray | None = None,
                                  final_mean_label: str | None = None,
                                  xlim: tuple[int, int] | None = None,
                                  title: str = "",
                                  save_name: str | None = None,
                                  threshold_perc: float = OBR_FILTER_PERC) -> None:

    def add_obr_spans(ax, years, mask, color, alpha, zspan, zline):
        out = []
        for s, e in mask_to_intervals(mask):
            a, b = int(years[s]), int(years[e])
            x0, x1 = a - 0.5, b + 0.5
            ax.axvspan(x0, x1, color=color, alpha=alpha, zorder=zspan)
            ax.axvline(x0, color=C_REF, linestyle="--", linewidth=1.0, alpha=0.85, zorder=zline)
            ax.axvline(x1, color=C_REF, linestyle="--", linewidth=1.0, alpha=0.85, zorder=zline)
            out.append((a, b))
        return out

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True, constrained_layout=True)

    ref_intervals = []
    raw_intervals = []
    final_intervals = []

    ax = axes[0]

    ref_intervals = add_obr_spans(
        ax,
        years_full,
        ref_outbreak_full,
        color=C_GRID,
        alpha=1.0,
        zspan=0,
        zline=4,
    )

    if raw_outbreak_active is not None:
        raw_intervals = add_obr_spans(
            ax,
            years_active,
            raw_outbreak_active,
            color=C_RAW,
            alpha=0.18,
            zspan=1,
            zline=4,
        )

    final_intervals = add_obr_spans(
        ax,
        years_active,
        final_outbreak_active,
        color=C_FINAL,
        alpha=0.22,
        zspan=2,
        zline=4,
    )

    if raw_mean_result_active is not None:
        ax.plot(
            years_active,
            raw_mean_result_active,
            color=C_RAW,
            lw=2.0,
            ls=":",
            label="Mean raw (before processing)",
            zorder=5,
        )

    if final_mean_result_active is not None:
        ax.plot(
            years_active,
            final_mean_result_active,
            color=C_FINAL,
            lw=2.0,
            label=final_mean_label or f"Mean {METHOD} result (Reference-free)",
            zorder=6,
        )

    ax.plot(
        years_full,
        ref_mean_ngsi_full,
        color=C_REF,
        lw=2.0,
        label="Mean NGSI (Reference-based)",
        zorder=7,
    )

    ax.axhline(0.0, color="0.7", lw=1)

    handles, labels = ax.get_legend_handles_labels()

    if ref_intervals:
        handles.append(Patch(facecolor=C_GRID, edgecolor="none", label="Reference-based outbreak periods"))
        labels.append("Reference-based outbreak periods")

    if raw_intervals:
        handles.append(Patch(facecolor=C_RAW, alpha=0.18, edgecolor="none", label="Raw outbreak periods"))
        labels.append("Raw outbreak periods")

    if final_intervals:
        handles.append(Patch(facecolor=C_FINAL, alpha=0.22, edgecolor="none", label="Reference-free outbreak periods"))
        labels.append("Reference-free outbreak periods")

    if ref_intervals or raw_intervals or final_intervals:
        handles.append(Line2D([0], [0], color=C_REF, lw=1.0, ls="--", alpha=0.85))
        labels.append("Outbreak boundaries")

    ax.set_ylabel("Mean signal")
    ax.set_title(title)
    leg = ax.legend(handles, labels, loc="upper left", framealpha=0.90)
    leg.set_zorder(100)
    leg.get_frame().set_facecolor("white")
    ax = axes[1]

    add_obr_spans(
        ax,
        years_full,
        ref_outbreak_full,
        color=C_GRID,
        alpha=1.0,
        zspan=0,
        zline=4,
    )

    if raw_outbreak_active is not None:
        add_obr_spans(
            ax,
            years_active,
            raw_outbreak_active,
            color=C_RAW,
            alpha=0.18,
            zspan=1,
            zline=4,
        )

    add_obr_spans(
        ax,
        years_active,
        final_outbreak_active,
        color=C_FINAL,
        alpha=0.22,
        zspan=2,
        zline=4,
    )

    ax.bar(
        years_full,
        ref_perc_defol_full,
        width=1.0,
        color="0.2",
        alpha=0.85,
        label="NGSI % defoliated (Reference-based)",
        zorder=5,
    )

    if raw_perc_defol_active is not None:
        ax.step(
            years_active,
            raw_perc_defol_active,
            color=C_RAW,
            lw=2.2,
            ls=":",
            label="Raw (before processing)",
            zorder=6,
        )

    ax.step(
        years_active,
        final_perc_defol_active,
        color=C_FINAL,
        lw=2.2,
        label=final_label,
        zorder=7,
    )

    ax.axhline(
        threshold_perc,
        color=C_REF,
        lw=1.4,
        ls="--",
        alpha=0.85,
        label=f"Outbreak threshold ({threshold_perc:g}%)",
        zorder=8,
    )

    ax.set_ylabel("% defoliated")
    ax.set_xlabel("Year")
    leg = ax.legend(loc="upper left", framealpha=0.90)
    leg.set_zorder(100)
    leg.get_frame().set_facecolor("white")

    if xlim is not None:
        axes[0].set_xlim(xlim[0] - 0.5, xlim[1] + 0.5)

    if SAVE_OUTPUTS and save_name:
        fig.savefig(RESULTS / Path(save_name).with_suffix(".pdf"), dpi=200, bbox_inches="tight")

    plt.show()

    # (1) Load site data and build climate predictors

site_cfg = SITE_CONFIG[SITE]
data_site = site_cfg["data_dir"]
site_prefix = site_cfg["prefix"]
state_code = site_cfg["state"]
division_code = site_cfg["division"]

host_df = pd.read_csv(find_first(data_site, [f"{site_prefix}_host.csv", "*_host.csv"]))
ref_site_df = pd.read_csv(find_first(data_site, [f"{site_prefix}_outbreak_series.csv", "*_outbreak_series.csv"]))
defol_long_df = pd.read_csv(find_first(data_site, [f"{site_prefix}_defol_long.csv", "*_defol_long.csv"]))

host_cols = [c for c in host_df.columns if c != "year"]
years_full = host_df["year"].to_numpy(dtype=int)
N_trees = len(host_cols)

ref_full = ref_site_df.set_index("year").reindex(years_full)
ref_mean_ngsi_full = ref_full["mean_ngsi"].to_numpy(dtype=float)
ref_perc_defol_full = ref_full["perc_defol"].to_numpy(dtype=float)
ref_outbreak_full = (
    ref_full["outbreak_status"]
    .fillna("not_obr")
    .astype(str)
    .isin(["outbreak", "se_outbreak"])
    .to_numpy()
)

TMP_FILE = find_first(DATA_CLIMDIV, ["*tmpcdv*", "*tmp*"])
PCPN_FILE = find_first(DATA_CLIMDIV, ["*pcpndv*", "*pcpn*"])

tmp_df = parse_climdiv_monthly_file(TMP_FILE)
pcpn_df = parse_climdiv_monthly_file(PCPN_FILE)

tmp_sel = tmp_df[
    (tmp_df["state"] == state_code) &
    (tmp_df["division"] == division_code) &
    (tmp_df["element"] == 2)
].copy()

pcpn_sel = pcpn_df[
    (pcpn_df["state"] == state_code) &
    (pcpn_df["division"] == division_code) &
    (pcpn_df["element"] == 1)
].copy()

clim_years_axis = np.arange(
    max(int(tmp_sel["year"].min()), int(pcpn_sel["year"].min())),
    min(int(tmp_sel["year"].max()), int(pcpn_sel["year"].max())) + 1,
    dtype=int,
)

temp_mon = (
    tmp_sel.groupby("year")[list(range(1, 13))]
    .mean()
    .reindex(clim_years_axis)
    .to_numpy(dtype=float)
)

precip_mon = (
    pcpn_sel.groupby("year")[list(range(1, 13))]
    .mean()
    .reindex(clim_years_axis)
    .to_numpy(dtype=float)
)

temp_h = monthly_to_sep_aug(temp_mon)
precip_h = monthly_to_sep_aug(precip_mon)
hydro_years = clim_years_axis[1:]

temp_h = zscore_nan(temp_h, axis=0, ddof=1)
precip_h = zscore_nan(precip_h, axis=0, ddof=1)

L = CLIM_N_MONTHS
lag = int(np.ceil(L / 12)) - 1

temp_blk = multi_year_monthly_blocks(temp_h, max_lag=lag)
precip_blk = multi_year_monthly_blocks(precip_h, max_lag=lag)

idx = np.arange(temp_blk.shape[1] - L, temp_blk.shape[1], dtype=int)

stats0_full = np.hstack([
    temp_blk[:, idx],
    precip_blk[:, idx],
])
stats0_full = zscore_nan(stats0_full, axis=0, ddof=1)

years_active = np.intersect1d(years_full, hydro_years)

# data_active = host_df.set_index("year").reindex(years_active)[host_cols].to_numpy(dtype=float)
data_active = zscore_nan(
    host_df.set_index("year").reindex(years_active)[host_cols].to_numpy(dtype=float),
    axis=0,
    ddof=1,
)
stats0 = pd.DataFrame(stats0_full, index=hydro_years).reindex(years_active).to_numpy(dtype=float)

ref_tree_ngsi_df = (
    defol_long_df
    .pivot(index="year", columns="series", values="ngsi")
    .reindex(index=years_active, columns=host_cols)
)
ref_tree_ngsi_active = ref_tree_ngsi_df.to_numpy(dtype=float)

ref_tree_defol_df = pd.read_csv(
    find_first(data_site, [f"{site_prefix}_defol_tree_year.csv", "*_defol_tree_year.csv"])
)

ref_tree_defol = (
    ref_tree_defol_df
    .set_index("year")
    .reindex(index=years_active, columns=host_cols)
    .to_numpy(dtype=float)
)

ref_active = ref_site_df.set_index("year").reindex(years_active)
ref_perc_defol_active = ref_active["perc_defol"].to_numpy(dtype=float)

stats0_3d = np.repeat(stats0[:, :, None], N_trees, axis=2)
data1 = np.concatenate([stats0_3d, data_active[:, None, :]], axis=1)

plot_xlim = None
if LAST_FIG_CLIMATE_WINDOW_ONLY and len(years_active) > 0:
    plot_xlim = (int(years_active.min()), int(years_active.max()))

# (2) Climate removal, diagnostics, final selection, and plots

raw_site_df, _ = site_outbreak_from_tree_matrix(
    years=years_active,
    X=data_active,
    threshold=DEFOL_MAX_REDUCTION,
    duration_years=DEFOL_DURATION_YEARS,
    bridge_events=DEFOL_BRIDGE_EVENTS,
    series_end_event=DEFOL_SERIES_END,
    filter_perc=OBR_FILTER_PERC,
    filter_min_series=OBR_FILTER_MIN_SERIES,
    filter_min_defol=OBR_FILTER_MIN_DEFOL,
)

raw_mean_result_active = raw_site_df["mean_result"].to_numpy(dtype=float)
raw_outbreak_active = raw_site_df["outbreak_bool"].to_numpy()
raw_perc_defol_active = raw_site_df["perc_defol"].to_numpy(dtype=float)

if METHOD == "IC":
    T_active = len(years_active)
    P_vars = data1.shape[1]
    Ns = len(S)

    X_corr = np.full((T_active, N_trees), np.nan, dtype=float)

    corr_invalid_r = 0
    corr_fail_ic = 0

    for n in range(N_trees):
        Xn = np.asarray(data1[:, :, n], float)
        Rn = corr_complete_rows(Xn)

        if not np.all(np.isfinite(Rn)):
            corr_invalid_r += 1
            continue

        try:
            Zcorr = ic(Xn, Rn)
            X_corr[:, n] = Zcorr[:, -1]
        except Exception:
            corr_fail_ic += 1
            continue

    # corr_valid = N_trees - corr_invalid_r - corr_fail_ic
    # print(
    #     f"valid={corr_valid}/{N_trees} ({100*corr_valid/N_trees:.1f}%), "
    #     f"invalid_R={corr_invalid_r}/{N_trees} ({100*corr_invalid_r/N_trees:.1f}%), "
    #     f"ic_fail={corr_fail_ic}/{N_trees} ({100*corr_fail_ic/N_trees:.1f}%)"
    # )

    corr_site_df, _ = site_outbreak_from_tree_matrix(
        years=years_active,
        X=X_corr,
        threshold=DEFOL_MAX_REDUCTION,
        duration_years=DEFOL_DURATION_YEARS,
        bridge_events=DEFOL_BRIDGE_EVENTS,
        series_end_event=DEFOL_SERIES_END,
        filter_perc=OBR_FILTER_PERC,
        filter_min_series=OBR_FILTER_MIN_SERIES,
        filter_min_defol=OBR_FILTER_MIN_DEFOL,
    )

    corr_perc_defol_active = corr_site_df["perc_defol"].to_numpy(dtype=float)

    R_dpcca = np.full((P_vars, P_vars, N_trees, Ns), np.nan, dtype=float)

    dpcca_too_short = 0
    dpcca_no_scales = 0
    dpcca_fail = 0

    for n in range(N_trees):
        Xn = np.asarray(data1[:, :, n], float)
        valid = np.all(np.isfinite(Xn), axis=1)
        Xn_valid = Xn[valid, :]

        if Xn_valid.shape[0] < 8:
            dpcca_too_short += 1
            continue

        s_use = [int(s) for s in S if 4 <= int(s) < Xn_valid.shape[0]]
        if not s_use:
            dpcca_no_scales += 1
            continue

        try:
            with redirect_stdout(io.StringIO()):
                _, Rn, _, S_used = dpcca(
                    Xn_valid.T,
                    pd=2,
                    step=1.0,
                    s=s_use,
                    processes=1,
                )
        except Exception:
            dpcca_fail += 1
            continue

        Rn = np.asarray(Rn, float)
        S_used = np.asarray(S_used, int)

        s_to_idx = {int(s): i for i, s in enumerate(S)}
        for k, s_val in enumerate(S_used):
            j = s_to_idx.get(int(s_val))
            if j is not None:
                R_dpcca[:, :, n, j] = Rn[k]

    # dpcca_valid = N_trees - dpcca_too_short - dpcca_no_scales - dpcca_fail
    # print(
    #     f"valid={dpcca_valid}/{N_trees} ({100*dpcca_valid/N_trees:.1f}%), "
    #     f"too_short={dpcca_too_short}/{N_trees} ({100*dpcca_too_short/N_trees:.1f}%), "
    #     f"no_scales={dpcca_no_scales}/{N_trees} ({100*dpcca_no_scales/N_trees:.1f}%), "
    #     f"dpcca_fail={dpcca_fail}/{N_trees} ({100*dpcca_fail/N_trees:.1f}%)"
    # )

    Z_dpcca = np.full((T_active, P_vars, N_trees, Ns), np.nan, dtype=float)

    dpcca_ic_missing_r = 0
    dpcca_ic_fail = 0
    total_pairs = N_trees * Ns

    for n in range(N_trees):
        for s_idx in range(Ns):
            Rcur = R_dpcca[:, :, n, s_idx]

            if not np.all(np.isfinite(Rcur)):
                dpcca_ic_missing_r += 1
                continue

            try:
                Z_dpcca[:, :, n, s_idx] = ic(data1[:, :, n], Rcur)
            except Exception:
                dpcca_ic_fail += 1
                continue

    # dpcca_ic_valid = total_pairs - dpcca_ic_missing_r - dpcca_ic_fail
    # print(
    #     f"valid={dpcca_ic_valid}/{total_pairs} ({100*dpcca_ic_valid/total_pairs:.1f}%), "
    #     f"missing_R={dpcca_ic_missing_r}/{total_pairs} ({100*dpcca_ic_missing_r/total_pairs:.1f}%), "
    #     f"ic_fail={dpcca_ic_fail}/{total_pairs} ({100*dpcca_ic_fail/total_pairs:.1f}%)"
    # )

    X_dpcca_by_scale = Z_dpcca[:, -1, :, :]

    tree_corr_corr = np.array(
        [corr_1d_pairwise(X_corr[:, j], ref_tree_ngsi_active[:, j]) for j in range(N_trees) ],
        dtype=float
    )
    
    tree_corr_dpcca_by_scale = np.full((N_trees, Ns), np.nan, dtype=float)

    scale_rows = []
    for s_idx, s in enumerate(S):
        Xs = X_dpcca_by_scale[:, :, s_idx]

        if np.sum(np.isfinite(Xs)) == 0:
            scale_rows.append({
                "scale": int(s),
                "perc_corr": np.nan,
                "perc_rmse": np.nan,
                "n_pred_years": np.nan,
            })
            continue

        ic_obr_df_s, _ = site_outbreak_from_tree_matrix(
            years=years_active,
            X=Xs,
            threshold=DEFOL_MAX_REDUCTION,
            duration_years=DEFOL_DURATION_YEARS,
            bridge_events=DEFOL_BRIDGE_EVENTS,
            series_end_event=DEFOL_SERIES_END,
            filter_perc=OBR_FILTER_PERC,
            filter_min_series=OBR_FILTER_MIN_SERIES,
            filter_min_defol=OBR_FILTER_MIN_DEFOL,
        )

        ic_bool_s = ic_obr_df_s["outbreak_bool"].to_numpy()
        ic_perc_defol_s = ic_obr_df_s["perc_defol"].to_numpy(dtype=float)

        perc_corr_s = corr_1d_pairwise(ic_perc_defol_s, ref_perc_defol_active)
        perc_rmse_s = rmse_1d_pairwise(ic_perc_defol_s, ref_perc_defol_active)

        scale_rows.append({
            "scale": int(s),
            "perc_corr": perc_corr_s,
            "perc_rmse": perc_rmse_s,
            "n_pred_years": int(np.sum(ic_bool_s)),
        })

        for j in range(N_trees):
            tree_corr_dpcca_by_scale[j, s_idx] = corr_1d_pairwise(
                Xs[:, j],
                ref_tree_ngsi_active[:, j]
            )

    scale_df = pd.DataFrame(scale_rows).sort_values("scale").reset_index(drop=True)
    scale_df["tree_corr_median"] = np.ma.median(
        np.ma.masked_invalid(tree_corr_dpcca_by_scale),
        axis=0
    ).filled(np.nan)

    if CONSENSUS_SCALES == 0:
        selected_scales = []
        X_final = X_corr.copy()

    elif CONSENSUS_SCALES < 0:
        k = abs(int(CONSENSUS_SCALES))

        scale_df_sel = (
            scale_df
            .dropna(subset=["perc_corr"])
            .sort_values(
                by=["perc_corr", "scale"],
                ascending=[False, True]
            )
            .reset_index(drop=True)
        )

        selected_scales = scale_df_sel["scale"].astype(int).tolist()[:k]
        
        if len(selected_scales) < 1:
            raise ValueError("No valid DPCCA scales available for correlation-based selection.")

        selected_idx = [np.where(S == s)[0][0] for s in selected_scales]
        X_final = (
            X_dpcca_by_scale[:, :, selected_idx[0]]
            if len(selected_idx) == 1
            else np.ma.mean(np.ma.masked_invalid(X_dpcca_by_scale[:, :, selected_idx]), axis=2).filled(np.nan)
        )

    elif CONSENSUS_SCALES > 0:
        k = int(CONSENSUS_SCALES)

        scale_df_sel = (
            scale_df
            .dropna(subset=["tree_corr_median"])
            .sort_values(
                by=["tree_corr_median", "perc_corr", "scale"],
                ascending=[False, False, True]
            )
            .reset_index(drop=True)
        )

        selected_scales = scale_df_sel["scale"].astype(int).tolist()[:k]
        if len(selected_scales) < 1:
            raise ValueError("No valid DPCCA scales available for median individual-tree correlation selection against ref-based NGSI.")

        selected_idx = [np.where(S == s)[0][0] for s in selected_scales]
        X_final = (
            X_dpcca_by_scale[:, :, selected_idx[0]]
            if len(selected_idx) == 1
            else np.ma.mean(np.ma.masked_invalid(X_dpcca_by_scale[:, :, selected_idx]), axis=2).filled(np.nan)
        )

    final_series_label = "IC % defoliated (Reference-free)"
    final_title = f"{SITE}: ref-based vs ref-free IC"

# elif METHOD == "NPBN":
#     X_climate_attr_npbn = npbn(
#         stats0=stats0,
#         X=data_active,
#         sample_size=NPBN_SAMPLE_SIZE,
#     )
    
elif METHOD == "NPBN":
    X_climate_attr_npbn = np.full_like(data_active, np.nan, dtype=float)
    for n in range(N_trees):
        X_climate_attr_npbn[:, n] = npbn(
            stats0=stats0,
            X=data_active[:, [n]],
            sample_size=NPBN_SAMPLE_SIZE,
        )[:, 0]

    X_final = data_active - X_climate_attr_npbn

    final_series_label = "NPBN % defoliated (Reference-free)"
    final_title = f"{SITE}: ref-based vs ref-free NPBN"

else:
    raise ValueError("METHOD must be 'IC' or 'NPBN'.")

# DIAG
# raw_abs = []
# fin_abs = []

# for j in range(N_trees):
#     for k in range(stats0.shape[1]):
#         raw_abs.append(abs(corr_1d_pairwise(data_active[:, j], stats0[:, k])))
#         fin_abs.append(abs(corr_1d_pairwise(X_final[:, j], stats0[:, k])))

# print("raw  mean   |corr(TRW, climate)| =", float(np.nanmean(raw_abs)))
# print("final mean  |corr(TRW, climate)| =", float(np.nanmean(fin_abs)))
# print("raw  median |corr(TRW, climate)| =", float(np.nanmedian(raw_abs)))
# print("final median|corr(TRW, climate)| =", float(np.nanmedian(fin_abs)))
# print("raw  max    |corr(TRW, climate)| =", float(np.nanmax(raw_abs)))
# print("final max   |corr(TRW, climate)| =", float(np.nanmax(fin_abs)))
# 

final_site_df, final_tree_defol = site_outbreak_from_tree_matrix(
    years=years_active,
    X=X_final,
    threshold=DEFOL_MAX_REDUCTION,
    duration_years=DEFOL_DURATION_YEARS,
    bridge_events=DEFOL_BRIDGE_EVENTS,
    series_end_event=DEFOL_SERIES_END,
    filter_perc=OBR_FILTER_PERC,
    filter_min_series=OBR_FILTER_MIN_SERIES,
    filter_min_defol=OBR_FILTER_MIN_DEFOL,
)

final_mean_result_active = final_site_df["mean_result"].to_numpy(dtype=float)
final_outbreak_active = final_site_df["outbreak_bool"].to_numpy()
final_perc_defol_active = final_site_df["perc_defol"].to_numpy(dtype=float)

corr_raw_perc_vs_ref = corr_1d_pairwise(raw_perc_defol_active, ref_perc_defol_active)
corr_final_perc_vs_ref = corr_1d_pairwise(final_perc_defol_active, ref_perc_defol_active)

rmse_raw_perc_vs_ref = rmse_1d_pairwise(raw_perc_defol_active, ref_perc_defol_active)
rmse_final_perc_vs_ref = rmse_1d_pairwise(final_perc_defol_active, ref_perc_defol_active)

corr_improvement_ratio = (
    corr_final_perc_vs_ref / corr_raw_perc_vs_ref
    if np.isfinite(corr_raw_perc_vs_ref) and (corr_raw_perc_vs_ref != 0)
    else np.nan
)

rmse_improvement_ratio = (
    rmse_raw_perc_vs_ref / rmse_final_perc_vs_ref
    if np.isfinite(rmse_final_perc_vs_ref) and (rmse_final_perc_vs_ref != 0)
    else np.nan
)

print(f"site = {SITE}")

print(f"CLIM_N_MONTHS = {CLIM_N_MONTHS}")

if METHOD == "IC":
    print(f"CONSENSUS_SCALES = {CONSENSUS_SCALES}")
    print(f"selected_scales = {selected_scales if selected_scales else 'Pearson correlation'}")
else:
    print(f"NPBN_SAMPLE_SIZE = {NPBN_SAMPLE_SIZE}")

print(f"corr_raw_perc_vs_ref = {corr_raw_perc_vs_ref:.4f}")
print(f"corr_final_perc_vs_ref = {corr_final_perc_vs_ref:.4f}")
print(f"corr_improvement_ratio = {corr_improvement_ratio:.4f}")

print(f"rmse_raw_perc_vs_ref = {rmse_raw_perc_vs_ref:.4f}")
print(f"rmse_final_perc_vs_ref = {rmse_final_perc_vs_ref:.4f}")
print(f"rmse_improvement_ratio = {rmse_improvement_ratio:.4f}")

if METHOD == "IC":
    corr_corr_perc_vs_ref = corr_1d_pairwise(corr_perc_defol_active, ref_perc_defol_active)

    plot_dpcca_scale_diagnostics(
        tree_corr_baseline=tree_corr_corr,
        tree_corr_dpcca=tree_corr_dpcca_by_scale,
        scale_df=scale_df,
        corr_baseline=corr_corr_perc_vs_ref,
        scales=S,
        selected_scales=selected_scales,
        title=f"{SITE}: DPCCA scale diagnostics",
        save_name=f"{SITE}_dpcca_scale_diagnostics.pdf",
    )

plot_comparison(
    years_full=years_full,
    ref_mean_ngsi_full=ref_mean_ngsi_full,
    ref_perc_defol_full=ref_perc_defol_full,
    ref_outbreak_full=ref_outbreak_full,
    years_active=years_active,
    raw_outbreak_active=None,
    raw_perc_defol_active=None,
    final_outbreak_active=final_outbreak_active,
    final_perc_defol_active=final_perc_defol_active,
    final_label=final_series_label,
    raw_mean_result_active=None,
    final_mean_result_active=final_mean_result_active,
    final_mean_label=f"Mean {METHOD} result (Reference-free)",
    xlim=plot_xlim,
    title=final_title,
    threshold_perc=OBR_FILTER_PERC,
    save_name=f"{SITE}_ref_based_vs_ref_free_{METHOD}.pdf",
)

# (3) Tree-year defoliation agreement map

ref_ok = np.isfinite(ref_tree_defol)
fin_ok = np.isfinite(final_tree_defol)
ok = ref_ok & fin_ok

ref = (ref_tree_defol == 1.0) & ok
fin = (final_tree_defol == 1.0) & ok

tp = int(np.sum(ref & fin))
fp = int(np.sum((~ref) & fin & ok))
fn = int(np.sum(ref & (~fin) & ok))
tn = int(np.sum((~ref) & (~fin) & ok))

dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else np.nan
jaccard = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else np.nan
precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan
accuracy = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else np.nan

print(f"cells = {int(np.sum(ok))}")
print(f"both = {tp}")
print(f"{METHOD} only = {fp}")
print(f"ref-based only = {fn}")
print(f"neither = {tn}")
print(f"Dice = {dice:.4f}")
print(f"Jaccard = {jaccard:.4f}")
print(f"Precision = {precision:.4f}")
print(f"Recall = {recall:.4f}")
print(f"Accuracy = {accuracy:.4f}")

cmp = np.full(ref.shape, np.nan, dtype=float)
cmp[ok] = 0.0
cmp[(~ref) & fin & ok] = 1.0
cmp[ref & (~fin) & ok] = 2.0
cmp[ref & fin & ok] = 3.0

rgb = np.ones((cmp.shape[0], cmp.shape[1], 4), dtype=float)
rgb[..., 3] = 1.0

rgb[cmp == 1.0] = (*plt.matplotlib.colors.to_rgb(C_FINAL), 1.0)  # method only
rgb[cmp == 2.0] = (*plt.matplotlib.colors.to_rgb(C_BASE), 1.0)   # ref only
rgb[cmp == 3.0] = (*plt.matplotlib.colors.to_rgb(C_CORR), 1.0)   # both
rgb[~np.isfinite(cmp)] = (1.0, 1.0, 1.0, 1.0)

xt = np.arange(0, len(years_active), max(1, int(np.ceil(len(years_active) / 12))), dtype=int)
if xt[-1] != len(years_active) - 1:
    xt = np.r_[xt, len(years_active) - 1]

fig, ax = plt.subplots(figsize=(14, max(5, 0.16 * N_trees)), constrained_layout=True)

ax.imshow(
    np.transpose(rgb, (1, 0, 2)),
    origin="upper",
    aspect="auto",
    interpolation="none",
)

ax.set_xticks(xt)
ax.set_xticklabels([int(years_active[i]) for i in xt], rotation=45, ha="right")

ax.set_yticks(np.arange(N_trees))
ax.set_yticklabels(host_cols, fontsize=6)

ax.set_xlabel("Year")
ax.set_ylabel("Tree series")
ax.set_title(f"{SITE}: tree-year defoliation agreement, NGSI vs {METHOD} result")

handles = [
    Patch(facecolor=C_FINAL, edgecolor="none", label=f"{METHOD} result (Reference-free)"),
    Patch(facecolor=C_BASE, edgecolor="none", label="NGSI (Reference-based)"),
    Patch(facecolor=C_CORR, edgecolor="none", label="Both"),
    Patch(facecolor="white", edgecolor="0.5", label="Neither"),
]

leg = ax.legend(handles=handles, loc="lower left", framealpha=0.92)
leg.set_zorder(100)
leg.get_frame().set_facecolor("white")

if SAVE_OUTPUTS:
    fig.savefig(
        RESULTS / f"{SITE}_tree_year_defoliation_agreement_{METHOD}.pdf",
        dpi=200,
        bbox_inches="tight",
    )

plt.show()

# (4) Tree-wise local trend heatmaps for reference-based and reference-free results

from scipy.signal import fftconvolve

MIN_TREND_WINDOW = 5
N_SURR = 64
L_SURR = N_SURR * 1024
H_SURR = 1.0

dates_hm = np.asarray(years_active, int)
T_hm = len(dates_hm)

first_idx = np.arange(0, T_hm - MIN_TREND_WINDOW + 1, dtype=int)
last_idx = np.arange(MIN_TREND_WINDOW - 1, T_hm, dtype=int)

first_year_vals = dates_hm[first_idx]
last_year_vals = dates_hm[last_idx]

def trend_stat_cols(Ywin: np.ndarray) -> np.ndarray:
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

K = (H_SURR - 0.5) * (np.arange(1, L_SURR + 1, dtype=float) ** (H_SURR - 1.5))

rng = np.random.default_rng(42)
signal = np.empty((L_SURR, N_SURR), dtype=float)

for n in range(N_SURR):
    signal[:, n] = fftconvolve(rng.standard_normal(L_SURR), K, mode="full")[:L_SURR]

scale_by_len = np.full(T_hm + 1, np.nan, dtype=float)

for Lw in range(MIN_TREND_WINDOW, T_hm + 1):
    S0 = signal[:(L_SURR // Lw) * Lw, :]
    S0 = np.reshape(S0, (Lw, -1), order="F")
    vals = trend_stat_cols(S0)
    vals = vals[np.isfinite(vals)]
    if vals.size > 1:
        scale_by_len[Lw] = np.std(vals, ddof=1)

scale_map = np.full((len(last_idx), len(first_idx)), np.nan, dtype=float)

for li, e in enumerate(last_idx):
    for fi, s in enumerate(first_idx):
        Lw = e - s + 1
        if Lw >= MIN_TREND_WINDOW:
            scale_map[li, fi] = scale_by_len[Lw]

tree_stats_ref = np.full((len(last_idx), len(first_idx), ref_tree_ngsi_active.shape[1]), np.nan)
tree_stats_final = np.full((len(last_idx), len(first_idx), X_final.shape[1]), np.nan)

for li, e in enumerate(last_idx):
    for fi, s in enumerate(first_idx):
        if e - s + 1 < MIN_TREND_WINDOW:
            continue

        tree_stats_ref[li, fi, :] = trend_stat_cols(ref_tree_ngsi_active[s:e + 1, :])
        tree_stats_final[li, fi, :] = trend_stat_cols(X_final[s:e + 1, :])

mean_ref = np.ma.mean(np.ma.masked_invalid(tree_stats_ref), axis=2).filled(np.nan)
mean_final = np.ma.mean(np.ma.masked_invalid(tree_stats_final), axis=2).filled(np.nan)

n_ref = np.sum(np.isfinite(tree_stats_ref), axis=2)
n_final = np.sum(np.isfinite(tree_stats_final), axis=2)

with np.errstate(invalid="ignore", divide="ignore"):
    Z_ref = mean_ref / scale_map
    Z_final = mean_final / scale_map

ref_outbreak_active = (
    ref_active["outbreak_status"]
    .fillna("not_obr")
    .astype(str)
    .isin(["outbreak", "se_outbreak"])
    .to_numpy()
)

ref_intervals = [(int(years_active[s]), int(years_active[e]))
                 for s, e in mask_to_intervals(ref_outbreak_active)]

final_intervals = [(int(years_active[s]), int(years_active[e]))
                   for s, e in mask_to_intervals(final_outbreak_active)]

def _span_positions(axis_years: np.ndarray, y0: int, y1: int) -> tuple[float, float] | None:
    left = np.searchsorted(axis_years, y0, side="left")
    right = np.searchsorted(axis_years, y1, side="right") - 1

    if right < 0 or left >= len(axis_years):
        return None

    left = max(left, 0)
    right = min(right, len(axis_years) - 1)

    return float(left) - 0.5, float(right) + 0.5

def _boundary_positions(axis_years: np.ndarray, y0: int, y1: int) -> list[float]:
    out = []

    p0 = np.searchsorted(axis_years, y0, side="left")
    if 0 <= p0 < len(axis_years):
        out.append(float(p0) - 0.5)

    p1 = np.searchsorted(axis_years, y1, side="right") - 1
    if 0 <= p1 < len(axis_years):
        out.append(float(p1) + 0.5)

    return out

def _auto_ticks(n: int, max_labels: int = 10) -> np.ndarray:
    step = max(1, int(np.ceil(n / max_labels)))
    ticks = np.arange(0, n, step, dtype=int)
    if ticks[-1] != n - 1:
        ticks = np.r_[ticks, n - 1]
    return ticks

def _set_heatmap_ticks(ax) -> None:
    xt = _auto_ticks(len(first_year_vals), max_labels=10)
    yt = _auto_ticks(len(last_year_vals), max_labels=10)

    ax.set_xticks(xt)
    ax.set_xticklabels([int(first_year_vals[i]) for i in xt], rotation=45, ha="right")

    ax.set_yticks(yt)
    ax.set_yticklabels([int(last_year_vals[i]) for i in yt])

cmap = plt.get_cmap("jet").copy()
cmap.set_bad((1, 1, 1, 0))

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 5),
    # sharex=True,
    # sharey=True,
    constrained_layout=True,
)

panels = [
    {
        "ax": axes[0],
        "Z": Z_ref,
        "title": "Reference-based NGSI trends",
        "intervals": ref_intervals,
        "band_color": C_GRID,
        "band_alpha": 1.0,
    },
    {
        "ax": axes[1],
        "Z": Z_final,
        "title": f"Reference-free {METHOD} trends",
        "intervals": final_intervals,
        "band_color": C_FINAL,
        "band_alpha": 0.22,
    },
]

for p in panels:
    ax = p["ax"]

    for y0, y1 in p["intervals"]:
        xs = _span_positions(first_year_vals, y0, y1)
        if xs is not None:
            ax.axvspan(xs[0], xs[1], color=p["band_color"], alpha=p["band_alpha"], zorder=0)

        ys = _span_positions(last_year_vals, y0, y1)
        if ys is not None:
            ax.axhspan(ys[0], ys[1], color=p["band_color"], alpha=p["band_alpha"], zorder=0)

    im = ax.imshow(
        np.ma.masked_invalid(p["Z"]),
        origin="upper",
        aspect="auto",
        cmap=cmap,
        vmin=-2,
        vmax=2,
        zorder=2,
    )

    for y0, y1 in p["intervals"]:
        for x in _boundary_positions(first_year_vals, y0, y1):
            ax.axvline(x, color="k", linestyle="--", linewidth=1.0, alpha=0.85, zorder=4)

        for y in _boundary_positions(last_year_vals, y0, y1):
            ax.axhline(y, color="k", linestyle="--", linewidth=1.0, alpha=0.85, zorder=4)

    _set_heatmap_ticks(ax)
    ax.set_title(p["title"])
    ax.set_xlabel("Trend start year")

axes[0].set_ylabel("Trend end year")

cbar = fig.colorbar(im, ax=axes.ravel().tolist(), pad=0.01, fraction=0.025)
cbar.set_label(r"H=1-standardized $\Delta/\sigma$")

fig.suptitle(f"{SITE}: mean tree-wise local trend heatmaps", fontsize=14)

if SAVE_OUTPUTS:
    fig.savefig(
        RESULTS / f"{SITE}_treewise_mean_local_trend_heatmaps_{METHOD}.pdf",
        dpi=200,
        bbox_inches="tight",
    )

plt.show()
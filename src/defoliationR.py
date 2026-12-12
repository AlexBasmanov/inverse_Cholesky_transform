import os
import sys

if sys.platform == "win32":
    os.environ["RPY2_CFFI_MODE"] = "ABI"

import numpy as np
import pandas as pd
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter
from rpy2.robjects.packages import importr


dfoliatR = importr("dfoliatR")
EVENTS = {"defol", "max_defol", "bridge_defol", "series_end_defol"}

_load_site = ro.r("""
function(site) {
    e <- new.env(parent = baseenv())
    prefix <- tolower(site)
    data(list = c(paste0(prefix, "_h"), paste0(prefix, "_nh")),
         package = "dfoliatR", envir = e)
    list(host = get(paste0(prefix, "_h"), envir = e),
         nonhost = get(paste0(prefix, "_nh"), envir = e))
}
""")

_make_host = ro.r("""
function(M, years, names) {
    host <- as.data.frame(M)
    rownames(host) <- as.character(years)
    colnames(host) <- as.character(names)
    host
}
""")


def _as_pd(x):
    with localconverter(ro.default_converter + pandas2ri.converter):
        return ro.conversion.rpy2py(ro.r["as.data.frame"](x)).reset_index(drop=True)


def _detect(host, nonhost, *, threshold, duration_years, bridge_events,
            series_end_event, filter_perc, filter_min_series, filter_min_defol):
    defol = dfoliatR.defoliate_trees(
        host_tree=host,
        nonhost_chron=nonhost,
        duration_years=duration_years,
        max_reduction=threshold,
        bridge_events=bridge_events,
        series_end_event=series_end_event,
        list_output=False,
    )
    obr = dfoliatR.outbreak(
        defol,
        filter_perc=filter_perc,
        filter_min_series=filter_min_series,
        filter_min_defol=filter_min_defol,
    )
    return _as_pd(defol), _as_pd(obr)


def _flags(long, years, names):
    status = long.pivot(index="year", columns="series", values="defol_status")
    status = status.reindex(index=years, columns=names)
    return np.where(status.isna(), np.nan, status.isin(EVENTS).astype(float))


def reference_based(site: str, **settings):
    data = _load_site(site)
    host, nonhost = data.rx2("host"), data.rx2("nonhost")
    names = [str(c) for c in ro.r["colnames"](host)]
    years = np.asarray(ro.r["as.integer"](ro.r["rownames"](host)), dtype=int)
    host_df = pd.DataFrame({c: np.asarray(host.rx2(c), dtype=float) for c in names})
    host_df.insert(0, "year", years)
    long, obr = _detect(host, nonhost, **settings)
    flags = pd.DataFrame(_flags(long, years, names), columns=names)
    flags.insert(0, "year", years)
    return host_df, obr, long, flags


def reference_free(years: np.ndarray, X: np.ndarray, names: list[str], **settings):
    X = np.asarray(X, dtype=float)
    years = np.asarray(years, dtype=int)
    M = ro.r["matrix"](ro.FloatVector(X.ravel(order="F")), nrow=X.shape[0], ncol=X.shape[1])
    host = _make_host(M, ro.IntVector([int(y) for y in years]), ro.StrVector(names))
    long, obr = _detect(host, ro.NULL, **settings)
    return obr, _flags(long, years, names)


def nonhost_chronology(site):
    nonhost = _load_site(site).rx2("nonhost")
    years = np.asarray(ro.r["as.integer"](ro.r["rownames"](nonhost)), dtype=int)
    values = np.asarray(ro.r["as.matrix"](nonhost), dtype=float).ravel()
    return pd.Series(values, index=years)
#%% Raman PLS Metabolite Soft-Sensor — Rev1
# Landon Steenbakkers
# Bridges:
#   - PCA_Raman_Run5_Rev4.py   (multi-exposure MongoDB loader, averaging, long-format)
#   - 20260610_PLS_LS_Raman_Rev1.py (NIPALS PLS, CV, VIP, parallel grid search)
#
# Workflow
#   1. Load multi-exposure Raman docs from MongoDB (each scan carries a timestamp).
#   2. User selects ONE exposure (and ONE channel) -> raw X block, one timestamp/row.
#   3. Hard-coded daily offline metabolite measurements (X-block timestamps in same clock).
#   4. Every Raman scan within ±MATCH_WINDOW of an offline point becomes a training
#      row; its Y is that day's metabolite concentration. Unmatched scans are dropped.
#   5. The matched metabolite concentration is stored as BOTH 'metabolite' and 'concentration' so all the
#      existing PLS / CV / VIP / grid-search machinery (which keys on 'concentration')
#      works unchanged.
#   6. Preprocess -> (optional grid search) -> train PLS.
#   7. Predict metabolite concentration for EVERY scan step of the chosen exposure across the whole run
#      and plot the predicted trajectory with the offline points overlaid.

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings
from matplotlib import cm
from matplotlib.patches import Ellipse
from matplotlib.lines import Line2D
from scipy.stats import f
from scipy.signal import savgol_filter
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.model_selection import KFold
from pybaselines.whittaker import asls
from itertools import product as iproduct
from joblib import Parallel, delayed
import ast as _ast
import time as _time
import datetime as _dt
from collections import deque
from tqdm import tqdm
from pymongo import MongoClient
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

FIGS  = (12, 6)
FIGSQ = (6, 6)

# Local JSON export (MongoDB extended JSON format)
JSON_PATH = "BR-20260511-L-CHO-01-RamanData_202505129_FinalDataSet.json"

# MongoDB (same source style as PCA_Raman_Run5_Rev4.py)
MONGO_URI = "mongodb://localhost:27017"
DB_NAME   = "Reactor-Runs"
COL_NAME  = "BR-20260511-Raman"

# Metabolite reference peaks (cm⁻¹) for VIP / weight overlays.
# Metabolite has characteristic Raman bands near these shifts; adjust to taste.
PEAKS = [(911, '-',  'C-C ~911'), (1060, '-.', 'C-O/C-C-O ~1060'),
        (1125, ':',  'C-C/C-O ~1125'),    (1456, '--', 'C-H ~1456')] #set to glucose

# Excel column map for "Reactor - Sample Data" — Reactor offline samples (columns AO:AZ)
METABOLITE_R_COLS = {
    "glutamine":  "AO",
    "glutamate":  "AP",
    "glucose":    "AQ",
    "lactate":    "AR",
    "nh4":        "AS",
    "na":         "AT",
    "k":          "AU",
    "ca":         "AV",
    "osmolality": "AW",
    "ph":         "AX",
    "po2":        "AY",
    "pco2":       "AZ",
}
# Excel column map for "Reactor - Sample Data" — Flex2 permeate samples (columns H:S)
METABOLITE_P_COLS = {
    "glutamine":  "H",
    "glutamate":  "I",
    "glucose":    "J",
    "lactate":    "K",
    "nh4":        "L",
    "na":         "M",
    "k":          "N",
    "ca":         "O",
    "osmolality": "P",
    "ph":         "Q",
    "po2":        "R",
    "pco2":       "S",
}
METABOLITE_UNITS = {
    "glutamine": "mmol/L", "glutamate": "mmol/L",
    "glucose":   "g/L",    "lactate":   "g/L",
    "nh4":       "mmol/L", "na":        "mmol/L",
    "k":         "mmol/L", "ca":        "mmol/L",
    "osmolality": "mOsm/kg", "ph":      "",
    "po2":       "mmHg",   "pco2":      "mmHg",
}
METABOLITE_DISPLAY = {
    "glutamine":  "Glutamine",  "glutamate":  "Glutamate",
    "glucose":    "Glucose",    "lactate":    "Lactate",
    "nh4":        "NH4⁺",  "na":         "Na⁺",
    "k":          "K⁺",    "ca":         "Ca²⁺",
    "osmolality": "Osmolality", "ph":         "pH",
    "po2":        "pO₂",   "pco2":       "pCO₂",
}

# ═══════════════════════════════════════════════════════════════════════════════
#%% DATA LOADING
# Hard-coded rather than derived from __file__: in a reused VS Code Interactive
# Window kernel, __file__ reflects whichever script last started that kernel
# (not necessarily this one), which silently resolves relative paths against
# the wrong directory (e.g. Combined/ instead of Raman/).
RUN_ROOT = r"C:\Users\zeepu\OneDrive\Employment\Work\2022 - 2026 Latulippe Lab\Work\ATF Project\Reactor Runs\BR-2026-08-17"
ExcelSheet = os.path.join(RUN_ROOT, "BR-20260511-L-'PTN1-CB-CC1_LP16_CLONE 38'-01.xlsx")
# ReactorTime = pd.read_excel(ExcelSheet, sheet_name="Reactor - Sample Data", usecols="A", nrows=20,skiprows=1)
# ReactorFlex = pd.read_excel(ExcelSheet, sheet_name="Reactor - Sample Data", usecols="AO:AZ", skiprows=1)

def read_excel_live(path, **kwargs):
    """pd.read_excel that still works while the workbook is open in Excel.

    Excel holds an OS-level lock on the file while it's open, which raises
    PermissionError from pandas/openpyxl. Fall back to reading a throwaway
    copy so live offline data can be pulled in without closing the log
    (Excel's autosave/OneDrive sync keeps the on-disk copy current).
    """
    try:
        return pd.read_excel(path, **kwargs)
    except PermissionError:
        import shutil, tempfile
        fd, tmp_path = tempfile.mkstemp(suffix=os.path.splitext(path)[1])
        os.close(fd)
        try:
            shutil.copy2(path, tmp_path)
            return pd.read_excel(tmp_path, **kwargs)
        finally:
            os.remove(tmp_path)

OFFLINE_GLUCOSE = [
    ("2026-05-11 12:00", 6.01),
    ("2026-05-12 12:00", 6.01),
    ("2026-05-13 12:00", 5.78),
    ("2026-05-14 12:00", 5.46),
    ("2026-05-15 12:00", 5.27),
    ("2026-05-16 12:00", 5.22),
    ("2026-05-17 12:00", 5.41),
    ("2026-05-18 12:00", 5.17),
    ("2026-05-19 12:00", 5.74),
    ("2026-05-20 12:00", 5.38),
    ("2026-05-21 12:00", 5.4),
    ("2026-05-22 12:00", 5.27),
    ("2026-05-23 12:00", 4.25),
    ("2026-05-24 12:00", 3.01),
    ("2026-05-25 12:00", 2.83),
    ("2026-05-26 12:00", 2.9),
    ("2026-05-27 12:00", 2.45),
    ("2026-05-27 14:00", 2.28),
    ("2026-05-28 14:00", 0.69),
]

def load_offline_data(entries=OFFLINE_GLUCOSE, utc_offset_h=5):
    """Return offline data as a tidy, time-sorted DataFrame.

    utc_offset_h: hours to ADD to local times to convert to UTC
                  (e.g. 5 for EST=UTC-5, 4 for EDT=UTC-4)
    """
    if isinstance(entries, pd.DataFrame):
        g = entries.copy()
    else:
        g = pd.DataFrame(entries, columns=["time", "metabolite"])
    g["time"] = pd.to_datetime(g["time"], errors="coerce")
    if utc_offset_h:
        g["time"] = g["time"] + pd.Timedelta(hours=utc_offset_h)
    g = g.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)
    if g.empty:
        raise ValueError("No valid offline metabolite rows after parsing.")
    print(f"Loaded Data: {len(g)} points  "
          f"({g['time'].min()} → {g['time'].max()}), "
          f"range {g['metabolite'].min():.2f}–{g['metabolite'].max():.2f} g/L")
    return g
#endregion
# ═══════════════════════════════════════════════════════════════════════════════
#%% MongoDB Raman Loader  (from PCA_Raman_Run5_Rev4.py)
#region Mongo Raman
def load_raman_mongodb(target_exposures, uri=MONGO_URI, db_name=DB_NAME, col_name=COL_NAME):
    """Load multi-exposure Raman docs whose exposure3 is in target_exposures."""
    try:
        client = MongoClient(uri, serverSelectionTimeoutMS=5000)
        client.server_info()
    except Exception as e:
        raise ConnectionError(f"Cannot connect to MongoDB at {uri}: {e}")
    col    = client[db_name][col_name]
    cursor = col.find({"exposure3": {"$in": list(target_exposures)}}, {"_id": 0})
    records = [{
        "time":      doc.get("time"),
        "exposure1": doc.get("exposure1"),
        "raman1":    np.asarray(doc.get("raman1", []), dtype=float),
        "exposure2": doc.get("exposure2"),
        "raman2":    np.asarray(doc.get("raman2", []), dtype=float),
        "exposure3": doc.get("exposure3"),
        "raman3":    np.asarray(doc.get("raman3", []), dtype=float),
    } for doc in cursor]
    client.close()
    df = pd.DataFrame(records)
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df = df.sort_values("time").reset_index(drop=True)
    print(f"Loaded {len(df)} docs | exposure3 values: {sorted(df['exposure3'].dropna().unique())}")
    return df

def load_raman_json(target_exposures, path=JSON_PATH):
    """Load Raman docs from a local MongoDB-extended-JSON export.

    Handles the {'$date': '...'} time format produced by mongoexport.
    Returns the same DataFrame shape as load_raman_mongodb.
    """
    import json, os
    abs_path = path if os.path.isabs(path) else os.path.join(os.path.dirname(__file__), path)
    with open(abs_path, "r") as f:
        raw = json.load(f)
    target_set = set(target_exposures)
    records = []
    for doc in raw:
        exp3 = doc.get("exposure3")
        if exp3 not in target_set:
            continue
        t = doc.get("time")
        if isinstance(t, dict):
            t = t.get("$date", t)
        records.append({
            "time":      t,
            "exposure1": doc.get("exposure1"),
            "raman1":    np.asarray(doc.get("raman1", []), dtype=float),
            "exposure2": doc.get("exposure2"),
            "raman2":    np.asarray(doc.get("raman2", []), dtype=float),
            "exposure3": exp3,
            "raman3":    np.asarray(doc.get("raman3", []), dtype=float),
        })
    df = pd.DataFrame(records)
    df["time"] = pd.to_datetime(df["time"], errors="coerce", utc=True).dt.tz_localize(None)
    df = df.sort_values("time").reset_index(drop=True)
    print(f"Loaded {len(df)} docs from JSON | exposure3 values: {sorted(df['exposure3'].dropna().unique())}")
    return df

def filter_by_exposure(df, include_exposures=None, exclude_exposures=None):
    if include_exposures is not None:
        df = df[df["exposure3"].isin(set(include_exposures))]
    if exclude_exposures is not None:
        df = df[~df["exposure3"].isin(set(exclude_exposures))]
    return df.reset_index(drop=True)
#endregion
# ─────────────────────────────────────────────────────────────────────────────
#%% Averaging & Long Format  (from PCA_Raman_Run5_Rev4.py)
#region Averaging / Long Format
def average_spectra(df, n_avg, channels=("raman1", "raman2", "raman3"), group_col="exposure3"):
    """Block-average spectra within each exposure group. n_avg int or {ch:int}."""
    if isinstance(n_avg, int):
        n_avg_map = {ch: n_avg for ch in channels}
    else:
        n_avg_map = {ch: n_avg.get(ch, 1) for ch in channels}

    def _resolve(ch, exp_val):
        v = n_avg_map[ch]
        return int(v.get(exp_val, 1)) if isinstance(v, dict) else int(v)

    rows = []
    for exp, grp in df.groupby(group_col):
        grp    = grp.sort_values("time").reset_index(drop=True)
        n      = len(grp)
        ch_n   = {ch: _resolve(ch, exp) for ch in channels}
        stride = min(ch_n.values())
        for b in range(n // stride):
            start = b * stride
            row   = {"time": grp["time"].iloc[start], group_col: exp}
            for ch in channels:
                if ch not in grp.columns:
                    continue
                sl      = grp.iloc[start: min(start + ch_n[ch], n)]
                row[ch] = np.vstack(sl[ch].values).mean(axis=0)
                exp_col = ch.replace("raman", "exposure")
                if exp_col in sl.columns:
                    row[exp_col] = sl[exp_col].iloc[0]
            rows.append(row)
    out = pd.DataFrame(rows).reset_index(drop=True)
    print(f"Averaging {n_avg_map}: {len(df)} → {len(out)} rows")
    return out

def make_long_spectra(df_avg, channels=("raman1", "raman2", "raman3"),
                      target_exposures=None, include_raman12=True):
    """Wide averaged DataFrame -> (X matrix, meta DataFrame) one row per channel/time."""
    rows, spectra = [], []
    for _, r in df_avg.iterrows():
        for ch in channels:
            if ch not in df_avg.columns:
                continue
            if ch in ("raman1", "raman2") and not include_raman12:
                continue
            if ch == "raman3" and target_exposures is not None and r["exposure3"] not in target_exposures:
                continue
            spectra.append(np.asarray(r[ch], dtype=float))
            rows.append({
                "time":      r["time"],
                "channel":   ch,
                "exposure":  r.get(f"exposure{ch.replace('raman', '')}"),
                "exposure3": r["exposure3"],
            })
    if not rows:
        raise ValueError("make_long_spectra: no spectra matched the given filters")
    return np.vstack(spectra), pd.DataFrame(rows).reset_index(drop=True)
#endregion
# ═══════════════════════════════════════════════════════════════════════════════
#%% X/Y BLOCK BUILDER — time-match Raman to offline metabolite
#region X/Y Builder
def select_exposure_channel(X, meta, exposure, channel="raman3"):
    """Filter the long-format X/meta down to a single exposure + channel.

    For raman1/raman2 the 'exposure' filter is ignored (they have their own
    fixed exposure); for raman3 we filter on exposure3 == exposure.
    """
    meta = meta.reset_index(drop=True)
    if channel == "raman3":
        keep = (meta["channel"].eq("raman3") & meta["exposure3"].eq(exposure)).values
    else:
        keep = meta["channel"].eq(channel).values
    Xc, mc = X[keep], meta.loc[keep].reset_index(drop=True)
    if Xc.shape[0] == 0:
        raise ValueError(f"No spectra for channel={channel}, exposure={exposure}")
    mc["time"] = pd.to_datetime(mc["time"], errors="coerce")
    mc = mc.sort_values("time")
    order = mc.index.values
    Xc, mc = Xc[order], mc.reset_index(drop=True)
    print(f"Selected channel={channel}, exposure={exposure}: {Xc.shape[0]} scans")
    return Xc, mc

def match_raman_to_Flex(X, meta, metabolite_df, match_window_min=60.0,
                           time_col="time"):
    """Pair each Raman scan with the nearest offline metabolite point in time.

    Every scan whose nearest offline point falls within ±match_window_min minutes
    becomes a training row; its Y is that day's metabolite concentration. Unmatched scans dropped.

    Returns
    -------
    X_match : ndarray              spectra of matched scans
    meta_match : DataFrame         meta + 'metabolite' + 'concentration' (alias) +
                                   'dt_min' (signed minutes scan-minus-offline)
    """
    meta = meta.reset_index(drop=True).copy()
    meta[time_col] = pd.to_datetime(meta[time_col], errors="coerce")
    g = metabolite_df.sort_values("time").reset_index(drop=True)

    scan_t = meta[time_col].values.astype("datetime64[ns]")
    off_t  = g["time"].values.astype("datetime64[ns]")
    off_v  = g["metabolite"].values.astype(float)

    # nearest offline index for each scan
    idx = np.searchsorted(off_t, scan_t)
    idx = np.clip(idx, 1, len(off_t) - 1)
    left, right = idx - 1, idx
    choose_left = (scan_t - off_t[left]) <= (off_t[right] - scan_t)
    nearest = np.where(choose_left, left, right)
    if len(off_t) == 1:
        nearest = np.zeros(len(scan_t), dtype=int)

    dt_min = (scan_t - off_t[nearest]) / np.timedelta64(1, "m")
    keep   = np.abs(dt_min) <= match_window_min

    X_match = X[keep]
    mm = meta.loc[keep].copy().reset_index(drop=True)
    mm["metabolite"]       = off_v[nearest[keep]]
    mm["concentration"] = mm["metabolite"]          # alias → existing PLS code works unchanged
    mm["offline_time"]  = g["time"].values[nearest[keep]]
    mm["dt_min"]        = dt_min[keep]

    n_groups = mm["metabolite"].nunique()
    print(f"Time-match (±{match_window_min:.0f} min): {keep.sum()}/{len(meta)} scans "
          f"matched across {n_groups} offline points")
    if keep.sum() == 0:
        raise ValueError("No Raman scans fell within the match window of any offline point. "
                         "Check that Raman 'time' and metabolite times share a clock/timezone.")
    # per-point coverage
    cov = mm.groupby("metabolite").size()
    print("  scans per metabolite level:")
    for val, cnt in cov.items():
        print(f"    {val:6.2f} g/L : {cnt}")
    return X_match, mm
#endregion
# ═══════════════════════════════════════════════════════════════════════════════
#%% Preprocessing  (from 20260610_PLS_LS_Raman_Rev1.py)
#region Preprocessing
def build_range_mask(wavelengths, selected_ranges):
    wl = np.asarray(wavelengths)
    mask = np.zeros(len(wl), dtype=bool)
    for lo, hi in selected_ranges:
        mask |= (wl >= min(lo, hi)) & (wl <= max(lo, hi))
    return mask

def _segment_slices(wavelengths, gap_factor=3.0):
    wl = np.asarray(wavelengths)
    if len(wl) < 2:
        return [slice(0, len(wl))]
    diffs = np.diff(wl)
    typical = np.median(diffs)
    breaks = np.where(diffs > gap_factor * typical)[0] + 1
    starts = np.concatenate([[0], breaks])
    ends   = np.concatenate([breaks, [len(wl)]])
    return [slice(int(s), int(e)) for s, e in zip(starts, ends)]

def _sg_segmented(a, sg_window, sg_poly, wavelengths):
    segs   = _segment_slices(wavelengths)
    result = a.copy()
    for sl in segs:
        n = sl.stop - sl.start
        w = sg_window if sg_window <= n else (n if n % 2 == 1 else n - 1)
        if w < sg_poly + 2:
            continue
        if a.ndim > 1:
            result[:, sl] = savgol_filter(a[:, sl], w, sg_poly, axis=1)
        else:
            result[sl] = savgol_filter(a[sl], w, sg_poly)
    return result

def _als_segmented(s, lamb, p, wavelengths):
    segs   = _segment_slices(wavelengths)
    result = s.copy()
    for sl in segs:
        result[sl] = s[sl] - asls(s[sl], lam=lamb, p=p, max_iter=50)[0]
    return result

def preprocess_raman(X, wavelengths=None, selected_ranges=None,
                     order=None,
                     ALS=False,  lamb=1e9,     p=0.01,
                     TCS=False,  tcs_window=5, tcs_poly=2,
                     TRA=False,  tra_window=5, tra_column='concentration',
                     SG=True,    sg_window=11, sg_poly=2,
                     snv=True,   mc=True,
                     msc=False,  msc_ref=None, msc_mean=True,
                     ref_subtract=False, ref_method='mean', blank=None,
                     meta=None,  column='concentration', mc_ref=None):
    """Apply preprocessing steps in the order given by `order`.
    order keys: 'ALS','TCS','TRA','SG','range','msc','snv','ref_subtract','mc'

    tra_column selects TRA's grouping key independent of TCS's `column`: pass
    'concentration' (default) to smooth only within scans sharing a known label
    (training), or None to roll a plain mean over every row in the given order
    with no grouping (unlabeled continuous time series, e.g. predict_timeseries).

    mc_ref: fixed mean spectrum to subtract in the 'mc' step (must already match
    the post-range width). Pass the TRAINING set's mean spectrum when
    preprocessing new/held-out data so it's centered against the calibration
    baseline; leave None (self-mean) only when preprocessing the training set
    itself, since that self-mean IS the calibration baseline being captured.
    """
    order   = order or ['ALS', 'TCS', 'TRA', 'SG', 'range', 'msc', 'snv', 'mc']
    X       = np.asarray(X, dtype=float).copy()
    blank   = np.asarray(blank,   dtype=float) if blank   is not None else None
    msc_ref = np.asarray(msc_ref, dtype=float) if msc_ref is not None else None
    mc_ref  = np.asarray(mc_ref,  dtype=float) if mc_ref  is not None else None

    def _als(s):    return _als_segmented(s, lamb, p, wavelengths) if wavelengths is not None else s - asls(s, lam=lamb, p=p, max_iter=50)[0]
    def _sg(a):     return _sg_segmented(a, sg_window, sg_poly, wavelengths) if wavelengths is not None else savgol_filter(a, sg_window, sg_poly, axis=-1 if a.ndim > 1 else 0)
    def _msk(a, m): return a[m] if a is not None else None

    for op in order:
        if   op == 'ALS' and ALS:
            X       = np.array([_als(r) for r in X])
            blank   = _als(blank)   if blank   is not None else None
            msc_ref = _als(msc_ref) if msc_ref is not None else None
        elif op == 'TCS' and TCS:
            if meta is None: raise ValueError("meta required for TCS")
            X = temporal_smooth(X, meta, tcs_window, tcs_poly, column)
        elif op == 'TRA' and TRA:
            if tra_column is not None and meta is None: raise ValueError("meta required for TRA")
            X = temporal_rolling_average(X, meta, tra_window, tra_column)
        elif op == 'SG' and SG:
            X       = _sg(X)
            blank   = _sg(blank)   if blank   is not None else None
            msc_ref = _sg(msc_ref) if msc_ref is not None else None
        elif op == 'range' and selected_ranges is not None:
            if wavelengths is None: raise ValueError("wavelengths required for range selection")
            m = build_range_mask(wavelengths, selected_ranges)
            X, wavelengths = X[:, m], wavelengths[m]
            blank, msc_ref = _msk(blank, m), _msk(msc_ref, m)
        elif op == 'ref_subtract' and ref_subtract:
            ref = msc_ref if msc_ref is not None else (
                  np.mean(X, axis=0) if ref_method == 'mean' else np.asarray(blank, dtype=float))
            X -= ref
        elif op == 'msc' and msc:
            ref = msc_ref if msc_ref is not None else (np.mean(X, axis=0) if msc_mean else blank)
            if ref is None: raise ValueError("MSC requires msc_ref, blank, or msc_mean=True")
            X = msc_correction(X, ref)
        elif op == 'snv' and snv:
            std = X.std(axis=1, keepdims=True); std[std == 0] = 1.0
            X = (X - X.mean(axis=1, keepdims=True)) / std
        elif op == 'mc' and mc:
            X -= mc_ref if mc_ref is not None else X.mean(axis=0)
        elif op not in ('ALS', 'TCS', 'TRA', 'SG', 'range', 'ref_subtract', 'msc', 'snv', 'mc'):
            raise ValueError(f"Unknown preprocessing op: '{op}'")
    return X, wavelengths

def msc_correction(X, reference=None, return_reference=False):
    X   = np.asarray(X, dtype=float)
    ref = np.mean(X, axis=0) if reference is None else np.asarray(reference, dtype=float)
    if ref.ndim != 1 or ref.shape[0] != X.shape[1]:
        raise ValueError("reference must be 1-D and match X columns")
    X_msc = np.zeros_like(X)
    for i, row in enumerate(X):
        b, a = np.polyfit(ref, row, 1)
        X_msc[i] = (row - a) / (b if not np.isclose(b, 0) else 1.0)
    return (X_msc, ref) if return_reference else X_msc

def temporal_smooth(X, meta, window=5, polyorder=2, column='concentration'):
    X = np.asarray(X, dtype=float)
    if meta is None or column not in meta.columns: raise ValueError(f"meta must contain '{column}'")
    if window % 2 == 0 or polyorder >= window:     raise ValueError("window must be odd and > polyorder")
    X_s = X.copy()
    for c in sorted(meta[column].unique()):
        idx = np.where(meta[column] == c)[0]
        if len(idx) < window: print(f"TCS skip {column}={c}: {len(idx)} < window={window}"); continue
        X_s[idx] = savgol_filter(X[idx], window_length=window, polyorder=polyorder, axis=0)
    return X_s

def temporal_rolling_average(X, meta, window=5, column='concentration'):
    """Rolling mean over consecutive rows of X (assumed already time-ordered).
    column=None rolls over all rows as one block; otherwise rolls separately
    within each group of rows sharing the same meta[column] value.
    """
    X = np.asarray(X, dtype=float)
    if window < 1: raise ValueError("window must be >= 1")
    if column is None:
        if len(X) < window: print(f"TRA skip: {len(X)} < window={window}"); return X.copy()
        return pd.DataFrame(X).rolling(window, min_periods=1).mean().values
    if meta is None or column not in meta.columns: raise ValueError(f"meta must contain '{column}'")
    X_a = X.copy()
    for c in sorted(meta[column].unique()):
        idx = np.where(meta[column] == c)[0]
        if len(idx) < window: print(f"TRA skip {column}={c}: {len(idx)} < window={window}"); continue
        X_a[idx] = pd.DataFrame(X[idx]).rolling(window, min_periods=1).mean().values
    return X_a
#endregion
# ═══════════════════════════════════════════════════════════════════════════════
#%% PCA (NIPALS)  (from 20260610_PLS_LS_Raman_Rev1.py)
#region PCA
def NIPALS_PCA(X, comp=2, wavelengths=None, meta=None,
               Load_plt=False, Var_plt=False, Score_plt=False,
               Score_Comps=(1, 2), StatsScore_plt=False, ScoreMatrix_plt=False):
    tol, max_iter = 1e-6, 300
    Xv = X.values.copy() if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float).copy()
    n, nf = Xv.shape
    wl    = np.arange(nf) if wavelengths is None else wavelengths
    L, T, EV = np.zeros((nf, comp)), np.zeros((n, comp)), np.zeros(comp)
    total_var = np.sum(np.var(Xv, axis=0, ddof=1)) * (n - 1)
    for a in range(comp):
        T[:, a] = Xv[:, np.argmax(np.var(Xv, axis=0))]
        for i in range(max_iter):
            L[:, a]  = Xv.T @ T[:, a] / (T[:, a] @ T[:, a])
            L[:, a] /= np.linalg.norm(L[:, a])
            t_new    = Xv @ L[:, a] / (L[:, a] @ L[:, a])
            delta    = np.max(np.abs(t_new - T[:, a]))
            T[:, a]  = t_new
            if delta < tol: break
        C      = np.outer(T[:, a], L[:, a])
        Xv    -= C
        EV[a]  = np.sum(C**2) / total_var * 100
        print(f" PC{a+1}: {EV[a]:.2f}% var  (converged in {i+1} iters)")
    sv = np.var(T, axis=0, ddof=1)
    if Var_plt:         _plot_variance(EV)
    if Load_plt:        _plot_loadings(wl, L, comp)
    if Score_plt:       _plot_scores(T, EV, Score_Comps, meta, sv, StatsScore_plt)
    if ScoreMatrix_plt: _plot_score_matrix(T, L, EV, wl, meta, sv, StatsScore_plt)
    return T, L, EV

def _get_concentration_colors(meta):
    uconcs = sorted(meta['concentration'].unique())
    return uconcs, plt.cm.cool(np.linspace(0, 1, len(uconcs)))

def _draw_t2_ellipse(ax, sx, sy, vx, vy, n, A, alpha, color, lw, label):
    lim  = (A*(n-1)/(n-A)) * f.ppf(alpha, A, n-A)
    mean = [sx.mean(), sy.mean()]
    h    = 2*np.sqrt(vy*lim)
    ell  = Ellipse(xy=mean, width=2*np.sqrt(vx*lim), height=h, angle=0,
                   edgecolor=color, facecolor='none', lw=lw, linestyle='--', label=label)
    ax.add_patch(ell)
    return ell, mean, h

def _plot_variance(EV):
    plt.figure(figsize=FIGS)
    plt.bar(range(1, len(EV)+1), EV, color='black')
    plt.xlabel('PC'); plt.ylabel('Variance (%)'); plt.title('PCA Variance Explained')
    plt.grid(True, axis='y', alpha=0.3); plt.tight_layout(); plt.show()

def _plot_loadings(wavelengths, L, comp):
    fig, ax = plt.subplots(figsize=FIGS)
    cmap = cm.get_cmap('cool', comp)
    for i in range(comp):
        ax.plot(wavelengths, L[:, i], color=cmap(i), label=f'PC{i+1}')
    ax.axhline(0, color='black', lw=1)
    ax.set_xlabel('Raman Shift (cm⁻¹)'); ax.set_ylabel('Loading'); ax.set_title('Loadings')
    ax.invert_xaxis(); ax.legend(); plt.tight_layout(); plt.show()

def _plot_scores(T, EV, Score_Comps, meta, sv, stats):
    if T.shape[1] < 2: print("Need ≥2 components for scores plot."); return
    fig, ax = plt.subplots(figsize=FIGSQ)
    px, py = Score_Comps[0]-1, Score_Comps[1]-1
    if meta is not None and 'concentration' in meta.columns:
        uconcs, colors = _get_concentration_colors(meta)
        for c, col in zip(uconcs, colors):
            m = meta['concentration'] == c
            ax.scatter(T[m, px], T[m, py], color=col, label=f'{c:g}', s=30)
        ax.legend(title='Metabolite', bbox_to_anchor=(1.05, 1), loc='upper left')
    else:
        ax.scatter(T[:, px], T[:, py], c='royalblue')
    ax.set_xlabel(f'PC{Score_Comps[0]} ({EV[px]:.1f}%)')
    ax.set_ylabel(f'PC{Score_Comps[1]} ({EV[py]:.1f}%)')
    ax.set_title('PCA Scores')
    if stats:
        n = T.shape[0]
        for alpha, color, lw, lbl in [(0.95,'hotpink',2,'95% T²'),(0.90,'orchid',2,'90% T²')]:
            ell, mean, h = _draw_t2_ellipse(ax, T[:,px], T[:,py], sv[px], sv[py], n, 2, alpha, color, lw, lbl)
            ax.text(mean[0], mean[1]+h/2, lbl, color=color, fontsize=10)
    ax.grid(True, alpha=0.3); plt.show()

def _plot_score_matrix(T, L, EV, wavelengths, meta, sv, stats):
    nc = T.shape[1]
    if nc < 2: print("Need ≥2 components for score matrix."); return
    fig, axes = plt.subplots(nc, nc, figsize=(3.8*nc, 3.8*nc))
    if nc == 1: axes = np.array([[axes]])
    n, handles, ellabels = T.shape[0], [], []
    uconcs, colors = [], []
    if meta is not None and 'concentration' in meta.columns:
        uconcs, colors = _get_concentration_colors(meta)
        handles = [Line2D([0],[0], marker='o', color='w', markerfacecolor=c,
                          markersize=8, label=f'{v:g}') for v, c in zip(uconcs, colors)]
    for i in range(nc):
        for j in range(nc):
            ax = axes[i, j]
            if i > j: ax.axis('off'); continue
            if i == j:
                ax.plot(wavelengths, L[:, j], color='plum', lw=1.2)
                ax.axhline(0, color='black', lw=1)
                ax.set_title(f'PC{j+1}\nVar Explained: {EV[j]:.1f}%', fontsize=12)
                tix = np.linspace(0, len(wavelengths)-1, 6).astype(int)
                ax.set_xticks(wavelengths[tix])
                ax.set_xticklabels([f'{wavelengths[k]:.0f}' for k in tix], fontsize=10)
                ax.set_xlabel('Raman Shift (cm⁻¹)', fontsize=12); ax.set_ylabel('Loadings', fontsize=12)
            else:
                xs, ys = T[:, j], T[:, i]
                if uconcs:
                    for c, col in zip(uconcs, colors):
                        ax.scatter(xs[meta['concentration']==c], ys[meta['concentration']==c], color=col, s=30)
                else:
                    ax.scatter(xs, ys, s=18, c='royalblue')
                if stats:
                    for alpha, color, lw, lbl in [(0.95,'hotpink',1.5,'95% T²'),(0.90,'orchid',1.2,'90% T²')]:
                        ell,_,_ = _draw_t2_ellipse(ax, xs, ys, sv[j], sv[i], n, 2, alpha, color, lw, lbl)
                        if i==0 and j==1: ellabels.append(ell)
                ax.axhline(0, color='lightgray', lw=0.8); ax.axvline(0, color='lightgray', lw=0.8)
                if i == 0:
                    ax.set_xlabel(f'PC{j+1}', fontsize=12)
                    ax.xaxis.set_label_position('top'); ax.xaxis.tick_top()
                else: ax.set_xticklabels([])
                if j == nc-1:
                    ax.set_ylabel(f'PC{i+1}', fontsize=12)
                    ax.yaxis.set_label_position('right'); ax.yaxis.tick_right()
                else: ax.set_yticklabels([])
                ax.grid(True, alpha=0.2)
    if handles:
        fig.legend(handles=handles+ellabels, title='Metabolite', loc='lower left',
                   bbox_to_anchor=(0.02, 0.02), fontsize=13, ncol=2)
    plt.suptitle('PCA Score Matrix with Loadings on Diagonal', fontsize=15, y=1.0)
    plt.tight_layout(); plt.show()
#endregion
# ═══════════════════════════════════════════════════════════════════════════════
#%% Utilities  (from 20260610_PLS_LS_Raman_Rev1.py)
#region Utilities
def remove_outliers(X, meta=None, n_comp=4, alpha=0.95):
    eigvals, eigvecs = np.linalg.eigh(np.cov(X, rowvar=False))
    eigvals, eigvecs = eigvals[::-1], eigvecs[:, ::-1]
    T2  = np.sum((X @ eigvecs)[:, :n_comp]**2 / eigvals[:n_comp], axis=1)
    n, A = X.shape[0], n_comp
    lim  = (A*(n-1)/(n-A)) * f.ppf(alpha, A, n-A)
    keep = T2 <= lim; out = np.where(~keep)[0]
    print(f"Outlier removal (PCs={n_comp}, α={alpha}): {len(out)} removed → {out}")
    return X[keep], (meta.iloc[keep].reset_index(drop=True) if meta is not None else None), keep, out

def evaluate_clustering(Scores, meta, n_comps=2):
    if meta is None or 'concentration' not in meta.columns:
        raise ValueError("meta must contain 'concentration'")
    X, labels = Scores[:, :n_comps], meta['concentration'].values
    if len(np.unique(labels)) < 2: raise ValueError("Need ≥2 groups")
    fns = {'silhouette': silhouette_score, 'davies_bouldin': davies_bouldin_score,
           'calinski_harabasz': calinski_harabasz_score}
    results = {}
    print("\n--- Clustering Assessment ---")
    for name, fn in fns.items():
        try:    results[name] = fn(X, labels); print(f"  {name}: {results[name]:.4f}")
        except Exception as e: results[name] = f"Error: {e}"; print(f"  {name}: {results[name]}")
    return results
#endregion
# ═══════════════════════════════════════════════════════════════════════════════
#%% PLS (NIPALS)  (from 20260610_PLS_LS_Raman_Rev1.py)
#region PLS
def NIPALS_PLS(X, y, n_comp=2, tol=1e-6, max_iter=300, table=True):
    """NIPALS PLS. Returns W, T, P, C, X_mean, y_mean, R², RMSE, SSX."""
    X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float)
    if y.ndim == 1: y = y.reshape(-1, 1)
    n, nf = X.shape
    X0, y0 = X.copy(), y.copy()
    Xm, ym = X.mean(axis=0), y.mean()
    X, y   = X - Xm, y - ym
    W = np.zeros((nf, n_comp)); T = np.zeros((n, n_comp))
    P = np.zeros((nf, n_comp)); C = np.zeros((y.shape[1], n_comp))
    Xr, yr = X.copy(), y.copy()
    SSX = np.zeros(n_comp + 1); SSX[0] = np.sum(Xr**2)
    log = []
    for a in range(n_comp):
        u, converged, delta = yr[:, [0]], False, np.inf
        for i in range(max_iter):
            w = Xr.T @ u / (u.T @ u); w /= np.linalg.norm(w)
            t = Xr @ w / (w.T @ w)
            c = yr.T @ t / (t.T @ t)
            u_new = yr @ c / (c.T @ c)
            delta = np.linalg.norm(u_new - u)
            if delta < tol: converged = True; break
            u = u_new
        if not converged:
            warnings.warn(f"Component {a+1} did not converge (delta={delta:.2e})")
        log.append((a+1, i+1, delta, converged))
        p = Xr.T @ t / (t.T @ t)
        Xr -= t @ p.T; yr -= t @ c.T
        W[:,a]=w.flat; T[:,a]=t.flat; P[:,a]=p.flat; C[:,a]=c.flat
        SSX[a+1] = np.sum(Xr**2)
    if table:
        print("\nNIPALS Convergence:")
        print(f"{'Comp':>5}  {'Iters':>6}  {'Delta':>12}  Status")
        print("-" * 38)
        for comp, iters, d, ok in log:
            print(f"{comp:>5}  {iters:>6}  {d:>12.2e}  {'OK' if ok else '*** MAX ITER ***'}")
    R2, RMSE = pls_train_metrics(X0, y0, W, P, C, Xm, ym)
    return W, T, P, C, Xm, ym, R2, RMSE, SSX

def pls_predict(X_new, W, P, C, X_mean, y_mean):
    return (X_new - X_mean) @ (W @ np.linalg.inv(P.T @ W)) @ C.T + y_mean

def pls_train_metrics(X, y, W, P, C, X_mean, y_mean):
    res = y - pls_predict(X, W, P, C, X_mean, y_mean)
    RSS = np.sum(res**2); TSS = np.sum((y - y.mean())**2)
    return 1 - RSS/TSS, np.sqrt(RSS/len(y))

def compute_rmsep(X_val, y_val, W, P, C, X_mean, y_mean):
    """RMSE of prediction on an independent (already-preprocessed) held-out set.

    Unlike RMSECV (resampled from the training data), RMSEP uses points that never
    took part in fitting or component selection — the offline samples TRAIN_RANDOM_FRAC
    excluded from training.
    """
    y_val = np.asarray(y_val, dtype=float).ravel()
    y_pred = pls_predict(X_val, W, P, C, X_mean, y_mean).ravel()
    return np.sqrt(np.mean((y_val - y_pred)**2)), y_pred

def pls_cv(X, y, n_comp=2, cv_folds=5):
    """K-fold CV. Returns PRESS, Q², RMSECV."""
    X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float)
    if y.ndim == 1: y = y.reshape(-1, 1)
    yt, yp = [], []
    for tr, te in KFold(n_splits=cv_folds, shuffle=True, random_state=42).split(X):
        W,_,P,C,Xm,ym,_,_,_ = NIPALS_PLS(X[tr], y[tr], n_comp=n_comp, table=False)
        yt.append(y[te]); yp.append(pls_predict(X[te], W, P, C, Xm, ym))
    yt, yp = np.vstack(yt), np.vstack(yp)
    PRESS = np.sum((yt - yp)**2)
    return PRESS, 1 - PRESS/np.sum((yt - yt.mean())**2), np.sqrt(PRESS/len(yt))

def pls_select_components(X, y, max_comp=10, cv_folds=5, plotting=True, X_val=None, y_val=None):
    """X_val/y_val: optional preprocessed held-out set (same columns as X) used to
    additionally score every candidate component count with RMSEP."""
    has_val = X_val is not None and y_val is not None
    r2, q2, rmsec, rmsecv, rmsep = [], [], [], [], []
    cr = range(1, max_comp + 1)
    for nc in cr:
        W,_,P,C,Xm,ym,R2,RC,_ = NIPALS_PLS(X, y, n_comp=nc, table=False)
        _,Q2,RCV = pls_cv(X, y, n_comp=nc, cv_folds=cv_folds)
        r2.append(R2); q2.append(Q2); rmsec.append(RC); rmsecv.append(RCV)
        if has_val:
            rp, _ = compute_rmsep(X_val, y_val, W, P, C, Xm, ym)
            rmsep.append(rp)
    if plotting:
        fig, axes = plt.subplots(1, 2, figsize=FIGS)
        axes[0].plot(cr, r2, 'o-', color='orchid', label='R²')
        axes[0].plot(cr, q2, 's--', color='skyblue', label='Q²')
        axes[0].set(xlabel='Components', ylabel='Score', title='R² vs Q²')
        axes[0].legend(); axes[0].grid(True, alpha=0.3); axes[0].set_xticks(list(cr))
        axes[1].plot(cr, rmsec, 'o-', color='orchid', label='RMSEC')
        axes[1].plot(cr, rmsecv, 's--', color='skyblue', label='RMSECV')
        if has_val:
            axes[1].plot(cr, rmsep, '^:', color='mediumseagreen', label='RMSEP')
        axes[1].set(xlabel='Components', ylabel='RMSE', title='RMSEC vs RMSECV')
        axes[1].legend(); axes[1].grid(True, alpha=0.3); axes[1].set_xticks(list(cr))
        plt.suptitle('PLS Component Selection', fontsize=14); plt.tight_layout(); plt.show()
    return list(cr), r2, q2, rmsec, rmsecv, (rmsep if has_val else None)

def select_n_comp(X, y, max_comp=5, cv_folds=5, threshold=0.05):
    q2_list = []
    for nc in range(1, max_comp + 1):
        _, Q2, _ = pls_cv(X, y, n_comp=nc, cv_folds=cv_folds)
        q2_list.append(Q2)
    best_nc = max(range(len(q2_list)), key=lambda i: q2_list[i]) + 1
    return best_nc, q2_list

def calculate_vip(W, SSX):
    W  = np.asarray(W)
    SS = -np.diff(SSX)
    return np.sqrt(W.shape[0] * (W**2 @ SS) / SS.sum())
#endregion
# ═══════════════════════════════════════════════════════════════════════════════
#%% PLS Plots  (from 20260610_PLS_LS_Raman_Rev1.py)
#region PLS Plots
def _add_peaks(ax, peaks=PEAKS, alpha=0.6, lw=0.9, label=True):
    for x, ls, lbl in peaks:
        ax.axvline(x, color='steelblue', linestyle=ls, alpha=alpha, linewidth=lw,
                   label=f'{lbl} cm⁻¹' if label else None)

def plot_vip(vip_scores, wavelengths, n_comp=None, threshold=1.0,
             xlim=None, ylim=None, title=None, add_peaks=True):
    wl, vs = np.asarray(wavelengths), np.asarray(vip_scores)
    fig, ax = plt.subplots(figsize=FIGS)
    ax.fill_between(wl, vs, threshold, where=(vs>=threshold), alpha=0.25, color='orchid', label=f'VIP ≥ {threshold}')
    ax.plot(wl, vs, color='orchid', lw=1.2, label='VIP score')
    ax.axhline(threshold, color='black', lw=1, linestyle='--', label=f'Threshold = {threshold}')
    if add_peaks:
        _add_peaks(ax)
    ax.set_xlabel('Raman Shift (cm⁻¹)'); ax.set_ylabel('VIP Score')
    ax.set_title(title or (f'VIP Scores — {n_comp} Components' if n_comp else 'VIP Scores'))
    ax.set_xlim(xlim or (wl[0], wl[-1]))
    if ylim: ax.set_ylim(ylim)
    ax.legend(loc='upper right', fontsize=10); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.show()

def plot_pls_weights(W, wavelengths, n_comp=None, xlim=None, ylim=None, title=None):
    W, wl  = np.asarray(W), np.asarray(wavelengths)
    n_comp = min(n_comp, W.shape[1]) if n_comp else W.shape[1]
    cmap   = cm.get_cmap('cool', n_comp)
    fig, ax = plt.subplots(figsize=FIGS)
    for i in range(n_comp):
        ax.plot(wl, W[:, i], color=cmap(i), lw=1.2, label=f'LV{i+1}')
    ax.axhline(0, color='black', lw=1); _add_peaks(ax)
    ax.set_xlabel('Raman Shift (cm⁻¹)'); ax.set_ylabel('Weight Value')
    ax.set_title(title or f'PLS Weights — {n_comp} Components')
    ax.set_xlim(xlim or (wl[0], wl[-1]))
    if ylim: ax.set_ylim(ylim)
    ax.invert_xaxis(); ax.legend(loc='upper right', fontsize=10); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.show()

def plot_pls_summary(W, wavelengths, vip_scores,
                     r2_list, q2_list, rmsec_list, rmsecv_list, rmsep_list=None,
                     n_comp=None, xlim=None, vip_threshold=1.0,
                     peaks=True, selected_n_comp=None, title=True, meta=None, unit='g/L',
                     metabolite='Metabolite'):
    
    W, wl, vs = np.asarray(W), np.asarray(wavelengths), np.asarray(vip_scores)
    n_comp    = min(n_comp, W.shape[1]) if n_comp else W.shape[1]
    cr        = list(range(1, len(r2_list) + 1))
    n_wcols, n_wrows = 3, int(np.ceil(n_comp / 3))
    h_ratios = [3.5, 3.0] + [2.5] * n_wrows
    fig    = plt.figure(figsize=(FIGS[0], sum(h_ratios) + 0.8))
    outer  = GridSpec(2 + n_wrows, 1, figure=fig, height_ratios=h_ratios, hspace=0.55)
    mgs    = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.28)
    ax_r2  = fig.add_subplot(mgs[0, 0])
    ax_rm  = fig.add_subplot(mgs[0, 1])
    ax_vip = fig.add_subplot(outer[1])
    wgs    = [GridSpecFromSubplotSpec(1, n_wcols, subplot_spec=outer[2+r], wspace=0.12)
              for r in range(n_wrows)]
    cmap   = cm.get_cmap('cool', n_comp + 1)

    def _sel_vline(ax):
        if selected_n_comp is not None:
            ax.axvline(selected_n_comp, color='black', lw=1.2, linestyle=':', label=f'Selected = {selected_n_comp}')

    ax_r2.plot(cr, r2_list, 'o-', color='orchid', label='R² (cal.)')
    ax_r2.plot(cr, q2_list, 's--', color='skyblue', label='Q² (CV)')
    _sel_vline(ax_r2)
    ax_r2.set(xlabel='Components', ylabel='Score', title='R² vs Q²')
    ax_r2.legend(fontsize=9); ax_r2.grid(True, alpha=0.3); ax_r2.set_xticks(cr)

    ax_rm.plot(cr, rmsec_list,  'o-',  color='orchid',  label='RMSEC')
    ax_rm.plot(cr, rmsecv_list, 's--', color='skyblue', label='RMSECV')
    has_rmsep = rmsep_list is not None and len(rmsep_list) == len(cr)
    if has_rmsep:
        ax_rm.plot(cr, rmsep_list, '^:', color='mediumseagreen', label='RMSEP')
    _sel_vline(ax_rm)
    ax_rm.set(xlabel='Components', ylabel='RMSE', title='RMSEC vs RMSECV' + (' vs RMSEP' if has_rmsep else ''))
    ax_rm.legend(fontsize=9); ax_rm.grid(True, alpha=0.3); ax_rm.set_xticks(cr)
    rm_max = max(max(rmsec_list), max(rmsecv_list), max(rmsep_list) if has_rmsep else 0)
    ax_rm.set_ylim(0, rm_max * 1.12)

    xlim_v = xlim or (wl.min(), wl.max())
    ax_vip.fill_between(wl, vs, vip_threshold, where=(vs>=vip_threshold),
                        alpha=0.25, color='orchid', label=f'VIP ≥ {vip_threshold}')
    ax_vip.plot(wl, vs, color='orchid', lw=1.2, label='VIP score')
    ax_vip.axhline(vip_threshold, color='black', lw=1, linestyle='--', label=f'Threshold = {vip_threshold}')
    if peaks:
        _add_peaks(ax_vip)
    ax_vip.set(xlabel='Raman Shift (cm⁻¹)', ylabel='VIP Score', title='VIP Scores', xlim=xlim_v)
    ax_vip.legend(loc='upper right', fontsize=8, ncol=4)

    Ws  = W[:, :n_comp]; pad = (Ws.max() - Ws.min()) * 0.12
    ylim_w = (Ws.min() - pad, Ws.max() + pad); xlim_w = xlim or (wl.min(), wl.max())
    for i in range(n_comp):
        row, col = i // n_wcols, i % n_wcols
        ax_w = fig.add_subplot(wgs[row][0, col])
        ax_w.plot(wl, W[:, i], color=cmap(i+1), lw=1.2)
        ax_w.axhline(0, color='black', lw=0.7)
        if peaks: _add_peaks(ax_w, alpha=0.6, lw=0.7, label=False)
        ax_w.set_title(f'Latent Variable {i+1} Weights', fontsize=10, color='black')
        ax_w.set_xlabel('Raman Shift (cm⁻¹)', fontsize=8)
        ax_w.set_xlim(xlim_w); ax_w.set_ylim(ylim_w); ax_w.tick_params(labelsize=8)
        if col == 0: ax_w.set_ylabel('Weighting', fontsize=8)
        else:        ax_w.tick_params(labelleft=False)

    if title and meta is not None:
        metabolites = sorted(meta["concentration"].unique().tolist())
        fig.suptitle(f'PLS Summary — {metabolite}', #{[round(m,2) for m in metabolites]} {unit}',
                     fontsize=14, y=0.95)
    plt.tight_layout(); plt.show()

def plot_pls_parity(y_true, y_pred, title=None, unit='g/L', metabolite='Metabolite'):
    """Measured vs predicted metabolite on the training/matched data."""
    y_true = np.asarray(y_true).ravel(); y_pred = np.asarray(y_pred).ravel()
    rmse = np.sqrt(np.mean((y_true - y_pred)**2))
    ss_res = np.sum((y_true - y_pred)**2); ss_tot = np.sum((y_true - y_true.mean())**2)
    r2 = 1 - ss_res/ss_tot
    fig, ax = plt.subplots(figsize=FIGSQ)
    lo = min(y_true.min(), y_pred.min()); hi = max(y_true.max(), y_pred.max())
    pad = (hi - lo) * 0.06
    ax.plot([lo-pad, hi+pad], [lo-pad, hi+pad], 'k--', lw=1, label='1:1')
    ax.scatter(y_true, y_pred, c='orchid', s=28, alpha=0.7, edgecolor='none')
    ax.set_xlabel(f'Measured {metabolite} ({unit})'); ax.set_ylabel(f'Predicted {metabolite} ({unit})')
    ax.set_title(f'{title or f"PLS Parity — {metabolite}"}\nR²={r2:.3f}  RMSE={rmse:.3f} {unit}')
    ax.set_xlim(lo-pad, hi+pad); ax.set_ylim(lo-pad, hi+pad)
    ax.legend(); ax.grid(True, alpha=0.3); plt.tight_layout(); plt.show()
#endregion
# ═══════════════════════════════════════════════════════════════════════════════
#%% PREDICT-OVER-TIME  (new — apply trained PLS to every scan of the exposure)
#region Predict over time
def preprocess_for_prediction(X_all, meta_all, wavelengths, pp_kwargs, msc_ref=None, mc_ref=None):
    """Preprocess new (unlabeled or held-out) scans with the SAME recipe used for
    training, centered against the TRAINING set's mean spectrum.

    mc_ref should be the mean spectrum captured from the training block (its
    fully-preprocessed-but-pre-mc X, averaged over rows) — pass it so new/held-out
    data is centered against that fixed calibration baseline. If mc_ref is None
    this falls back to self-centering on this batch's own mean, which biases
    predictions toward this batch's own average rather than the trained scale
    (fine only when this IS the training set, i.e. self-mean = the baseline).
    (SNV/ALS/SG/range/msc are per-spectrum or reference-based and remain valid
    regardless.)

    Used by both predict_timeseries (unlabeled trajectory prediction) and RMSEP
    scoring (labeled held-out points withheld from training).
    """
    kw = dict(pp_kwargs)
    kw['mc'] = True
    kw['tra_column'] = None               # no training labels to group by; roll a plain mean over consecutive scans in time instead
    kw.pop('selected_ranges', None)       # passed explicitly below
    ranges = pp_kwargs.get('selected_ranges')

    return preprocess_raman(
        X_all, wavelengths=wavelengths.copy(), selected_ranges=ranges,
        meta=meta_all, msc_ref=msc_ref, mc_ref=mc_ref,
        **{k: v for k, v in kw.items() if k not in ('msc_ref', 'mc_ref')}
    )

def predict_timeseries(X_all, meta_all, wavelengths,
                       pp_kwargs, W, P, C, X_mean, y_mean,
                       msc_ref=None, mc_ref=None, smooth_window=None,
                       clip_min=0.0, clip_max=None):
    """Preprocess ALL scans of the selected exposure with the SAME recipe used for
    training, then predict metabolite for each scan.

    mc_ref: training set's mean spectrum — see preprocess_for_prediction. Always
    pass this in production use; omitting it falls back to (incorrect) self-
    centering on the new batch's own mean.

    clip_min/clip_max bound the predicted values (e.g. concentrations can't be
    negative); pass None for either to leave that side unbounded.

    Returns a DataFrame with time and predicted metabolite, sorted by time.
    """
    Xp, wl = preprocess_for_prediction(X_all, meta_all, wavelengths, pp_kwargs,
                                       msc_ref=msc_ref, mc_ref=mc_ref)
    if Xp.shape[1] != W.shape[0]:
        raise ValueError(
            f"Preprocessed width {Xp.shape[1]} != model variables {W.shape[0]}. "
            "Ensure selected_ranges match the training recipe.")
    y_hat = pls_predict(Xp, W, P, C, X_mean, y_mean).ravel()
    if clip_min is not None or clip_max is not None:
        y_hat = np.clip(y_hat, clip_min, clip_max)

    out = meta_all.reset_index(drop=True).copy()
    out["time"] = pd.to_datetime(out["time"], errors="coerce")
    out["metabolite_pred"] = y_hat
    out = out.sort_values("time").reset_index(drop=True)
    if smooth_window and smooth_window > 1 and len(out) >= smooth_window:
        out["metabolite_pred_smooth"] = (
            out["metabolite_pred"].rolling(smooth_window, min_periods=1, center=True).mean())
    return out, wl

def plot_metabolite_over_time(pred_df, metabolite_df, exposure, channel="raman3",
                              show_smooth=True, title=None, unit='g/L', metabolite='Metabolite',
                              metabolite_df_full=None, run_start=None):
    """Plot predicted metabolite over time with offline reference points.

    metabolite_df      — points used for training (always plotted, filled markers).
    metabolite_df_full — optional full dataset; held-out points shown as open markers.
                         Pass when training on a subset to compare against all data.
    run_start           — reference "day 0" (inoculation) timestamp. Defaults to the
                         first Raman scan's time, which understates elapsed time for
                         any probe (e.g. Raman) that came online after inoculation —
                         pass the run's actual inoculation time to match the offline
                         sample sheet's "Days Since Inoculation" column.
    """
    t0 = run_start if run_start is not None else pred_df["time"].min()
    pred_elapsed = (pred_df["time"] - t0).dt.total_seconds() / 86400

    fig, ax = plt.subplots(figsize=FIGS)
    ax.plot(pred_elapsed, pred_df["metabolite_pred"], '-', color='cornflowerblue',
            lw=0.8, alpha=0.55, label='PLS Prediction - Per Scan')
    if show_smooth and "metabolite_pred_smooth" in pred_df.columns:
        ax.plot(pred_elapsed, pred_df["metabolite_pred_smooth"], '-', color='dodgerblue',
                lw=2.0, label='PLS Prediction - Smoothed')

    # Training points (filled)
    has_subset = metabolite_df_full is not None and len(metabolite_df) < len(metabolite_df_full)
    train_label = f'Flex2 {metabolite} - Training' if has_subset else f'Flex2 {metabolite}'
    train_elapsed = (metabolite_df["time"] - t0).dt.total_seconds() / 86400
    ax.plot(train_elapsed, metabolite_df["metabolite"], 'o', color='violet',
            ms=8, zorder=6, label=train_label)

    # Held-out points (open markers) when a full reference set is provided
    if has_subset:
        held = metabolite_df_full[~metabolite_df_full["time"].isin(metabolite_df["time"])]
        if not held.empty:
            held_elapsed = (held["time"] - t0).dt.total_seconds() / 86400
            ax.plot(held_elapsed, held["metabolite"], 'o', color='darkorchid',
                    ms=9, zorder=5, markerfacecolor='none', markeredgewidth=1.8,
                    label=f'Flex2 {metabolite} - Excluded, n={len(held)})')

    ax.set_xlabel('Days Since Inoculation'); ax.set_ylabel(f'{metabolite} ({unit})')
    ax.set_title(title or f'{metabolite} over time — PLS soft sensor '
                          f'({channel}, {exposure} ms exposure)')
    ax.legend(loc='best'); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.show()
#endregion
# ═══════════════════════════════════════════════════════════════════════════════
#%% Grid Search Worker  (adapted from 20260610_PLS_LS_Raman_Rev1.py)
#region Grid Search Worker
def _gs_worker(params, als_cache, meta_cache, run_pca, run_pls,
               pca_n_comp, pls_max_comp, cv_folds, vip_peaks=None,
               als_val_cache=None, val_meta_cache=None):
    """Evaluate one preprocessing combination. Returns dict or None.
    params includes (gs_exp, gs_win) so exposure/window are part of the sweep.
    als_val_cache/val_meta_cache: same shape as als_cache/meta_cache but built from
    the held-out points, used to additionally score RMSEP (skipped if not given)."""
    import io, contextlib, warnings as _w
    from sklearn.decomposition import PCA as _PCA

    gs_exp, gs_win, order, r, lam, p_val, tcs_tog, tw, tp, tra_tog, rw, sg_tog, sw, sp = params
    key = (gs_exp, gs_win, str(r), lam, p_val)
    if key not in als_cache: return None
    X_als, wl_als = als_cache[key]
    meta = meta_cache[(gs_exp, gs_win)]
    rem_ops = [op for op in order if op not in ('range', 'ALS')]

    with contextlib.redirect_stdout(io.StringIO()):
        try:
            X_proc, wl = preprocess_raman(
                X_als.copy(), wavelengths=wl_als.copy(), order=rem_ops,
                TCS=tcs_tog, meta=meta, tcs_window=tw, tcs_poly=tp,
                TRA=tra_tog, tra_window=rw,
                SG=sg_tog,   sg_window=sw, sg_poly=sp,
                ALS=False, snv=True, msc=False, mc=True,
            )
            X_c, meta_c, _, _ = remove_outliers(X_proc, meta=meta, n_comp=4, alpha=0.99)
            if X_c.shape[0] < 10: return None
            rec = {"exposure": gs_exp, "match_window_min": gs_win,
                   "Order": ' > '.join(order), "Range": str(r),
                   "lambda": lam, "p": p_val,
                   "TCS": tcs_tog, "TCS_win": tw, "TCS_poly": tp,
                   "TRA": tra_tog, "TRA_win": rw,
                   "SG":  sg_tog,  "SG_win":  sw, "SG_poly":  sp,
                   "n_samples": X_c.shape[0]}
            if run_pca:
                n_pca = min(pca_n_comp, X_c.shape[0]-1, X_c.shape[1])
                if meta_c['concentration'].nunique() >= 2:
                    Sp = _PCA(n_components=n_pca).fit_transform(X_c)
                    lb = meta_c['concentration'].values
                    with _w.catch_warnings():
                        _w.simplefilter('ignore')
                        rec['silhouette']        = silhouette_score(Sp, lb)
                        rec['davies_bouldin']    = davies_bouldin_score(Sp, lb)
                        rec['calinski_harabasz'] = calinski_harabasz_score(Sp, lb)
            if run_pls:
                y = meta_c['concentration'].values.astype(float)
                nc, _ = select_n_comp(X_c, y, max_comp=pls_max_comp, cv_folds=cv_folds, threshold=0.1)
                _, Q2, RMSECV = pls_cv(X_c, y, n_comp=nc, cv_folds=cv_folds)
                W_gs, _, P_gs, C_gs, Xm_gs, ym_gs, R2, RMSEC, SSX_gs = NIPALS_PLS(X_c, y, n_comp=nc, table=False)
                rec.update({'n_comp': nc, 'Q2': Q2, 'RMSECV': RMSECV, 'R2': R2, 'RMSEC': RMSEC})

                # RMSEP: score against held-out points, preprocessed with this same recipe
                if als_val_cache is not None and key in als_val_cache:
                    meta_val = (val_meta_cache or {}).get((gs_exp, gs_win))
                    if meta_val is not None and len(meta_val) > 0:
                        X_val_als, wl_val_als = als_val_cache[key]
                        try:
                            # CAVEAT: mc=True here self-centers the held-out block on its
                            # OWN mean rather than X_c's training mean (see MC_REF in the
                            # MAIN block / preprocess_for_prediction's docstring) — RMSEP
                            # from this sweep is optimistic relative to true deployment
                            # centering. Not fixed here since it needs a per-recipe mean
                            # cached alongside X_c per `key`; fine for relative ranking of
                            # candidates, but re-derive RMSEP properly (via MC_REF) for the
                            # recipe you actually deploy.
                            X_val_proc, _ = preprocess_raman(
                                X_val_als.copy(), wavelengths=wl_val_als.copy(), order=rem_ops,
                                TCS=tcs_tog, meta=meta_val, tcs_window=tw, tcs_poly=tp,
                                TRA=tra_tog, tra_window=rw,
                                SG=sg_tog,   sg_window=sw, sg_poly=sp,
                                ALS=False, snv=True, msc=False, mc=True,
                            )
                            if X_val_proc.shape[1] == W_gs.shape[0]:
                                y_val_gs = meta_val['concentration'].values.astype(float)
                                RMSEP, _ = compute_rmsep(X_val_proc, y_val_gs, W_gs, P_gs, C_gs, Xm_gs, ym_gs)
                                rec['RMSEP'] = RMSEP
                                rec['n_val'] = X_val_proc.shape[0]
                        except Exception:
                            pass

                if vip_peaks:
                    vip = calculate_vip(W_gs, SSX_gs)
                    scores = [vip[int(np.argmin(np.abs(wl - pk)))]
                              for pk in vip_peaks if wl.min() <= pk <= wl.max()]
                    rec['vip_peaks_mean'] = float(np.mean(scores)) if scores else np.nan
            return rec
        except Exception:
            return None
#endregion
# ═══════════════════════════════════════════════════════════════════════════════
#%% MAIN
#region MAIN
if __name__ == "__main__":
    
    # ── User configuration ───────────────────────────────────────────────────
    METABOLITE       = "glucose"   # ← change to switch: glutamine, glutamate, glucose, lactate, nh4, na, k, ca, osmolality, ph, po2, pco2
    METABOLITE_UNIT  = METABOLITE_UNITS[METABOLITE]
    METABOLITE_NAME  = METABOLITE_DISPLAY[METABOLITE]

    PRED_MIN = 0    # floor on predicted metabolite over time; concentrations can't be negative
    PRED_MAX = 400   # optional ceiling in {METABOLITE_UNIT}, e.g. feed concentration; None = unbounded

    # ── Training subset selection ─────────────────────────────────────────────
    # Flex_full always holds every measured point and is used on the final plot.
    # The three filters below are applied in order; set all to None to use everything.

    TRAIN_START       = None   # date lower bound  e.g. "2026-05-12 00:00"
    TRAIN_END         = None   # date upper bound  e.g. "2026-05-20 12:00"
    TRAIN_RANDOM_FRAC = None   # random draw after date filter  e.g. 0.7 = 70 % of points
    RANDOM_SEED       = 38     # seed for TRAIN_RANDOM_FRAC reproducibility

    # Hard exclude — unlike TRAIN_END (which only splits train vs. held-out), points
    # after this cutoff are dropped from FlexR_full/FlexP_full entirely: never trained
    # on, never used for held-out RMSEP, never shown on the "excluded" plot overlay.
    # Use for known-bad periods (e.g. a reactor excursion) that shouldn't influence the
    # model or its validation score at all.  None = no hard exclude.
    DATA_CUTOFF_END   = "2026-05-27 00:00:00"   # e.g. "2026-06-02 00:00:00"

    TARGET_EXPOSURES = [200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100]
    CHANNELS         = ['raman1', 'raman2', 'raman3']

    PEAKS            = [(911, '-',  'C-C ~911'), (1060, '-.', 'C-O/C-C-O ~1060'),
                        (1125, ':',  'C-C/C-O ~1125'),    (1456, '--', 'C-H ~1456')] #set to glucose

    SELECTED_CHANNEL   = 'raman3'   # Raman channel used to train the model
    SELECTED_EXPOSURE  = 600        # exposure (ms) used to train the model
    MATCH_WINDOW_MIN   = 90.0       # ±minutes for reactor training time-match
    N_AVG              = {'raman1': 1, 'raman2': 1, 'raman3': 1}

    # Permeate Raman — channel/exposure to apply the trained reactor model to.
    # The model is NOT retrained; these spectra are just pushed through predict_timeseries
    # and the output is compared against FlexP offline measurements.
    SELECTED_CHANNEL_P  = 'raman2'  # permeate Raman channel (often fixed-exposure raman1/2)
    SELECTED_EXPOSURE_P = 1100      # permeate exposure (ms); ignored for raman1/raman2

    USE_LOCAL_JSON = False   # True = load from JSON file; False = load from MongoDB

    # ── Load ──────────────────────────────────────────────────────────────────
    #A = Time of Sample
    #AO = Glutamine (mmol/L)
    #AP = Glutamate (mmol/L)
    #AQ = Glucose (g/L)
    #AR = Lactate (g/L)
    #AS = NH4+ (mmol/L)
    #AT = Na+ (mmol/L)
    #AU = K+ (mmol/L)
    #AV = Ca++ (mmol/L)
    #AW = Osmolality (mOsm/kg)
    #AX = pH
    #AY = PO2 (mmHg)
    #AZ = PCO2 (mmHg)

    # ── Reactor offline samples (AO:AZ) ──────────────────────────────────────
    FlexRData = read_excel_live(ExcelSheet, sheet_name="Reactor - Sample Data",
                              usecols=f"A,{METABOLITE_R_COLS[METABOLITE]}", skiprows=1)
    FlexRData.columns = ["time", "metabolite"]
    FlexRData = FlexRData.dropna(subset=["metabolite"]).reset_index(drop=True)
    FlexR_full = load_offline_data(entries=FlexRData)
    if DATA_CUTOFF_END is not None:
        n_before = len(FlexR_full)
        FlexR_full = FlexR_full[FlexR_full["time"] <= pd.Timestamp(DATA_CUTOFF_END)].reset_index(drop=True)
        print(f"Hard cutoff (R): dropped {n_before - len(FlexR_full)} points after {DATA_CUTOFF_END}")

    FlexR_df = FlexR_full.copy()
    if TRAIN_START is not None:
        FlexR_df = FlexR_df[FlexR_df["time"] >= pd.Timestamp(TRAIN_START)]
    if TRAIN_END is not None:
        FlexR_df = FlexR_df[FlexR_df["time"] <= pd.Timestamp(TRAIN_END)]
    if TRAIN_RANDOM_FRAC is not None:
        n_train = max(2, int(round(len(FlexR_df) * TRAIN_RANDOM_FRAC)))
        rng = np.random.default_rng(RANDOM_SEED)
        chosen = np.sort(rng.choice(len(FlexR_df), size=n_train, replace=False))
        FlexR_df = FlexR_df.iloc[chosen]
    FlexR_df = FlexR_df.reset_index(drop=True)
    if len(FlexR_df) < len(FlexR_full):
        print(f"Training subset (R): {len(FlexR_df)}/{len(FlexR_full)} points"
              + (f"  from {TRAIN_START}" if TRAIN_START else "")
              + (f"  to {TRAIN_END}" if TRAIN_END else "")
              + (f"  random {TRAIN_RANDOM_FRAC:.0%} seed={RANDOM_SEED}" if TRAIN_RANDOM_FRAC else ""))

    # ── Permeate (Flex2) samples (H:S) ───────────────────────────────────────
    FlexPData = read_excel_live(ExcelSheet, sheet_name="Permeate - Sample Data",
                              usecols=f"A,{METABOLITE_P_COLS[METABOLITE]}", skiprows=1)
    FlexPData.columns = ["time", "metabolite"]
    FlexPData = FlexPData.dropna(subset=["metabolite"]).reset_index(drop=True)
    FlexP_full = load_offline_data(entries=FlexPData)
    if DATA_CUTOFF_END is not None:
        n_before_p = len(FlexP_full)
        FlexP_full = FlexP_full[FlexP_full["time"] <= pd.Timestamp(DATA_CUTOFF_END)].reset_index(drop=True)
        print(f"Hard cutoff (P): dropped {n_before_p - len(FlexP_full)} points after {DATA_CUTOFF_END}")

    FlexP_df = FlexP_full.copy()
    if TRAIN_START is not None:
        FlexP_df = FlexP_df[FlexP_df["time"] >= pd.Timestamp(TRAIN_START)]
    if TRAIN_END is not None:
        FlexP_df = FlexP_df[FlexP_df["time"] <= pd.Timestamp(TRAIN_END)]
    if TRAIN_RANDOM_FRAC is not None:
        rng_p = np.random.default_rng(RANDOM_SEED)
        n_train_p = max(2, int(round(len(FlexP_df) * TRAIN_RANDOM_FRAC)))
        chosen_p = np.sort(rng_p.choice(len(FlexP_df), size=n_train_p, replace=False))
        FlexP_df = FlexP_df.iloc[chosen_p]
    FlexP_df = FlexP_df.reset_index(drop=True)
    if len(FlexP_df) < len(FlexP_full):
        print(f"Training subset (P): {len(FlexP_df)}/{len(FlexP_full)} points"
              + (f"  from {TRAIN_START}" if TRAIN_START else "")
              + (f"  to {TRAIN_END}" if TRAIN_END else "")
              + (f"  random {TRAIN_RANDOM_FRAC:.0%} seed={RANDOM_SEED}" if TRAIN_RANDOM_FRAC else ""))

    # ── Loading Raman Data ───────────────────────────────────────
    df = load_raman_json(TARGET_EXPOSURES) if USE_LOCAL_JSON else load_raman_mongodb(TARGET_EXPOSURES)
    df = filter_by_exposure(df, include_exposures=TARGET_EXPOSURES)
    df_avg = average_spectra(df, n_avg=N_AVG, channels=CHANNELS, group_col='exposure3')
    X_long, meta_long = make_long_spectra(df_avg, channels=tuple(CHANNELS),
                                          target_exposures=TARGET_EXPOSURES,
                                          include_raman12=True)
    wavelengths = np.linspace(200, 3300, X_long.shape[1])

    # ── Pick exposure/channel → raw X blocks ───────────────────────────────────
    X_exp, meta_exp = select_exposure_channel(
        X_long, meta_long, exposure=SELECTED_EXPOSURE, channel=SELECTED_CHANNEL)

    X_exp_P, meta_exp_P = select_exposure_channel(
        X_long, meta_long, exposure=SELECTED_EXPOSURE_P, channel=SELECTED_CHANNEL_P)

    # ── Build training X/Y by time-matching to offline metabolite ─────────────────
    X_tr, meta_tr = match_raman_to_Flex(
        X_exp, meta_exp, FlexR_df, match_window_min=MATCH_WINDOW_MIN)
    y_tr = meta_tr['concentration'].values.astype(float)   # == metabolite
    print(f"\nTraining block: X {X_tr.shape}, Y {y_tr.shape}, "
          f"{meta_tr['concentration'].nunique()} distinct metabolite levels")



    # ── Preprocessing recipe (single fit; tune via grid search below) ──────────
    PP_KWARGS = dict(
        selected_ranges=[(600, 1000), (1880, 2530)], #(415, 1820), (2800, 3100)],#, (1880, 2530), (2590, 3100)],
        order=['range', 'ALS', 'SG', 'TCS', 'TRA', 'snv', 'msc', 'mc'],
        TCS=False, tcs_window=9, tcs_poly=2,
        TRA=True,  tra_window=5,
        SG=True,   sg_window=5, sg_poly=2,
        ALS=True,  lamb=1e7, p=0.05,
        snv=True,  msc=False, mc=True,
    )



    # Capture the training set's mean spectrum (post range/ALS/SG/snv, pre-mc) so
    # every prediction call below can center new/held-out data against this fixed
    # calibration baseline instead of re-centering on its own batch mean.
    X_pre_mc, wl = preprocess_raman(X_tr, wavelengths=wavelengths, meta=meta_tr,
                                    **{**PP_KWARGS, 'mc': False})
    MC_REF = X_pre_mc.mean(axis=0)
    X_proc = X_pre_mc - MC_REF
    X_clean, meta_clean, keep_mask, _ = remove_outliers(X_proc, meta=meta_tr, n_comp=4, alpha=0.99)
    y_clean = meta_clean['concentration'].values.astype(float)

    # ── Held-out validation block for RMSEP (offline points TRAIN_RANDOM_FRAC excluded) ──
    FlexR_held = FlexR_full[~FlexR_full["time"].isin(FlexR_df["time"])].reset_index(drop=True)
    if len(FlexR_held) > 0:
        X_val_raw, meta_val_raw = match_raman_to_Flex(
            X_exp, meta_exp, FlexR_held, match_window_min=MATCH_WINDOW_MIN)
        Xp_val, _ = preprocess_for_prediction(X_val_raw, meta_val_raw, wavelengths, PP_KWARGS, mc_ref=MC_REF)
        y_val = meta_val_raw['concentration'].values.astype(float)
        print(f"Held-out block (RMSEP): X {Xp_val.shape}, {meta_val_raw['concentration'].nunique()} distinct metabolite levels")
    else:
        Xp_val, y_val = None, None
        print("No held-out points available for RMSEP (TRAIN_RANDOM_FRAC covers all data).")

    # ── Optional PCA overview ──────────────────────────────────────────────────
    if meta_clean['concentration'].nunique() >= 2:
        Scores, Loadings, Ex_Var = NIPALS_PCA(
            X_clean, comp=3, wavelengths=wl, meta=meta_clean,
            Var_plt=False, Load_plt=False, Score_plt=False,
            StatsScore_plt=True, ScoreMatrix_plt=True)
        evaluate_clustering(Scores, meta_clean, n_comps=2)

    # ── PLS component selection + fit ──────────────────────────────────────────
    n_comps, r2_list, q2_list, rmsec_list, rmsecv_list, rmsep_list = pls_select_components(
        X_clean, y_clean, max_comp=10, cv_folds=2, plotting=False, X_val=Xp_val, y_val=y_val)
    print("\n--- PLS Component Selection ---")
    for i, nc in enumerate(n_comps):
        line = (f"  LV{nc:>2}:  R²={r2_list[i]:.4f}  Q²={q2_list[i]:.4f}  "
                f"RMSEC={rmsec_list[i]:.4f}  RMSECV={rmsecv_list[i]:.4f}")
        if rmsep_list is not None:
            line += f"  RMSEP={rmsep_list[i]:.4f}"
        print(line)

    N_COMP = 5
    W, T, P, C, X_mean, y_mean, R2, RMSE, SSX = NIPALS_PLS(
        X_clean, y_clean, n_comp=N_COMP, table=True)
    vip_scores = calculate_vip(W, SSX)
    print(f"\nTrained PLS ({METABOLITE_NAME}, LV={N_COMP}):  R²={R2:.4f}  RMSEC={RMSE:.4f} {METABOLITE_UNIT}")
    if Xp_val is not None:
        RMSEP, _ = compute_rmsep(Xp_val, y_val, W, P, C, X_mean, y_mean)
        print(f"Held-out RMSEP ({METABOLITE_NAME}, LV={N_COMP}):  RMSEP={RMSEP:.4f} {METABOLITE_UNIT}  (n_val={len(y_val)})")

    plot_pls_summary(W, wl, vip_scores, r2_list, q2_list, rmsec_list, rmsecv_list,
                     rmsep_list=rmsep_list,
                     selected_n_comp=N_COMP, meta=meta_clean,
                     unit=METABOLITE_UNIT, metabolite=METABOLITE_NAME, peaks = False)
    y_fit = pls_predict(X_clean, W, P, C, X_mean, y_mean)
    plot_pls_parity(y_clean, y_fit, unit=METABOLITE_UNIT, metabolite=METABOLITE_NAME)

    # ── PREDICT over time — reactor Raman (training channel) ─────────────────
    predR_df, _ = predict_timeseries(
        X_exp, meta_exp, wavelengths, PP_KWARGS,
        W, P, C, X_mean, y_mean, mc_ref=MC_REF,
        smooth_window=15, clip_min=PRED_MIN, clip_max=PRED_MAX)
    plot_metabolite_over_time(predR_df, FlexR_df,
                              exposure=SELECTED_EXPOSURE, channel=SELECTED_CHANNEL,
                              show_smooth=True, unit=METABOLITE_UNIT, metabolite=METABOLITE_NAME,
                              metabolite_df_full=FlexR_full)
    print(f"Reactor prediction: {len(predR_df)} scans "
          f"({predR_df['time'].min()} → {predR_df['time'].max()})")

    # ── PREDICT over time — permeate Raman (same model, different signal) ────
    predP_df, _ = predict_timeseries(
        X_exp_P, meta_exp_P, wavelengths, PP_KWARGS,
        W, P, C, X_mean, y_mean, mc_ref=MC_REF,
        smooth_window=15, clip_min=PRED_MIN, clip_max=PRED_MAX)
    plot_metabolite_over_time(predP_df, FlexP_df,
                              exposure=SELECTED_EXPOSURE_P, channel=SELECTED_CHANNEL_P,
                              show_smooth=True, unit=METABOLITE_UNIT, metabolite=METABOLITE_NAME,
                              metabolite_df_full=FlexP_full,
                              title=f'{METABOLITE_NAME} — reactor model applied to permeate Raman '
                                    f'({SELECTED_CHANNEL_P}, {SELECTED_EXPOSURE_P} ms)')
    print(f"Permeate prediction: {len(predP_df)} scans "
          f"({predP_df['time'].min()} → {predP_df['time'].max()})")
#endregion
# ═══════════════════════════════════════════════════════════════════════════════







#%% GRID SEARCH  (set run_gs=True to optimise preprocessing for glucose PLS)
#region GRID SEARCH
if __name__ == "__main__":
    run_gs        = False
    RUN_PCA       = False
    RUN_PLS       = True
    SAVE_CSV      = True
    PLS_CRITERION = 'RMSECV'           # 'Q2' (↑), 'RMSECV' (↓), 'RMSEP' (↓), or 'vip_peaks_mean' (↑)
    VIP_PEAKS     = [855]  # wavenumbers scored; subset e.g. [1060, 1125]
    PCA_CRITERION = 'silhouette'
    PLS_MAX_COMP  = 5
    CV_FOLDS      = 2
    PCA_N_COMP    = 3
    N_JOBS        = -1

    if run_gs:
        # Exposures (ms) and match-window sizes (±min) are part of the param sweep
        GS_EXPOSURES     = [300, 500, 700, 900]
        GS_MATCH_WINDOWS = [30, 60.0, 90.0]

        Flex_df   = FlexR_df
        Flex_held = FlexR_full[~FlexR_full["time"].isin(Flex_df["time"])].reset_index(drop=True)

        shared = {
            'SG':      [(True,  [5, 9, 11, 15, 21], [2, 3]), (False, [None], [None])],
            'lambdas': [1e7, 1e8, 1e9],
            'ps':      [0.1, 0.001, 0.005, 0.01, 0.05], 
            'ranges':  [[(600, 1000), (1880, 2530)], (600, 1800), (600, 1000)]
        }
        scenarios = [
            {'orders': [['range', 'ALS', 'SG', 'snv', 'msc', 'mc'],
                        ['range', 'SG', 'snv', 'msc', 'mc']],
             'TCS': [(False, [None], [None])],
             'TRA': [(True, [3,5,7]), (False, [None])]}
        ]

        # ── Phase 1: precompute ALS caches and meta for every valid (exp, win) combo ──
        print("Precomputing ALS caches for all exposure/window combos...")
        als_cache     = {}   # key: (gs_exp, gs_win, str(r), lam, p_val)
        als_val_cache = {}   # same key, built from Flex_held instead of Flex_df — feeds RMSEP
        meta_cache     = {}   # key: (gs_exp, gs_win)
        val_meta_cache = {}   # key: (gs_exp, gs_win) -> meta for held-out scans (None if unavailable)
        valid_combos = []
        for gs_exp, gs_win in iproduct(GS_EXPOSURES, GS_MATCH_WINDOWS):
            try:
                X_gs_exp, meta_gs_exp = select_exposure_channel(
                    X_long, meta_long, exposure=gs_exp, channel=SELECTED_CHANNEL)
                X_gs, meta_gs = match_raman_to_Flex(
                    X_gs_exp, meta_gs_exp, Flex_df, match_window_min=gs_win)
                meta_gs = meta_gs[['concentration', 'metabolite', 'time']].copy()
            except (ValueError, KeyError) as e:
                print(f"  Skipped exp={gs_exp}ms win=±{gs_win:.0f}min: {e}"); continue
            if X_gs.shape[0] < 10:
                print(f"  Skipped exp={gs_exp}ms win=±{gs_win:.0f}min: only {X_gs.shape[0]} scans"); continue
            meta_cache[(gs_exp, gs_win)] = meta_gs

            X_val_gs = meta_val_gs = None
            if len(Flex_held) > 0:
                try:
                    X_val_gs, meta_val_gs = match_raman_to_Flex(
                        X_gs_exp, meta_gs_exp, Flex_held, match_window_min=gs_win)
                    meta_val_gs = meta_val_gs[['concentration', 'metabolite', 'time']].copy()
                except (ValueError, KeyError):
                    X_val_gs = meta_val_gs = None
            val_meta_cache[(gs_exp, gs_win)] = meta_val_gs

            for r, lam, p_val in iproduct(shared['ranges'], shared['lambdas'], shared['ps']):
                key = (gs_exp, gs_win, str(r), lam, p_val)
                try:
                    X_als, wl_als = preprocess_raman(
                        X_gs, wavelengths=wavelengths.copy(), selected_ranges=r,
                        order=['range', 'ALS'], ALS=True, lamb=lam, p=p_val,
                        SG=False, snv=False, msc=False, mc=False)
                    als_cache[key] = (X_als, wl_als)
                except Exception:
                    pass
                if X_val_gs is not None:
                    try:
                        X_val_als, wl_val_als = preprocess_raman(
                            X_val_gs, wavelengths=wavelengths.copy(), selected_ranges=r,
                            order=['range', 'ALS'], ALS=True, lamb=lam, p=p_val,
                            SG=False, snv=False, msc=False, mc=False)
                        als_val_cache[key] = (X_val_als, wl_val_als)
                    except Exception:
                        pass
            valid_combos.append((gs_exp, gs_win))
        print(f"ALS cache: {len(als_cache)} entries across {len(valid_combos)} valid combos\n")

        # ── Phase 2: build one flat param_list with (exp, win) baked in ──────────
        param_list = []
        for gs_exp, gs_win in valid_combos:
            for scenario in scenarios:
                for order in scenario['orders']:
                    for r in shared['ranges']: 
                        for lam in shared['lambdas']:
                            for p_val in shared['ps']:
                                for tcs_tog, tcs_wins, tcs_polys in scenario['TCS']:
                                    for tw, tp in iproduct(tcs_wins, tcs_polys):
                                        for tra_tog, tra_wins in scenario['TRA']:
                                            for rw in tra_wins:
                                                for sg_tog, sg_wins, sg_polys in shared['SG']:
                                                    for sw, sp in iproduct(sg_wins, sg_polys):
                                                        param_list.append(
                                                            (gs_exp, gs_win,
                                                             order, r, lam, p_val,
                                                             tcs_tog, tw, tp,
                                                             tra_tog, rw,
                                                             sg_tog, sw, sp))

        print(f"Running {len(param_list)} total combinations in one sweep (N_JOBS={N_JOBS})...")

        # ── Phase 3: single parallel sweep ───────────────────────────────────────
        raw = []
        n_total = len(param_list)
        MA_WINDOW = 100
        tick_times = deque(maxlen=MA_WINDOW + 1)
        tick_times.append(_time.monotonic())
        pbar = tqdm(total=n_total, leave=True,
                    bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} '
                               '[{elapsed} Elapsed {postfix}]')
        pbar.set_postfix_str("? it/s")
        try:
            for result in Parallel(n_jobs=N_JOBS, return_as='generator_unordered')(
                delayed(_gs_worker)(p, als_cache, meta_cache, RUN_PCA, RUN_PLS,
                                    PCA_N_COMP, PLS_MAX_COMP, CV_FOLDS,
                                    vip_peaks=VIP_PEAKS,
                                    als_val_cache=als_val_cache, val_meta_cache=val_meta_cache)
                for p in param_list
            ):
                if result is not None:
                    raw.append(result)
                    if 'Q2' in result:
                        pbar.set_description(
                            f"exp={result['exposure']}ms Q2={result['Q2']:.3f} "
                            f"RMSECV={result['RMSECV']:.3f}")

                tick_times.append(_time.monotonic())
                n_done = pbar.n + 1
                if len(tick_times) >= 2:
                    span = tick_times[-1] - tick_times[0]
                    n_ticks = len(tick_times) - 1
                    rate = n_ticks / span if span > 0 else 0.0
                    remaining_s = (n_total - n_done) / rate if rate > 0 else float('inf')
                    eta_str = (str(_dt.timedelta(seconds=int(remaining_s)))
                               if rate > 0 else "?")
                    pbar.set_postfix_str(f"{eta_str} Remaining - {rate:.2f} it/s")
                                         

                pbar.update(1)
        finally:
            pbar.close()

        results_df = pd.DataFrame(raw)
        print(f"\nSuccessful: {len(results_df)} / {len(param_list)}")
        if SAVE_CSV and not results_df.empty:
            fname = f"GridSearch_{METABOLITE}_{_time.strftime('%Y-%m-%d_%H-%M-%S')}.csv"
            results_df.to_csv(fname, index=False)
            print(f"Saved → {fname}")

        if RUN_PLS and 'Q2' in results_df.columns:
            print(f"\n--- TOP 10 by {PLS_CRITERION} ---")
            print(results_df.sort_values(
                PLS_CRITERION, ascending=(PLS_CRITERION in ('RMSECV', 'RMSEP'))).head(10).to_string(index=False))
        if RUN_PCA and 'silhouette' in results_df.columns:
            print(f"\n--- TOP 10 by {PCA_CRITERION} ---")
            print(results_df.sort_values(
                PCA_CRITERION, ascending=(PCA_CRITERION == 'davies_bouldin')).head(10).to_string(index=False))

        def _row_to_kwargs(row):
            def _i(v, d): return int(v) if pd.notna(v) else d
            return dict(
                selected_ranges=_ast.literal_eval(row['Range']),
                order=row['Order'].split(' > '),
                TCS=bool(row['TCS']), tcs_window=_i(row['TCS_win'], 5), tcs_poly=_i(row['TCS_poly'], 2),
                TRA=bool(row['TRA']), tra_window=_i(row['TRA_win'], 3),
                SG=bool(row['SG']),   sg_window=_i(row['SG_win'], 9),   sg_poly=_i(row['SG_poly'], 3),
                ALS=True, lamb=float(row['lambda']), p=float(row['p']),
                snv=True, msc=False, mc=True,
            )

        def _best(df, criterion):
            return df.sort_values(
                criterion, ascending=(criterion in ('RMSECV', 'RMSEP', 'davies_bouldin'))).iloc[0]

        # ── Final PLS with the best recipe, then predict metabolite over time ─────
        if RUN_PLS and not results_df.empty and 'Q2' in results_df.columns:
            best = _best(results_df, PLS_CRITERION)
            print(f"\n=== FINAL PLS — Best by {PLS_CRITERION} ===\n{best.to_string()}")
            best_kwargs = _row_to_kwargs(best)
            best_exp = int(best['exposure'])
            best_win = float(best['match_window_min'])
            print(f"Best exposure: {best_exp} ms  |  Best match window: ±{best_win:.0f} min")

            X_best_exp, meta_best_exp = select_exposure_channel(
                X_long, meta_long, exposure=best_exp, channel=SELECTED_CHANNEL)
            X_best, meta_best = match_raman_to_Flex(
                X_best_exp, meta_best_exp, Flex_df, match_window_min=best_win)
            meta_best = meta_best[['concentration', 'metabolite', 'time']].copy()

            # See MC_REF above: capture the pre-mc mean spectrum for this recipe so
            # held-out/prediction data is centered against it, not its own batch mean.
            Xb_pre_mc, wlb = preprocess_raman(X_best, wavelengths=wavelengths, meta=meta_best,
                                              **{**best_kwargs, 'mc': False})
            MC_REF_B = Xb_pre_mc.mean(axis=0)
            Xb = Xb_pre_mc - MC_REF_B
            Xbc, metabc, _, _ = remove_outliers(Xb, meta=meta_best, n_comp=4, alpha=0.99)
            ybc = metabc['concentration'].values.astype(float)

            # Held-out validation block for the best (exposure, window) combo → RMSEP
            Xp_val_b = y_val_b = None
            if len(Flex_held) > 0:
                try:
                    X_val_best, meta_val_best = match_raman_to_Flex(
                        X_best_exp, meta_best_exp, Flex_held, match_window_min=best_win)
                    Xp_val_b, _ = preprocess_for_prediction(X_val_best, meta_val_best, wavelengths, best_kwargs,
                                                            mc_ref=MC_REF_B)
                    y_val_b = meta_val_best['concentration'].values.astype(float)
                except (ValueError, KeyError):
                    Xp_val_b = y_val_b = None

            _, r2b, q2b, rcb, rcvb, rpb = pls_select_components(
                Xbc, ybc, max_comp=10, cv_folds=CV_FOLDS, plotting=False, X_val=Xp_val_b, y_val=y_val_b)
            ncb = int(best['n_comp']) if pd.notna(best.get('n_comp', np.nan)) else 3
            Wb, _, Pb, Cb, Xmb, ymb, R2b, RMSEb, SSXb = NIPALS_PLS(Xbc, ybc, n_comp=ncb, table=True)
            vipb = calculate_vip(Wb, SSXb)
            if Xp_val_b is not None:
                RMSEPb, _ = compute_rmsep(Xp_val_b, y_val_b, Wb, Pb, Cb, Xmb, ymb)
                print(f"Held-out RMSEP (best recipe, LV={ncb}): {RMSEPb:.4f} {METABOLITE_UNIT}  (n_val={len(y_val_b)})")
            plot_pls_summary(Wb, wlb, vipb, r2b, q2b, rcb, rcvb, rmsep_list=rpb,
                             selected_n_comp=ncb, meta=metabc,
                             unit=METABOLITE_UNIT, metabolite=METABOLITE_NAME)
            plot_pls_parity(ybc, pls_predict(Xbc, Wb, Pb, Cb, Xmb, ymb),
                            unit=METABOLITE_UNIT, metabolite=METABOLITE_NAME)

            pred_b, _ = predict_timeseries(
                X_best_exp, meta_best_exp, wavelengths, best_kwargs,
                Wb, Pb, Cb, Xmb, ymb, mc_ref=MC_REF_B, smooth_window=15,
                clip_min=PRED_MIN, clip_max=PRED_MAX)
            plot_metabolite_over_time(pred_b, FlexR_df,
                                   exposure=best_exp, channel=SELECTED_CHANNEL,
                                   show_smooth=True, unit=METABOLITE_UNIT, metabolite=METABOLITE_NAME,
                                   metabolite_df_full=FlexR_full,
                                   title=f'{METABOLITE_NAME} over time — best grid-search recipe '
                                         f'({SELECTED_CHANNEL}, {best_exp} ms, ±{best_win:.0f} min window)')
#endregion
# ═══════════════════════════════════════════════════════════════════════════════
#%% NEW RUN — apply trained model to incoming data (different Mongo schema)
# New docs are one-per-channel-per-scan (not multi-exposure-per-doc like above):
#   run_id, utc_time, source_timestamp, server_timestamp, channel (int),
#   spectra (array), exposure (int), accumulations, saturated, saturation_streak.
# Offline metabolite measurements for this run live in NEW_RUN_EXCEL — the
# predicted trajectory from the model trained earlier in this script is plotted
# against those real reactor/permeate points below, with RMSEP.
#region New Run Loader
NEW_COL_NAME = "BR-20260817-L-CHO-Raman"        # ← new run's MongoDB collection
NEW_RUN_ID   = "BR-20260817-L-CHO"        # ← run_id to pull, e.g. "BR-20260817-L-CHO"

# Inoculation time for this run — must match runStart in BR-20260817-Pres-Rev1.py
# so Raman's "Days Since Inoculation" axis lines up with Pressure/Permeate plots
# and the offline sample sheet, even though Raman came online later in the run.
NEW_RUN_START = pd.to_datetime("2026-08-26T17:00:00")  # Start of the run in UTC (+ 5 hr)

# Offline metabolite workbook for the NEW run (BR-20260817). Same column layout
# as ExcelSheet above (Reactor: A + AO:AZ, Permeate: A + H:S) so METABOLITE_R_COLS
# / METABOLITE_P_COLS are reused as-is.
NEW_RUN_EXCEL = os.path.join(RUN_ROOT, "BR-20260817-Offline.xlsx")

# Channel numbers in the NEW collection are not guaranteed to line up with the
# raman1/raman2/raman3 convention used above — confirm against the new schema
# before trusting predictions.
NEW_REACTOR_CHANNEL   = 3                 # ← channel number = reactor probe (swept exposure, trained model)
NEW_REACTOR_EXPOSURE  = SELECTED_EXPOSURE   # ms; must match a value actually present on that channel
NEW_PERMEATE_CHANNEL  = 1                 # ← channel number = permeate probe
NEW_PERMEATE_EXPOSURE = SELECTED_EXPOSURE_P # ms; None to skip filtering (fixed-exposure channel)

def load_raman_mongodb_new(run_id, uri=MONGO_URI, db_name=DB_NAME, col_name=NEW_COL_NAME):
    """Load the new one-doc-per-channel-per-scan Raman format.

    Returns (X, meta) already in long format (one row per scan) with meta
    columns 'time', 'channel' (int), 'exposure' — pair with
    select_channel_exposure_new() below, then feed straight into
    predict_timeseries() using the model trained earlier in this script.
    Docs flagged saturated=True are dropped.
    """
    try:
        client = MongoClient(uri, serverSelectionTimeoutMS=5000)
        client.server_info()
    except Exception as e:
        raise ConnectionError(f"Cannot connect to MongoDB at {uri}: {e}")
    col    = client[db_name][col_name]
    cursor = col.find({"run_id": run_id, "saturated": {"$ne": True}}, {"_id": 0})
    rows, spectra = [], []
    for doc in cursor:
        ch, spec = doc.get("channel"), doc.get("spectra")
        if ch is None or not spec:
            continue
        spectra.append(np.asarray(spec, dtype=float))
        rows.append({
            "time":     doc.get("utc_time"),
            "channel":  ch,
            "exposure": doc.get("exposure"),
        })
    client.close()
    if not rows:
        raise ValueError(f"No matching docs for run_id={run_id!r} in {db_name}.{col_name}")
    meta = pd.DataFrame(rows)
    meta["time"] = pd.to_datetime(meta["time"], errors="coerce", utc=True).dt.tz_localize(None)
    X = np.vstack(spectra)
    order = np.argsort(meta["time"].values)
    X, meta = X[order], meta.iloc[order].reset_index(drop=True)
    print(f"Loaded {len(meta)} new-format docs | run_id={run_id} | "
          f"channels: {sorted(meta['channel'].dropna().unique())} | "
          f"exposures: {sorted(meta['exposure'].dropna().unique())}")
    return X, meta

def select_channel_exposure_new(X, meta, channel, exposure=None):
    """Filter the new-format long X/meta down to one channel (+ optional exposure)."""
    meta = meta.reset_index(drop=True)
    keep = meta["channel"].eq(channel).values
    if exposure is not None:
        keep &= meta["exposure"].eq(exposure).values
    Xc, mc = X[keep], meta.loc[keep].reset_index(drop=True)
    if Xc.shape[0] == 0:
        raise ValueError(f"No spectra for channel={channel}, exposure={exposure}")
    mc["time"] = pd.to_datetime(mc["time"], errors="coerce")
    mc = mc.sort_values("time")
    order = mc.index.values
    Xc, mc = Xc[order], mc.reset_index(drop=True)
    print(f"Selected channel={channel}, exposure={exposure}: {Xc.shape[0]} scans")
    return Xc, mc

#endregion
# ─────────────────────────────────────────────────────────────────────────────
#%% NEW RUN — run the block
#region New Run Main
if __name__ == "__main__":
    APPLY_TO_NEW_RUN = True   # set False to skip testing the model on new data

    if APPLY_TO_NEW_RUN:
        X_new_long, meta_new_long = load_raman_mongodb_new(NEW_RUN_ID)
        if X_new_long.shape[1] != len(wavelengths):
            raise ValueError(
                f"New-run spectra have {X_new_long.shape[1]} points but the trained model "
                f"expects {len(wavelengths)} (from the old-format run's wavelength axis). "
                "Check that both datasets use the same spectrometer binning.")

        # TRA=25 applies ONLY to the new run's prediction preprocessing, not to
        # training/PP_KWARGS above — predict_timeseries forces tra_column=None
        # regardless, so this rolls a plain 25-scan mean over each new-run
        # trajectory before mc/snv.
        NEW_RUN_PP_KWARGS = {**PP_KWARGS, 'TRA': True, 'tra_window': 25}

        # ── Real offline metabolite data for the new run (BR-20260817) ──────────
        # Same column layout as ExcelSheet: Reactor A + AO:AZ, Permeate A + H:S.
        FlexR_new_raw = read_excel_live(NEW_RUN_EXCEL, sheet_name="Reactor - Sample Data",
                                      usecols=f"A,{METABOLITE_R_COLS[METABOLITE]}", skiprows=1)
        FlexR_new_raw.columns = ["time", "metabolite"]
        FlexR_new_raw = FlexR_new_raw.dropna(subset=["metabolite"]).reset_index(drop=True)
        FlexR_new = load_offline_data(entries=FlexR_new_raw)

        FlexP_new_raw = read_excel_live(NEW_RUN_EXCEL, sheet_name="Permeate - Sample Data",
                                      usecols=f"A,{METABOLITE_P_COLS[METABOLITE]}", skiprows=1)
        FlexP_new_raw.columns = ["time", "metabolite"]
        FlexP_new_raw = FlexP_new_raw.dropna(subset=["metabolite"]).reset_index(drop=True)
        FlexP_new = load_offline_data(entries=FlexP_new_raw)

        # ── Reactor-side channel/exposure ────────────────────────────────────
        X_new_exp, meta_new_exp = select_channel_exposure_new(
            X_new_long, meta_new_long, channel=NEW_REACTOR_CHANNEL, exposure=NEW_REACTOR_EXPOSURE)
        pred_new_df, _ = predict_timeseries(
            X_new_exp, meta_new_exp, wavelengths, NEW_RUN_PP_KWARGS,
            W, P, C, X_mean, y_mean, mc_ref=MC_REF,
            smooth_window=15, clip_min=PRED_MIN, clip_max=PRED_MAX)
        plot_metabolite_over_time(pred_new_df, FlexR_new,
                                  exposure=NEW_REACTOR_EXPOSURE, channel=NEW_REACTOR_CHANNEL,
                                  show_smooth=True, unit=METABOLITE_UNIT, metabolite=METABOLITE_NAME,
                                  run_start=NEW_RUN_START,
                                  title=f'{METABOLITE_NAME} — new run ({NEW_RUN_ID}) reactor Raman '
                                        f'(channel {NEW_REACTOR_CHANNEL}, {NEW_REACTOR_EXPOSURE} ms)')
        print(f"New-run reactor prediction: {len(pred_new_df)} scans "
              f"({pred_new_df['time'].min()} → {pred_new_df['time'].max()})")

        # RMSEP against these real offline points (time-matched to the reactor scans)
        if len(FlexR_new) > 0:
            X_valR_new, meta_valR_new = match_raman_to_Flex(
                X_new_exp, meta_new_exp, FlexR_new, match_window_min=MATCH_WINDOW_MIN)
            Xp_valR_new, _ = preprocess_for_prediction(
                X_valR_new, meta_valR_new, wavelengths, NEW_RUN_PP_KWARGS, mc_ref=MC_REF)
            y_valR_new = meta_valR_new['concentration'].values.astype(float)
            RMSEP_R_new, _ = compute_rmsep(Xp_valR_new, y_valR_new, W, P, C, X_mean, y_mean)
            print(f"New-run reactor RMSEP ({METABOLITE_NAME}): {RMSEP_R_new:.4f} {METABOLITE_UNIT} "
                  f"(n={len(y_valR_new)})")

        # ── Permeate-side channel/exposure (same model, different signal) ───
        X_new_exp_P, meta_new_exp_P = select_channel_exposure_new(
            X_new_long, meta_new_long, channel=NEW_PERMEATE_CHANNEL, exposure=NEW_PERMEATE_EXPOSURE)
        pred_new_df_P, _ = predict_timeseries(
            X_new_exp_P, meta_new_exp_P, wavelengths, NEW_RUN_PP_KWARGS,
            W, P, C, X_mean, y_mean, mc_ref=MC_REF,
            smooth_window=15, clip_min=PRED_MIN, clip_max=PRED_MAX)
        plot_metabolite_over_time(pred_new_df_P, FlexP_new,
                                  exposure=NEW_PERMEATE_EXPOSURE, channel=NEW_PERMEATE_CHANNEL,
                                  show_smooth=True, unit=METABOLITE_UNIT, metabolite=METABOLITE_NAME,
                                  run_start=NEW_RUN_START,
                                  title=f'{METABOLITE_NAME} — reactor model applied to new-run ({NEW_RUN_ID}) '
                                        f'permeate Raman (channel {NEW_PERMEATE_CHANNEL}, {NEW_PERMEATE_EXPOSURE} ms)')
        print(f"New-run permeate prediction: {len(pred_new_df_P)} scans "
              f"({pred_new_df_P['time'].min()} → {pred_new_df_P['time'].max()})")

        # RMSEP against these real offline points (time-matched to the permeate scans)
        if len(FlexP_new) > 0:
            X_valP_new, meta_valP_new = match_raman_to_Flex(
                X_new_exp_P, meta_new_exp_P, FlexP_new, match_window_min=MATCH_WINDOW_MIN)
            Xp_valP_new, _ = preprocess_for_prediction(
                X_valP_new, meta_valP_new, wavelengths, NEW_RUN_PP_KWARGS, mc_ref=MC_REF)
            y_valP_new = meta_valP_new['concentration'].values.astype(float)
            RMSEP_P_new, _ = compute_rmsep(Xp_valP_new, y_valP_new, W, P, C, X_mean, y_mean)
            print(f"New-run permeate RMSEP ({METABOLITE_NAME}): {RMSEP_P_new:.4f} {METABOLITE_UNIT} "
                  f"(n={len(y_valP_new)})")
#endregion

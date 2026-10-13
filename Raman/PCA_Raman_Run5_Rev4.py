# Landon Steenbakkers
# 2026-05-18
# Raman PCA pipeline — MongoDB multi-exposure dataset (Rev3)

# region Imports & Config
#%% Imports & Config
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.patches import Ellipse
from matplotlib.lines import Line2D
from scipy.stats import f
from scipy.signal import savgol_filter
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from pybaselines.whittaker import asls
from pymongo import MongoClient

FIGS      = (12, 8)
FIGSQ     = (6, 6)
MONGO_URI = "mongodb://localhost:27017"
DB_NAME   = "Reactor-Runs"
COL_NAME  = "BR-20260511-Raman"

RAMAN3_EXPOSURES = [200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100]
# endregion

# region Helpers
# ─── Helpers ──────────────────────────────────────────────────────────────────
def _ensure_array(arr):
    return np.asarray(arr, dtype=float) if arr is not None else None

def _get_group_colors(labels):
    def _sort_key(v):
        if isinstance(v, (int, float)):
            return float(v)
        try:                          # handles "5.0–10.0 h" style time-bin labels
            return float(str(v).split("–")[0].strip().split()[0])
        except (ValueError, AttributeError):
            return float("inf")
    unique = sorted(set(labels), key=_sort_key)
    return unique, plt.cm.cool(np.linspace(0, 1, len(unique)))

def _draw_t2_ellipse(ax, sx, sy, vx, vy, n, A, alpha, color, lw, label):
    T2_lim = (A * (n - 1) / (n - A)) * f.ppf(alpha, A, n - A)
    mean   = [sx.mean(), sy.mean()]
    w, h   = 2 * np.sqrt(vx * T2_lim), 2 * np.sqrt(vy * T2_lim)
    ell    = Ellipse(xy=mean, width=w, height=h, angle=0,
                     edgecolor=color, facecolor='none', lw=lw,
                     linestyle='--', label=label)
    ax.add_patch(ell)
    return ell, mean, h
# endregion

# region MongoDB
# ─── MongoDB ──────────────────────────────────────────────────────────────────
def load_raman_mongodb(raman3_exposures, uri=MONGO_URI, db_name=DB_NAME, col_name=COL_NAME):
    """Load Raman documents whose exposure3 is in raman3_exposures."""
    try:
        client = MongoClient(uri, serverSelectionTimeoutMS=5000)
        client.server_info()
    except Exception as e:
        raise ConnectionError(f"Cannot connect to MongoDB at {uri}: {e}")
    col     = client[db_name][col_name]
    cursor  = col.find({"exposure3": {"$in": list(raman3_exposures)}}, {"_id": 0})
    records = [{
        "time":      doc.get("time"),
        "exposure1": doc.get("exposure1"),
        "spectra1":  doc.get("spectra1"),
        "raman1":    np.asarray(doc.get("raman1", []), dtype=float),
        "exposure2": doc.get("exposure2"),
        "spectra2":  doc.get("spectra2"),
        "raman2":    np.asarray(doc.get("raman2", []), dtype=float),
        "exposure3": doc.get("exposure3"),
        "spectra3":  doc.get("spectra3"),
        "raman3":    np.asarray(doc.get("raman3", []), dtype=float),
    } for doc in cursor]
    client.close()
    df = pd.DataFrame(records).sort_values("time").reset_index(drop=True)
    print(f"Loaded {len(df)} documents | exposure3 values: {sorted(df['exposure3'].unique())}")
    return df

def filter_by_exposure(df, include_exposures=None, exclude_exposures=None):
    """Filter DataFrame rows by exposure3 value."""
    if include_exposures is not None:
        df = df[df["exposure3"].isin(set(include_exposures))]
    if exclude_exposures is not None:
        df = df[~df["exposure3"].isin(set(exclude_exposures))]
    return df.reset_index(drop=True)
# endregion

# region Averaging & Long Format
# ─── Averaging & Long Format ──────────────────────────────────────────────────
def average_spectra(df, n_avg, channels=("raman1", "raman2", "raman3"), group_col="exposure3"):
    """Block-average spectra within each exposure group.

    n_avg accepts three forms:
      int              → same window for every channel and every exposure group
      {ch: int}        → per-channel window, uniform across all exposure groups
      {ch: int|dict}   → per-channel; raman3 may carry a nested dict keyed by
                         exposure value for per-exposure windows:
                           {'raman1': 1, 'raman2': 1,
                            'raman3': {200: 10, 500: 5, 1100: 1}}
                         Exposure values absent from the inner dict default to 1.

    Within each exposure group the stride equals min(resolved windows for that
    group), so the channel/exposure with the smallest window sets time resolution.
    Channels with larger windows use a sliding average from each stride position.
    """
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
                sl      = grp.iloc[start : min(start + ch_n[ch], n)]
                row[ch] = np.vstack(sl[ch].values).mean(axis=0)
                for prefix in ("exposure", "spectra"):
                    col = ch.replace("raman", prefix)
                    if col in sl.columns:
                        row[col] = sl[col].iloc[0]
            rows.append(row)

    out   = pd.DataFrame(rows).reset_index(drop=True)
    parts = []
    for ch in channels:
        v = n_avg_map[ch]
        parts.append(f"{ch}={v}" if not isinstance(v, dict) else f"{ch}=<per-exposure>")
    print(f"Averaging [{', '.join(parts)}]: {len(df)} → {len(out)} rows")
    return out

def make_long_spectra(df_avg, channels=("raman1", "raman2", "raman3"),
                      raman3_exposures=None, include_raman12=True):
    """Convert wide averaged DataFrame to long format (one row per channel per time point)."""
    rows, spectra = [], []
    for _, r in df_avg.iterrows():
        for ch in channels:
            if ch not in df_avg.columns:
                continue
            if ch in ("raman1", "raman2") and not include_raman12:
                continue
            if ch == "raman3" and raman3_exposures is not None and r["exposure3"] not in raman3_exposures:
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
# endregion

# region Preprocessing
# ─── Preprocessing ────────────────────────────────────────────────────────────
def _preprocess_per_group(X, global_kw, meta, channel_col, exposure_col,
                           channel_params, exposure_params):
    """Split X by channel/exposure overrides, preprocess each group, reassemble."""
    if len(meta) != len(X):
        raise ValueError(f"meta length ({len(meta)}) must match X rows ({len(X)})")
    if channel_params and channel_col not in meta.columns:
        raise ValueError(f"channel_params requires '{channel_col}' in meta.columns")
    if exposure_params and exposure_col not in meta.columns:
        raise ValueError(f"exposure_params requires '{exposure_col}' in meta.columns")

    meta = meta.reset_index(drop=True)
    n    = X.shape[0]

    # Resolve effective kwargs and applied overrides for each row.
    # exposure_params layers on top of channel_params for rows matching both.
    eff_kw, eff_ovr = [], []
    for i in range(n):
        kw, ovr = dict(global_kw), {}
        if channel_params and channel_col in meta.columns:
            ch = meta.iloc[i][channel_col]
            if ch in channel_params:
                ovr.update(channel_params[ch])
        if exposure_params and exposure_col in meta.columns:
            exp = meta.iloc[i][exposure_col]
            if exp in exposure_params:
                ovr.update(exposure_params[exp])
        kw.update(ovr)
        eff_kw.append(kw)
        eff_ovr.append(ovr)

    # Group rows that share identical effective kwargs into batches
    groups: dict = {}
    for i, kw in enumerate(eff_kw):
        key = tuple(sorted((k, repr(v)) for k, v in kw.items()))
        if key not in groups:
            groups[key] = (kw, [])
        groups[key][1].append(i)

    X_out, wl_out = np.empty_like(X, dtype=float), None

    for _key, (kw, indices) in groups.items():
        idx      = np.array(indices)
        meta_grp = meta.iloc[idx].reset_index(drop=True)
        X_proc, wl_proc = preprocess_raman(
            X[idx], meta=meta_grp if kw.get('TCS') else None, **kw
        )
        if wl_out is None:
            wl_out = wl_proc
        elif wl_proc is not None and wl_out is not None and len(wl_proc) != len(wl_out):
            raise ValueError(
                f"Inconsistent wavelength lengths across groups "
                f"({len(wl_proc)} vs {len(wl_out)}). "
                "All groups must use the same selected_ranges."
            )
        X_out[idx] = X_proc

        ovr      = eff_ovr[indices[0]]
        ch_vals  = (meta.iloc[idx][channel_col].unique().tolist()
                    if channel_col in meta.columns else [])
        exp_vals = (meta.iloc[idx][exposure_col].unique().tolist()
                    if exposure_col in meta.columns else [])
        ovr_str  = (f"overrides={list(ovr)}" if ovr else "global params")
        print(f"  Per-group [{channel_col}={ch_vals}, {exposure_col}={exp_vals}]"
              f" {ovr_str}: {len(idx)} rows")

    return X_out, wl_out


def preprocess_raman(X, wavelengths=None, selected_range=None, selected_ranges=None,
                     OrderOfOps=None, SG=True, window_length=11, polyorder=2,
                     snv=True, ALS=False, lamb=1e9, p=0.01, mean_center=True,
                     msc=False, msc_reference=None, msc_use_mean=True,
                     ref_subtract=False, ref_subtract_method='mean', blank_spectrum=None,
                     TCS=False, meta=None, temp_window=5, temp_polyorder=2, column='exposure3',
                     channel_col='channel', exposure_col='exposure3',
                     channel_params=None, exposure_params=None):
    """Apply a configurable sequence of spectral preprocessing steps.

    Per-group overrides
    -------------------
    channel_params : dict[str, dict] or None
        Override any preprocessing parameter for a specific channel.  Example::

            channel_params={
                'raman1': {'lamb': 1e9, 'p': 0.01},
                'raman3': {'ALS': False, 'SG': False},
            }

        Requires meta to contain channel_col ('channel' by default).
    exposure_params : dict[int|float, dict] or None
        Override any preprocessing parameter for a specific exposure value.  Example::

            exposure_params={200: {'lamb': 1e8, 'p': 0.001}, 1100: {'SG': False}}

        Requires meta to contain exposure_col ('exposure3' by default).
        When a row matches both a channel_params key and an exposure_params key,
        exposure_params is applied on top (takes precedence).
    channel_col : str
        Column in meta used for channel grouping.  Default 'channel'.
    exposure_col : str
        Column in meta used for exposure grouping.  Default 'exposure3'.
    meta : DataFrame or None
        Row-aligned metadata.  Required for TCS and per-group preprocessing.
    """
    if channel_params is not None or exposure_params is not None:
        if meta is None:
            raise ValueError(
                "meta is required when channel_params or exposure_params is set"
            )
        global_kw = dict(
            wavelengths=wavelengths, selected_range=selected_range,
            selected_ranges=selected_ranges, OrderOfOps=OrderOfOps,
            SG=SG, window_length=window_length, polyorder=polyorder,
            snv=snv, ALS=ALS, lamb=lamb, p=p, mean_center=mean_center,
            msc=msc, msc_reference=msc_reference, msc_use_mean=msc_use_mean,
            ref_subtract=ref_subtract, ref_subtract_method=ref_subtract_method,
            blank_spectrum=blank_spectrum, TCS=TCS,
            temp_window=temp_window, temp_polyorder=temp_polyorder, column=column,
        )
        return _preprocess_per_group(
            X, global_kw, meta, channel_col, exposure_col,
            channel_params or {}, exposure_params or {}
        )

    OrderOfOps = OrderOfOps or ['ALS', 'TCS', 'SG', 'range', 'snv', 'mc']
    X_proc  = X.astype(float).copy()
    blank   = _ensure_array(blank_spectrum)
    msc_ref = _ensure_array(msc_reference)

    def _bc(s): return s - asls(s, lam=lamb, p=p, max_iter=50)[0]

    def do_ALS():
        nonlocal X_proc, blank, msc_ref
        X_proc  = np.array([_bc(r) for r in X_proc])
        blank   = _bc(blank)   if blank   is not None else None
        msc_ref = _bc(msc_ref) if msc_ref is not None else None

    def do_TCS():
        nonlocal X_proc
        if meta is None: raise ValueError("meta required for TCS")
        X_proc = temporal_smooth(X_proc, meta, temp_window, temp_polyorder, column)

    def do_SG():
        nonlocal X_proc, blank, msc_ref
        sg = lambda a: savgol_filter(a, window_length=window_length, polyorder=polyorder,
                                     axis=-1 if a.ndim > 1 else 0)
        X_proc  = sg(X_proc)
        blank   = savgol_filter(blank,   window_length, polyorder) if blank   is not None else None
        msc_ref = savgol_filter(msc_ref, window_length, polyorder) if msc_ref is not None else None

    def do_range():
        nonlocal X_proc, wavelengths, blank, msc_ref
        X_proc, wavelengths, blank, msc_ref = apply_range_selection(
            X_proc, wavelengths, selected_range, selected_ranges, blank, msc_ref)

    def do_ref_subtract():
        nonlocal X_proc
        X_proc = subtract_reference(X_proc, msc_ref, ref_subtract_method, blank)

    def do_msc():
        nonlocal X_proc
        ref = msc_ref if msc_ref is not None else (np.mean(X_proc, axis=0) if msc_use_mean else blank)
        if ref is None: raise ValueError("MSC requires a reference")
        X_proc = msc_correction(X_proc, ref)

    def do_snv():
        nonlocal X_proc
        std = X_proc.std(axis=1, keepdims=True)
        std[std == 0] = 1.0
        X_proc = (X_proc - X_proc.mean(axis=1, keepdims=True)) / std

    def do_mc():
        nonlocal X_proc
        X_proc -= np.mean(X_proc, axis=0)

    dispatch = {
        'ALS':          (ALS,                                                       do_ALS),
        'TCS':          (TCS,                                                       do_TCS),
        'SG':           (SG,                                                        do_SG),
        'range':        (selected_range is not None or selected_ranges is not None, do_range),
        'ref_subtract': (ref_subtract,                                              do_ref_subtract),
        'msc':          (msc,                                                       do_msc),
        'snv':          (snv,                                                       do_snv),
        'mc':           (mean_center,                                               do_mc),
    }
    for op in OrderOfOps:
        if op not in dispatch:
            raise ValueError(f"Unknown preprocessing op: '{op}'. Valid: {list(dispatch)}")
        enabled, func = dispatch[op]
        if enabled: func()
    return X_proc, wavelengths
# endregion

# region Range Selection
# ─── Range Selection ──────────────────────────────────────────────────────────
def build_range_mask(wavelengths, selected_range=None, selected_ranges=None):
    wl = np.asarray(wavelengths)
    if selected_ranges is None and selected_range is not None:
        selected_ranges = [selected_range]
    if selected_ranges is None:
        return np.ones_like(wl, dtype=bool)
    mask = np.zeros_like(wl, dtype=bool)
    for lo, hi in selected_ranges:
        mask |= (wl >= min(lo, hi)) & (wl <= max(lo, hi))
    return mask

def apply_range_selection(X, wl, selected_range=None, selected_ranges=None, blank=None, msc_ref=None):
    if selected_range is None and selected_ranges is None:
        return X, wl, blank, msc_ref
    if wl is None:
        raise ValueError("wavelengths required for range selection")
    mask    = build_range_mask(wl, selected_range, selected_ranges)
    blank   = _ensure_array(blank)[mask]   if blank   is not None else None
    msc_ref = _ensure_array(msc_ref)[mask] if msc_ref is not None else None
    return X[:, mask], wl[mask], blank, msc_ref
# endregion

# region MSC / Reference Subtraction / Temporal Smoothing
# ─── MSC / Reference Subtraction / Temporal Smoothing ────────────────────────
def msc_correction(X, reference=None, return_reference=False):
    X   = np.asarray(X, dtype=float)
    ref = np.mean(X, axis=0) if reference is None else np.asarray(reference, dtype=float)
    X_msc = np.zeros_like(X)
    for i, y in enumerate(X):
        b, a     = np.polyfit(ref, y, 1)
        X_msc[i] = (y - a) / (b if not np.isclose(b, 0) else 1.0)
    return (X_msc, ref) if return_reference else X_msc

def subtract_reference(X, reference=None, method='mean', blank_spectrum=None,
                        return_reference=False):
    X = np.asarray(X, dtype=float)
    if reference is None:
        if method == 'mean':
            reference = np.mean(X, axis=0)
        elif method == 'blank':
            if blank_spectrum is None: raise ValueError("blank_spectrum required for method='blank'")
            reference = np.asarray(blank_spectrum, dtype=float)
        else:
            raise ValueError("method must be 'mean' or 'blank'")
    return (X - reference, reference) if return_reference else X - reference

def temporal_smooth(X, meta, window=5, polyorder=2, column='exposure3'):
    X = np.asarray(X, dtype=float)
    if meta is None or column not in meta.columns:
        raise ValueError(f"meta must contain '{column}'")
    if window % 2 == 0 or polyorder >= window:
        raise ValueError("window must be odd and > polyorder")
    X_sm = X.copy()
    for val in sorted(meta[column].unique()):
        idx = np.where(meta[column] == val)[0]
        if len(idx) < window:
            print(f"Skipping {column}={val}: {len(idx)} samples < window={window}")
            continue
        X_sm[idx] = savgol_filter(X[idx], window_length=window, polyorder=polyorder, axis=0)
    return X_sm
# endregion

# region NIPALS PCA
# ─── NIPALS PCA ───────────────────────────────────────────────────────────────

def NIPALS_PCA(X, comp=2, wavelengths=None, meta=None,
               Load_plt=False, Var_plt=False, Score_plt=False,
               Score_Comps=(1, 2), StatsScore_plt=False,
               ScoreMatrix_plt=False, group_col='exposure3'):
    tol, max_iter = 1e-6, 300
    X_v  = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
    n, p = X_v.shape
    wl   = np.arange(p) if wavelengths is None else wavelengths
    L, T = np.zeros((p, comp)), np.zeros((n, comp))
    EV   = np.zeros(comp)
    tot  = np.sum(np.var(X_v, axis=0, ddof=1)) * (n - 1)
    for a in range(comp):
        T[:, a] = X_v[:, np.argmax(np.var(X_v, axis=0))].copy()
        for _ in range(max_iter):
            L[:, a]  = (T[:, a] @ X_v) / (T[:, a] @ T[:, a])
            L[:, a] /= np.linalg.norm(L[:, a])
            t_new    = (X_v @ L[:, a]) / (L[:, a] @ L[:, a])
            converged = np.max(np.abs(t_new - T[:, a])) < tol
            T[:, a]  = t_new
            if converged: break
        comp_mat = np.outer(T[:, a], L[:, a])
        X_v      = X_v - comp_mat
        EV[a]    = np.sum(comp_mat**2) / tot * 100
    sv = np.var(T, axis=0, ddof=1)
    for a in range(comp):
        print(f"  PC{a+1}: {EV[a]:.4f}%")
    if Var_plt:         _plot_variance(EV)
    if Load_plt:        _plot_loadings(wl, L, comp)
    if Score_plt:       _plot_scores(T, EV, Score_Comps, meta, sv, StatsScore_plt, group_col)
    if ScoreMatrix_plt: _plot_score_matrix(T, L, EV, wl, meta, sv, StatsScore_plt, group_col)
    return T, L, EV
# endregion

# region PCA Helpers
def _plot_variance(EV):
    plt.figure(figsize=FIGS)
    plt.bar(range(1, len(EV)+1), EV, color='black')
    plt.xlabel('Principal Components'); plt.ylabel('Variance Explained (%)')
    plt.title('Variance Explained'); plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout(); plt.show()

def _plot_loadings(wl, L, comp):
    plt.figure(figsize=FIGS)
    cmap = cm.get_cmap('cool', comp)
    for i in range(comp):
        plt.plot(wl, L[:, i], color=cmap(i), label=f'PC{i+1}')
    plt.gca().invert_xaxis(); plt.axhline(0, color='black', lw=1)
    plt.xlabel('Raman Shift (cm⁻¹)'); plt.ylabel('Loading Value')
    plt.title('Loadings Plot'); plt.legend(); plt.tight_layout(); plt.show()

def _group_label(u):
    return f"{u} ms" if isinstance(u, (int, float)) else str(u)

def _group_title(uniq):
    return "Exposure (ms)" if uniq and isinstance(uniq[0], (int, float)) else "Group"

def _plot_scores(T, EV, SC, meta, sv, stats, group_col):
    if T.shape[1] < 2: return
    px, py = SC[0]-1, SC[1]-1
    plt.figure(figsize=FIGSQ)
    if meta is not None and group_col in meta.columns:
        uniq, cols = _get_group_colors(meta[group_col])
        for u, c in zip(uniq, cols):
            mask = meta[group_col] == u
            plt.scatter(T[mask.values, px], T[mask.values, py], color=c,
                        label=_group_label(u), s=30)
        plt.legend(title=_group_title(uniq), bbox_to_anchor=(1.05, 1), loc='upper left')
    else:
        plt.scatter(T[:, px], T[:, py], c='royalblue')
    plt.xlabel(f'PC{SC[0]} ({EV[px]:.1f}%)'); plt.ylabel(f'PC{SC[1]} ({EV[py]:.1f}%)')
    plt.title('PCA Scores')
    if stats:
        n = T.shape[0]
        for alpha, col, lw, lbl in [(0.95,'hotpink',2,'95% T²'), (0.90,'orchid',2,'90% T²')]:
            ell, mean, h = _draw_t2_ellipse(plt.gca(), T[:,px], T[:,py],
                                            sv[px], sv[py], n, 2, alpha, col, lw, lbl)
            plt.text(mean[0], mean[1]+h/2, lbl, color=col, fontsize=9, ha='left')
    plt.grid(True, alpha=0.3); plt.tight_layout(); plt.show()

def _plot_score_matrix(T, L, EV, wl, meta, sv, stats, group_col):
    nc = T.shape[1]
    if nc < 2: return
    fig, axes = plt.subplots(nc, nc, figsize=(3.8*nc, 3.8*nc))
    if nc == 1: axes = np.array([[axes]])
    n = T.shape[0]
    legend_handles, ellabels = [], []
    if meta is not None and group_col in meta.columns:
        uniq, cols = _get_group_colors(meta[group_col])
        legend_handles = [Line2D([0],[0], marker='o', color='w',
                                 markerfacecolor=c, markersize=8, label=_group_label(u))
                          for u, c in zip(uniq, cols)]
    else:
        uniq, cols = [], []
    for i in range(nc):
        for j in range(nc):
            ax = axes[i, j]
            if i > j: ax.axis('off'); continue
            if i == j:
                ax.plot(wl, L[:, j], color='plum', lw=1.2)
                ax.axhline(0, color='black', lw=1)
                ax.set_title(f'PC{j+1}\n{EV[j]:.1f}%', fontsize=12)
                ti = np.linspace(0, len(wl)-1, 6).astype(int)
                ax.set_xticks(wl[ti])
                ax.set_xticklabels([f'{wl[k]:.0f}' for k in ti], fontsize=9)
                ax.set_xlabel('Raman Shift (cm⁻¹)', fontsize=10)
                ax.set_ylabel('Loadings', fontsize=10)
            else:
                xs, ys = T[:, j], T[:, i]
                if uniq:
                    for u, c in zip(uniq, cols):
                        mask = (meta[group_col] == u).values
                        ax.scatter(xs[mask], ys[mask], color=c, s=25)
                else:
                    ax.scatter(xs, ys, s=18, c='royalblue')
                if stats:
                    for alpha, col, lw, lbl in [(0.95,'hotpink',1.5,'95% T²'),
                                                (0.90,'orchid',1.2,'90% T²')]:
                        ell, _, _ = _draw_t2_ellipse(ax, xs, ys, sv[j], sv[i],
                                                     n, 2, alpha, col, lw, lbl)
                        if i == 0 and j == 1: ellabels.append(ell)
                ax.axhline(0, color='lightgray', lw=0.8)
                ax.axvline(0, color='lightgray', lw=0.8)
                if i == 0:
                    ax.set_xlabel(f'PC{j+1}', fontsize=11)
                    ax.xaxis.set_label_position('top'); ax.xaxis.tick_top()
                else:
                    ax.set_xticklabels([])
                if j == nc-1:
                    ax.set_ylabel(f'PC{i+1}', fontsize=11)
                    ax.yaxis.set_label_position('right'); ax.yaxis.tick_right()
                else:
                    ax.set_yticklabels([])
                ax.grid(True, alpha=0.2)
    if legend_handles:
        fig.legend(handles=legend_handles + ellabels, title=_group_title(uniq),
                   loc='lower left', bbox_to_anchor=(0.02, 0.02), fontsize=12, ncol=2)
    plt.suptitle('PCA Score Matrix with Spectral Loadings', fontsize=14, y=1.0)
    plt.tight_layout(); plt.show()
# endregion  ── PCA Plot Helpers

# endregion  ── NIPALS PCA

# region Outlier Removal
# ─── Outlier Removal ──────────────────────────────────────────────────────────
def remove_outliers(X, meta=None, n_comp=4, alpha=0.95):
    cov              = np.cov(X, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx              = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[idx], eigvecs[:, idx]
    Sc               = X @ eigvecs
    T2               = np.sum((Sc[:, :n_comp]**2) / eigvals[:n_comp], axis=1)
    n, A             = X.shape[0], n_comp
    T2_lim           = (A*(n-1)/(n-A)) * f.ppf(alpha, A, n-A)
    keep             = T2 <= T2_lim
    out_idx          = np.where(~keep)[0]
    print(f"Outlier removal (PC={n_comp}, α={alpha}): {len(out_idx)} removed at {out_idx}")
    meta_out = meta.iloc[keep].reset_index(drop=True) if meta is not None else None
    return X[keep], meta_out, keep, out_idx
# endregion

# region Clustering Evaluation
# ─── Clustering Evaluation ────────────────────────────────────────────────────
def evaluate_clustering(Scores, meta, n_comps=2, group_col='exposure3'):
    if meta is None or group_col not in meta.columns:
        raise ValueError(f"meta must contain '{group_col}'")
    X, labels = Scores[:, :n_comps], meta[group_col].values
    if len(np.unique(labels)) < 2:
        raise ValueError("Need ≥2 groups for clustering metrics")
    results = {}
    print("\n--- Clustering Assessment ---")
    for name, func in [('silhouette',        silhouette_score),
                        ('davies_bouldin',    davies_bouldin_score),
                        ('calinski_harabasz', calinski_harabasz_score)]:
        try:    results[name] = func(X, labels)
        except Exception as e: results[name] = f"Error: {e}"
        print(f"  {name}: {results[name]}")
    return results
# endregion

# region run_pca
# ─── run_pca ──────────────────────────────────────────────────────────────────
def run_pca(X, meta, wavelengths,
            group_by="exposure",
            channels=None,
            channel_raman3_exposures=None,
            channel_names=None,
            time_bin_size=4.0,
            time_col="time", time_units="h",
            recenter=False,
            comp=3,
            Load_plt=False, Var_plt=False,
            Score_plt=True, Score_Comps=(1, 2), StatsScore_plt=True,
            ScoreMatrix_plt=True,
            run_clustering=True):
    """Run NIPALS PCA with a user-selected grouping variable.

    Parameters
    ----------
    channels : list/tuple of str or None
        Which Raman channels to include, e.g. ("raman1",) or ("raman1","raman2").
        None keeps all channels present in meta (default).
    group_by : str
        "exposure" — colour by exposure3 (default, existing behaviour).
        "channel"  — colour by Raman channel (raman1/raman2/raman3).
                     Use channel_raman3_exposures to include only selected
                     raman3 exposures so channels are compared on equal footing.
                     Use channel_names to map raman1/2/3 → Feed/Permeate/A2B.
        "time"     — colour by elapsed-time bin of width time_bin_size.
    channel_raman3_exposures : list or None
        Subset of raman3 exposure values to keep when group_by="channel".
        None keeps all raman3 rows.
    channel_names : list of str or None
        Friendly names mapped to ["raman1", "raman2", "raman3"] in order.
        E.g. ["Feed", "Permeate", "A2B Line"].  Only used for group_by="channel".
    time_bin_size : float
        Width of each time bin in time_units.  Used when group_by="time".

    Returns
    -------
    Scores, Loadings, Ex_Var, meta_used
        meta_used is the (possibly filtered / augmented) meta DataFrame that
        was passed to NIPALS_PCA — useful for inspecting which bin each row got.
    """
    X    = np.asarray(X, dtype=float)
    meta = meta.copy().reset_index(drop=True)

    # Channel filter — applied first so all subsequent logic sees the right rows
    if channels is not None and "channel" in meta.columns:
        keep = meta["channel"].isin(list(channels))
        X    = X[keep.values]
        meta = meta.loc[keep].reset_index(drop=True)
        if X.shape[0] == 0:
            raise ValueError(f"run_pca: no rows remain after filtering to channels={channels}")

    if group_by == "exposure":
        group_col = "exposure3"

    elif group_by == "channel":
        if "channel" not in meta.columns:
            raise ValueError("meta must contain a 'channel' column for group_by='channel'")
        if channel_raman3_exposures is not None:
            keep = (
                meta["channel"].isin(["raman1", "raman2"]) |
                (meta["channel"].eq("raman3") &
                 meta["exposure3"].isin(list(channel_raman3_exposures)))
            )
            X    = X[keep.values]
            meta = meta.loc[keep].reset_index(drop=True)
        if channel_names is not None:
            name_map = dict(zip(["raman1", "raman2", "raman3"], channel_names))
            meta["channel_label"] = meta["channel"].map(name_map).fillna(meta["channel"])
            group_col = "channel_label"
        else:
            group_col = "channel"

    elif group_by == "time":
        if time_col not in meta.columns:
            raise ValueError(f"meta must contain '{time_col}' for group_by='time'")
        divisor = {"s": 1, "min": 60, "h": 3600}[time_units]
        meta[time_col] = pd.to_datetime(meta[time_col], errors="coerce")
        t0        = meta[time_col].min()
        t_elapsed = np.array(
            [(t - t0).total_seconds() / divisor for t in meta[time_col]]
        )
        t_max     = t_elapsed.max()
        bin_edges = np.arange(0, t_max + time_bin_size, time_bin_size)
        bin_idx   = np.clip(np.digitize(t_elapsed, bin_edges) - 1,
                            0, len(bin_edges) - 2)
        meta["time_bin"] = [
            f"{bin_edges[i]:.1f}–{bin_edges[i+1]:.1f} {time_units}"
            for i in bin_idx
        ]
        group_col = "time_bin"

    else:
        raise ValueError(
            f"group_by must be 'exposure', 'channel', or 'time'; got '{group_by!r}'"
        )

    col_mean_norm = np.linalg.norm(X.mean(axis=0))
    if recenter:
        X = X - X.mean(axis=0)

    print(f"\n── run_pca  group_by={group_by!r}  group_col={group_col!r} "
          f"──────────────────────────")
    print(f"   X shape          : {X.shape}")
    print(f"   Groups           : {sorted(meta[group_col].unique())}")
    print(f"   Column-mean norm : {col_mean_norm:.4g}"
          + (" → re-centred" if recenter else " (recenter=False, data unchanged)"))

    Scores, Loadings, Ex_Var = NIPALS_PCA(
        X, comp=comp, wavelengths=wavelengths, meta=meta,
        Load_plt=Load_plt, Var_plt=Var_plt,
        Score_plt=Score_plt, Score_Comps=Score_Comps,
        StatsScore_plt=StatsScore_plt,
        ScoreMatrix_plt=ScoreMatrix_plt,
        group_col=group_col,
    )

    if run_clustering:
        evaluate_clustering(Scores, meta, n_comps=min(comp, 2), group_col=group_col)

    return Scores, Loadings, Ex_Var, meta
# endregion
# region Plot - mean spectra
def plot_mean_spectra_by_exposure(X, meta, spectral_axis=None, group_col='exposure3',
                                  axis_label='Raman Shift (cm⁻¹)',
                                  title='Mean Raman Spectra by Exposure',
                                  xlim=None, ylim=None, invert_x=False,
                                  show_replicates=False, alpha_rep=0.15):
    X  = np.asarray(X, dtype=float)
    sa = np.arange(X.shape[1]) if spectral_axis is None else np.asarray(spectral_axis)
    uniq, cols = _get_group_colors(meta[group_col])
    plt.figure(figsize=FIGS)
    for u, c in zip(uniq, cols):
        mask = (meta[group_col] == u).values
        Xg   = X[mask]
        if show_replicates:
            for row in Xg:
                plt.plot(sa, row, color=c, alpha=alpha_rep, lw=0.8)
        plt.plot(sa, Xg.mean(axis=0), color=c, lw=1.8, label=f'{u} ms')
    plt.xlabel(axis_label); plt.ylabel('Intensity (a.u.)'); plt.title(title)
    if xlim: plt.xlim(xlim)
    if ylim: plt.ylim(ylim)
    if invert_x: plt.gca().invert_xaxis()
    ax = plt.gca()
    if max(abs(v) for v in ax.get_ylim()) > 1e4:
        ax.ticklabel_format(axis='y', style='sci', scilimits=(3, 3))
    plt.legend(title='Exposure (ms)', ncol=1, bbox_to_anchor=(1.025, 0.5), loc='center left')
    plt.tight_layout(); plt.show()
# endregion

# region Plot - 3d spectra
def plot_3d_spectra(X, meta, exposure, channel=None, spectral_axis=None,
                    group_col='exposure3', Xlim=None, Ylim=None, Zlim=None):
    """3D surface plot for a single exposure (and optionally a single channel)."""
    X  = np.asarray(X, dtype=float)
    sa = np.arange(X.shape[1]) if spectral_axis is None else np.asarray(spectral_axis)
    mask = meta[group_col] == exposure
    if channel is not None and 'channel' in meta.columns:
        mask = mask & (meta['channel'] == channel)
    Xg     = X[mask.values]
    meta_g = meta[mask].reset_index(drop=True)
    if Xg.shape[0] == 0:
        raise ValueError(f"No spectra for {group_col}={exposure}"
                         + (f", channel={channel}" if channel else ""))
    t0 = pd.to_datetime(meta_g['time'].iloc[0])
    si = np.array([(pd.to_datetime(t) - t0).total_seconds() / 3600 for t in meta_g['time']])
    if Xlim:
        xm = (sa >= Xlim[0]) & (sa <= Xlim[1]); sa = sa[xm]; Xg = Xg[:, xm]
    if Ylim:
        ym = (si >= Ylim[0]) & (si <= Ylim[1]); Xg = Xg[ym, :]; si = si[ym]
    W, T_ = np.meshgrid(sa, si)
    fig   = plt.figure(figsize=FIGS)
    ax    = fig.add_subplot(111, projection='3d')
    surf  = ax.plot_surface(W, T_, Xg, cmap='cool', linewidth=0, antialiased=True)
    lbl   = f'{group_col}={exposure} ms' + (f', {channel}' if channel else '')
    ax.set_xlabel('Raman Shift (cm⁻¹)'); ax.set_ylabel('Time Elapsed (hr)')
    ax.set_zlabel('Intensity (a.u.)');    ax.set_title(f'3D Raman — {lbl}')
    if Xlim: ax.set_xlim(Xlim)
    if Ylim: ax.set_ylim(Ylim)
    if Zlim: ax.set_zlim(Zlim)
    fig.colorbar(surf, ax=ax, shrink=0.6, pad=0.1, label='Intensity (a.u.)')
    plt.tight_layout(); plt.show()
# endregion

# region Plot - heatmap
def plot_heatmap(X, meta, spectral_axis=None,
                 channel_col="channel",        # fixed: was "group" in Rev2
                 exposure_col="exposure3",
                 channels=("raman1", "raman2", "raman3"),
                 names = ("raman1", "raman2", "raman3"),
                 exposures=None, fixed_raman12_exposure=1100,
                 xlim=(500, 3200), time_col="time", time_units="h",
                 time_range=None,
                 cmap="inferno", robust_pct=(2, 98),
                 shared_clim=True, clim_percentile=(10, 98),
                 figsize=None, title="Raw Raman Spectra Heatmap"):
    """Plot raw Raman spectra as stacked per-channel heatmaps.

    time_range : tuple (t_start, t_end) or None
        Restrict the plotted time window to [t_start, t_end] in time_units,
        measured from the global start of the dataset.  None (default) shows
        the full time range.  Rows outside the window are excluded from each
        subplot; the colour-limit computation uses only the retained rows.

    shared_clim accepts three values:
      False       : each subplot scaled independently to its own data
      "channel"   : vmin/vmax shared across subplots of the same channel
                    (True is accepted as an alias for "channel")
      "global"    : one vmin/vmax computed across ALL channels so intensities
                    are directly comparable between Feed, Permeate, and A2B Line

    clim_percentile (lo, hi): percentile used to aggregate the per-row robust_pct
    highs/lows into a single shared vmin/vmax.
      (50, 50)  → median of per-row stats — saturates bright exposure groups
      (10, 98)  → default: vmax covers 98% of rows; bright groups stay visible
      (10, 100) → never clips; vmax = absolute brightest row's robust high
    """
    X    = np.asarray(X, dtype=float)
    meta = meta.copy().reset_index(drop=True)
    sa   = np.arange(X.shape[1]) if spectral_axis is None else np.asarray(spectral_axis)

    if time_col not in meta.columns:
        raise ValueError(f"meta must contain '{time_col}'")
    if channel_col not in meta.columns:
        raise ValueError(f"meta must contain '{channel_col}' (found columns: {list(meta.columns)})")

    meta[time_col] = pd.to_datetime(meta[time_col], errors="coerce")

    # Filter rows
    keep = meta[channel_col].isin(channels)
    if exposures is not None:
        keep = keep & (
            meta[channel_col].isin(["raman1", "raman2"]) |
            (meta[channel_col].eq("raman3") & meta[exposure_col].isin(list(exposures)))
        )
    X    = X[keep.values]
    meta = meta.loc[keep].reset_index(drop=True)

    if xlim is not None:
        xm = (sa >= xlim[0]) & (sa <= xlim[1]); sa = sa[xm]; X = X[:, xm]

    # Build ordered subplot list
    plot_groups = []
    for ch in channels:
        if ch in ("raman1", "raman2"):
            if ch in meta[channel_col].values:
                plot_groups.append((ch, fixed_raman12_exposure, f"{names[channels.index(ch)]} | {fixed_raman12_exposure} ms Exposure"))
        elif ch == "raman3":
            for exp in sorted(meta.loc[meta[channel_col].eq("raman3"), exposure_col].dropna().unique()):
                plot_groups.append((ch, exp, f"{names[channels.index(ch)]} | {int(exp)} ms Exposure"))
    if not plot_groups:
        raise ValueError("No spectra matched the selected channels/exposures")

    # Normalise shared_clim so True → "channel" for backwards compatibility
    if shared_clim is True:
        shared_clim = "channel"

    # Pre-compute shared colour limits.
    # Percentiles are taken per-spectrum then aggregated to avoid bright narrow
    # spikes (which can exceed 2% of total pixels) inflating vmax.
    shared_vlims = {}
    if shared_clim == "global":
        per_row_lo = np.nanpercentile(X, robust_pct[0], axis=1)
        per_row_hi = np.nanpercentile(X, robust_pct[1], axis=1)
        vmin_g = np.nanpercentile(per_row_lo, clim_percentile[0])
        vmax_g = np.nanpercentile(per_row_hi, clim_percentile[1])
        for ch in set(g[0] for g in plot_groups):
            shared_vlims[ch] = (vmin_g, vmax_g)
        print(f"  shared_clim [global]: vmin={vmin_g:.1f}  vmax={vmax_g:.1f}"
              f"  (data range {X.min():.1f}–{X.max():.1f})")
    elif shared_clim == "channel":
        for ch in set(g[0] for g in plot_groups):
            idx_ch = meta.index[meta[channel_col].eq(ch)].to_numpy()
            if len(idx_ch):
                Xch = X[idx_ch]
                per_row_lo = np.nanpercentile(Xch, robust_pct[0], axis=1)
                per_row_hi = np.nanpercentile(Xch, robust_pct[1], axis=1)
                vmin_ch = np.nanpercentile(per_row_lo, clim_percentile[0])
                vmax_ch = np.nanpercentile(per_row_hi, clim_percentile[1])
                shared_vlims[ch] = (vmin_ch, vmax_ch)
                print(f"  shared_clim [{ch}]: vmin={vmin_ch:.1f}  vmax={vmax_ch:.1f}"
                      f"  (data range {Xch.min():.1f}–{Xch.max():.1f})")

    figsize   = figsize or (12, max(1.1 * len(plot_groups), 6))
    fig, axes = plt.subplots(len(plot_groups), 1, figsize=figsize,
                             sharex=True, constrained_layout=True)
    if len(plot_groups) == 1: axes = [axes]
    divisor   = {"s": 1, "min": 60, "h": 3600}[time_units]
    t0_global = meta[time_col].min()          # single reference for all subplots
    last_im   = None

    for ax, (channel, exposure, label) in zip(axes, plot_groups):
        if channel in ("raman1", "raman2"):
            idx = meta.index[meta[channel_col].eq(channel)].to_numpy()
        else:
            idx = meta.index[meta[channel_col].eq(channel) & meta[exposure_col].eq(exposure)].to_numpy()
        idx      = idx[np.argsort(meta.loc[idx, time_col].values)]
        Xg, tg   = X[idx], meta.loc[idx, time_col]
        if Xg.shape[0] == 0: continue
        t_elapsed = np.array([(t - t0_global).total_seconds() / divisor for t in tg])
        if time_range is not None:
            tr_mask   = (t_elapsed >= time_range[0]) & (t_elapsed <= time_range[1])
            Xg        = Xg[tr_mask]
            t_elapsed = t_elapsed[tr_mask]
        if Xg.shape[0] == 0: continue
        # Always use the actual data span for the imshow extent so rows are
        # never stretched.  If time_range is set, set_ylim() below pins the
        # shared axis window and leaves blank space where data is absent.
        y_min = t_elapsed.min() if len(t_elapsed) > 1 else t_elapsed[0]
        y_max = t_elapsed.max() if len(t_elapsed) > 1 else t_elapsed[0] + 1
        if shared_clim and channel in shared_vlims:
            vmin, vmax = shared_vlims[channel]
        else:
            vmin, vmax = np.nanpercentile(Xg, robust_pct)
        last_im = ax.imshow(Xg, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax,
                            extent=[sa[0], sa[-1], y_max, y_min], interpolation="nearest")
        if 1 < Xg.shape[0] <= 150:
            edges = np.linspace(y_min, y_max, Xg.shape[0] + 1)
            ax.hlines(edges[1:-1], sa[0], sa[-1], colors="black", linewidth=0.15, alpha=0.25)
        ax.set_ylabel(f"Time ({time_units})")
        ax.text(0.985, 0.92, label, transform=ax.transAxes,
                ha="right", va="top", fontsize=10, color="white",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="black", alpha=0.65))

    # Pin all subplots to the same y window so the time axis is aligned.
    # Subplots with less data will show blank space rather than stretching.
    if time_range is not None:
        for ax in axes:
            ax.set_ylim(time_range[1], time_range[0])
    axes[-1].set_xlabel("Raman Shift (cm⁻¹)")
    fig.suptitle(title, fontsize=14)
    if last_im is not None:
        fig.colorbar(last_im, ax=axes, shrink=0.9, fraction=0.035, pad=0.02
                     ).set_label("Intensity (a.u.)")
    plt.show()
# endregion

# region Plot - spectra lines
def plot_spectra_lines(X, meta, spectral_axis=None,
                    channel_col="channel",
                    exposure_col="exposure3",
                    channels=("raman1", "raman2", "raman3"),
                    names=("raman1", "raman2", "raman3"),
                    exposures=None, fixed_raman12_exposure=1100,
                    xlim=(500, 3200), time_col="time", time_units="h",
                    time_range=None,
                    time_step=2.0,
                    cmap="plasma",
                    shared_ylim=True,
                    lw=0.9, alpha=0.85,
                    figsize=None, title="Raman Spectra Over Time"):
    """Intensity vs Raman shift with one line per time step, coloured by elapsed time.

    Same channel/exposure subplot layout as plot_heatmap.  A shared legend on
    the right maps line colours to time points.

    Parameters
    ----------
    time_range  : tuple (t_start, t_end) or None
        Restrict plotted lines to elapsed time in [t_start, t_end] (time_units),
        measured from the global dataset start.  None (default) uses the full
        run duration.  The colour scale and legend span the requested window.
    time_step   : float — interval between plotted lines in time_units (e.g. 2.0 h)
    shared_ylim : bool  — True = all subplots share one y-axis range;
                        False = each subplot scaled to its own data
    lw, alpha   : line width and transparency for each spectrum line
    """
    X    = np.asarray(X, dtype=float)
    meta = meta.copy().reset_index(drop=True)
    sa   = np.arange(X.shape[1]) if spectral_axis is None else np.asarray(spectral_axis)
    chs  = list(channels)

    if time_col not in meta.columns:
        raise ValueError(f"meta must contain '{time_col}'")
    if channel_col not in meta.columns:
        raise ValueError(f"meta must contain '{channel_col}'")

    meta[time_col] = pd.to_datetime(meta[time_col], errors="coerce")

    # Filter rows (identical logic to plot_heatmap)
    keep = meta[channel_col].isin(chs)
    if exposures is not None:
        keep = keep & (
            meta[channel_col].isin(["raman1", "raman2"]) |
            (meta[channel_col].eq("raman3") & meta[exposure_col].isin(list(exposures)))
        )
    X    = X[keep.values]
    meta = meta.loc[keep].reset_index(drop=True)

    if xlim is not None:
        xm = (sa >= xlim[0]) & (sa <= xlim[1])
        sa = sa[xm]; X = X[:, xm]

    # Build ordered subplot list (identical logic to plot_heatmap)
    plot_groups = []
    for ch in chs:
        if ch in ("raman1", "raman2"):
            if ch in meta[channel_col].values:
                plot_groups.append((ch, fixed_raman12_exposure,
                                    f"{names[chs.index(ch)]} | {fixed_raman12_exposure} ms Exposure"))
        elif ch == "raman3":
            for exp in sorted(meta.loc[meta[channel_col].eq("raman3"),
                                    exposure_col].dropna().unique()):
                plot_groups.append((ch, exp,
                                    f"{names[chs.index(ch)]} | {int(exp)} ms Exposure"))
    if not plot_groups:
        raise ValueError("No spectra matched the selected channels/exposures")

    divisor      = {"s": 1, "min": 60, "h": 3600}[time_units]
    t0_global    = meta[time_col].min()
    t_max_global = (meta[time_col].max() - t0_global).total_seconds() / divisor
    if time_range is not None:
        t_start = time_range[0]
        t_end   = min(time_range[1], t_max_global)
        if t_start >= t_end:
            raise ValueError(
                f"time_range {time_range} is empty or reversed "
                f"(dataset spans 0–{t_max_global:.2f} {time_units})"
            )
    else:
        t_start, t_end = 0, t_max_global
    target_times = np.arange(t_start, t_end + 1e-9, time_step)
    n_lines      = len(target_times)
    if n_lines > 80:
        print(f"Warning: {n_lines} lines per subplot — consider a larger time_step")

    cmap_obj    = plt.get_cmap(cmap)
    line_colors = [cmap_obj(i / max(n_lines - 1, 1)) for i in range(n_lines)]

    n_rows  = len(plot_groups)
    figsize = figsize or (12, max(2.4 * n_rows, 6))

    fig = plt.figure(figsize=figsize)
    gs  = fig.add_gridspec(n_rows, 1, left=0.08, right=0.74,
                           top=0.88, bottom=0.07, hspace=0.15)
    axes = [fig.add_subplot(gs[i]) for i in range(n_rows)]
    for ax in axes[1:]:
        ax.sharex(axes[0])

    y_ranges = []

    for ax, (channel, exposure, label) in zip(axes, plot_groups):
        if channel in ("raman1", "raman2"):
            idx = meta.index[meta[channel_col].eq(channel)].to_numpy()
        else:
            idx = meta.index[
                meta[channel_col].eq(channel) & meta[exposure_col].eq(exposure)
            ].to_numpy()
        idx    = idx[np.argsort(meta.loc[idx, time_col].values)]
        Xg, tg = X[idx], meta.loc[idx, time_col]
        if Xg.shape[0] == 0:
            y_ranges.append(None); continue

        t_elapsed = np.array(
            [(t - t0_global).total_seconds() / divisor for t in tg]
        )
        sel_rows = [int(np.argmin(np.abs(t_elapsed - tt))) for tt in target_times]

        y_lo, y_hi = np.inf, -np.inf
        for i, row_idx in enumerate(sel_rows):
            spec = Xg[row_idx]
            ax.plot(sa, spec, color=line_colors[i], lw=lw, alpha=alpha)
            y_lo = min(y_lo, spec.min())
            y_hi = max(y_hi, spec.max())
        y_ranges.append((y_lo, y_hi))

        ax.set_ylabel("Intensity (a.u.)", fontsize=9)
        ax.text(0.985, 0.92, label, transform=ax.transAxes,
                ha="right", va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.75))
        if ax is not axes[-1]:
            ax.tick_params(labelbottom=False)

    if shared_ylim:
        valid = [r for r in y_ranges if r is not None]
        if valid:
            g_lo  = min(r[0] for r in valid)
            g_hi  = max(r[1] for r in valid)
            pad   = (g_hi - g_lo) * 0.04
            for ax in axes:
                ax.set_ylim(g_lo - pad, g_hi + pad)

    for ax in axes:
        ax.set_xlim(sa[0], sa[-1])
        ax.ticklabel_format(axis="y", style="sci", scilimits=(3, 3))

    axes[-1].set_xlabel("Raman Shift (cm⁻¹)", fontsize=10)
    fig.suptitle(title, fontsize=14, y=0.91)

    handles = [
        Line2D([0], [0], color=line_colors[i], lw=1.6,
            label=f"{target_times[i]:.1f} {time_units}")
        for i in range(n_lines)
    ]
    fig.legend(handles=handles, title=f"Time ({time_units})",
            loc="center left", bbox_to_anchor=(0.75, 0.5),
            fontsize=7.5, title_fontsize=9,
            frameon=True, borderpad=0.6, handlelength=1.5)
    plt.show()
# endregion  ── plot_spectra_lines

###############################################################################################

#%% Main Block
#region Main Block
if __name__ == "__main__":

    TARGET_EXPOSURES = [1100]
    CHANNELS         = ['raman1', 'raman2', 'raman3'] #'raman1', 'raman2', 'raman3'
    NAMES            = ['Feed', 'Permeate', 'A2B Line'] #'Feed', 'Permeate', 'A2B Line' 

    # ── Averaging ─────────────────────────────────────────────────────────────
    # #Universal
    # N_AVG = 5
    
    # #Block-specific
    N_AVG = {'raman1': 1, 'raman2': 1, 'raman3': 1}

    # #Exposure-specific
    # N_AVG = {
    #     'raman1': 1000,
    #     'raman2': 1000,
    #     'raman3': {200: 550, 300: 367, 400: 275, 500: 220,
    #             600: 183, 700: 157, 800: 137, 900: 122, 1000: 110, 1100: 100}}

    df = load_raman_mongodb(raman3_exposures=TARGET_EXPOSURES)
    df = filter_by_exposure(df, include_exposures=TARGET_EXPOSURES)

    df_avg = average_spectra(df, n_avg=N_AVG, channels=CHANNELS, group_col='exposure3')

    X, meta = make_long_spectra(df_avg, channels=(CHANNELS),
                                raman3_exposures=TARGET_EXPOSURES, include_raman12=True)

    wavelengths   = np.linspace(200, 3300, X.shape[1])   

    # # # 3D plot — raman3 at 600 ms
    # plot_3d_spectra(X, meta, exposure=1100, channel='raman3',
    #             spectral_axis=wavelengths, Xlim=(200, 3200))

    # 2D heatmap
    plot_heatmap(X, meta, spectral_axis=wavelengths,
                channels=("raman1", "raman2", "raman3"), names=("Feed", "Permeate", "A2B Line"),  # or names = CHANNELS
                exposures=(TARGET_EXPOSURES),
                xlim=(200, 1800), time_units="h", cmap="inferno",
                time_range=(0, 372),     # optional: restrict to first 48 h  (t_start, t_end)
                figsize=(12, 8), shared_clim="global", clim_percentile=(0, 100),
                # shared_clim options:
                #   "channel" → shared scale per channel (Feed/Permeate/A2B each independent)
                #   "global"  → single scale across all channels (direct intensity comparison)
                #   False     → each subplot scaled independently
                title="Run 5 Spectral Heatmap")

    #Spectral line plot — one line per time_step, coloured by elapsed time
    plot_spectra_lines(X, meta, spectral_axis=wavelengths,
                channels=("raman1", "raman2", "raman3"), names=("Feed", "Permeate", "A2B Line"),  # or names = CHANNELS
                exposures=(TARGET_EXPOSURES),  # or exposures=None to include all raman3 exposures
                xlim=(200,3200), time_units="h",
                time_range=(0, 375),     # optional: restrict to first 48 h  (t_start, t_end)
                time_step=25,
                cmap="cool",
                shared_ylim=True,
                figsize=(12, 8),
                title="Run 5 Spectral Lines Over Time")

    # Preprocessing
    X_proc, wl = preprocess_raman(
        X, wavelengths=wavelengths,
        selected_ranges=[(400, 1800)],
        OrderOfOps=['range', 'ALS', 'SG', 'snv', 'mc'],
        SG=True, window_length=11, polyorder=2,
        snv=True, ALS=True, lamb=1e7, p=0.05,
        mean_center=True, TCS=False,
    )

    # plot_mean_spectra_by_exposure(X_proc, meta, spectral_axis=wl,
    #                               title='Mean Preprocessed Raman Spectra by Exposure')

    X_clean, meta_clean, _, _ = remove_outliers(X_proc, meta=meta, n_comp=4, alpha=0.95)



    # ── PCA — choose one group_by mode ────────────────────────────────────────
    # group_by options:
    #   "exposure" → colour by exposure3 (200–1100 ms)  ← original behaviour
    #   "channel"  → colour by Raman channel (Feed / Permeate / A2B Line)
    #                use channel_raman3_exposures to pick which raman3 exposures
    #                are included so channels are compared on equal footing
    #   "time"     → colour by elapsed-time bin of width time_bin_size (hours)

    Scores, Loadings, Ex_Var, meta_used = run_pca(
        X_clean, meta_clean, wl,
        group_by="time",                # ← change me
        # --- channel selection (applies to ALL group_by modes) ---
        channels=('raman3',),                      # None = all channels
                                            # ("raman1",)            → Feed only
                                            # ("raman2",)            → Permeate only
                                            # ("raman3",)            → A2B only
                                            # ("raman1", "raman2")   → Feed + Permeate
        # --- channel-mode options (ignored for other modes) ---
        channel_raman3_exposures=[1100],         # single exposure for fair channel comparison
        channel_names=NAMES,                    # ["Feed", "Permeate", "A2B Line"]
        # --- time-mode options (ignored for other modes) ---
        time_bin_size=24.0,                      # hours per bin
        time_units="h",
        # --- re-centering ---
        recenter=True,          # True: re-centres the filtered subset before NIPALS
                                #   needed when group_by="channel"/"time" filters rows
                                #   after preprocess_raman already mean-centred the full set
                                # False: data passed to NIPALS unchanged (use when
                                #   preprocessing did NOT include mean_center=True)
        # --- NIPALS / plot options ---
        comp=3,
        Var_plt=False, Load_plt=False,
        Score_plt=False, Score_Comps=(1, 2), StatsScore_plt=True,
        ScoreMatrix_plt=True,
        run_clustering=True,
    )
# endregion

####################################################################################################

#%% Grid Search
# region Grid Search
if __name__ == "__main__":
    run_grid_search = False  # Set True to run

    if run_grid_search:
        param_grid = {
            'Order':   [['range', 'ALS', 'SG', 'snv', 'mc']],
            'SG':      [(True, [5, 11, 21], [2]), (False, [None], [None])],
            'lambdas': [1e8, 5e8, 1e9],
            'ps':      [0.001, 0.01],
            'ranges':  [[(400, 1800)], [(400, 1000), (1500, 1800)]],
        }
        results, test_num = [], 0
        for r in param_grid['ranges']:
            for lam in param_grid['lambdas']:
                for p_val in param_grid['ps']:
                    for sg_tog, sg_wins, sg_polys in param_grid['SG']:
                        for order in param_grid['Order']:
                            for sw in sg_wins:
                                for sp in sg_polys:
                                    test_num += 1
                                    print(f"\nTest {test_num}: SG={sg_tog}({sw},{sp}) "
                                          f"λ={lam:.0e} p={p_val} Range={r}")
                                    try:
                                        Xp, wlp = preprocess_raman(
                                            X, wavelengths=wavelengths,
                                            selected_ranges=r, OrderOfOps=order,
                                            SG=sg_tog, window_length=sw, polyorder=sp,
                                            snv=True, ALS=True, lamb=lam, p=p_val,
                                            mean_center=True,
                                        )
                                        Xc, mc, _, _ = remove_outliers(Xp, meta=meta,
                                                                        n_comp=4, alpha=0.99)
                                        if Xc.shape[0] < 5:
                                            print("Too few samples, skipping"); continue
                                        Sc, _, _ = NIPALS_PCA(Xc, comp=3, wavelengths=wlp, meta=mc)
                                        m = evaluate_clustering(Sc, mc, n_comps=2,
                                                                group_col='exposure3')
                                        results.append({
                                            "SG": sg_tog, "SG_win": sw, "SG_poly": sp,
                                            "λ": f"{lam:.0e}", "p": p_val, "Range": r,
                                            "silhouette": m["silhouette"],
                                            "dbi":        m["davies_bouldin"],
                                            "ch":         m["calinski_harabasz"],
                                            "n_samples":  Xc.shape[0],
                                        })
                                    except Exception as e:
                                        print(f"Failed: {e}")

        rdf = pd.DataFrame(results)
        print(f"\nSuccessful runs: {len(rdf)}")
        print("\n--- TOP silhouette ---")
        print(rdf.sort_values("silhouette", ascending=False).head(10))
        print("\n--- TOP DBI (lower=better) ---")
        print(rdf.sort_values("dbi").head(10))
# endregion

####################################################################################################

#%% Presentation Plots — BR-20260817 (new-format Raman data)
# region Presentation Plots
# This run (BR-20260817) is logged in a DIFFERENT Mongo schema from Run 5 above:
# one document per channel per scan (run_id, utc_time, channel, exposure, spectra,
# saturated, ...) instead of one multi-exposure document with raman1/2/3. Each
# channel ran at a single fixed exposure, and there is no Raman probe on the media
# inlet, so only the channels listed in PRES_CHANNELS are plotted. The loader
# below reads that schema directly; nothing from the Run 5 Main Block is reused.
if __name__ == "__main__":
    Pres_Plots = True

    if Pres_Plots:
        import os, glob
        from matplotlib import font_manager
        from matplotlib.colors import ListedColormap, Normalize

        PRES_COL_NAME  = "BR-20260817-L-CHO-Raman"
        PRES_RUN_ID    = "BR-20260817-L-CHO"
        # Inoculation time — must match runStart in Pressure/BR-20260817-Pres-Rev1.py.
        # utc_time is stored in UTC, and this is the same UTC reference used there.
        PRES_RUN_START = pd.to_datetime("2026-08-26T17:00:00")

        # Channel number -> panel name, top to bottom. Same mapping as
        # BR-20260817-Raman-Rev1_LS.py (NEW_PERMEATE_CHANNEL=1, NEW_REACTOR_CHANNEL=3).
        # Channel 2 (media inlet) has no probe this run.
        PRES_CHANNELS = {1: "Permeate", 3: "A2B Line"}

        PRES_XLIM       = (200, 3200)   # Raman shift window (cm⁻¹)
        PRES_DAY_RANGE  = (None, None)  # days post inoculation to plot; None = edge of the data
        PRES_DAY_STEP   = 0.25          # days between plotted lines
        PRES_N_AVG      = 10            # scans averaged around each line (channel 1 is a single
                                        # accumulation per scan, so one scan alone is noisy)
        PRES_SHARED_Y   = False         # True = one intensity scale for all panels

        def load_raman_mongodb_new(run_id, channels, uri=MONGO_URI, db_name=DB_NAME, col_name=PRES_COL_NAME):
            """Load the one-doc-per-channel-per-scan format -> (X, meta[time, channel, exposure])."""
            try:
                client = MongoClient(uri, serverSelectionTimeoutMS=5000)
                client.server_info()
            except Exception as e:
                raise ConnectionError(f"Cannot connect to MongoDB at {uri}: {e}")
            cursor = client[db_name][col_name].find(
                {"run_id": run_id, "channel": {"$in": list(channels)}, "saturated": {"$ne": True}},
                {"_id": 0, "utc_time": 1, "channel": 1, "exposure": 1, "spectra": 1})
            rows, spectra = [], []
            for doc in cursor:
                if not doc.get("spectra"):
                    continue
                spectra.append(np.asarray(doc["spectra"], dtype=float))
                rows.append({"time": doc.get("utc_time"), "channel": doc.get("channel"),
                             "exposure": doc.get("exposure")})
            client.close()
            if not rows:
                raise ValueError(f"No docs for run_id={run_id!r}, channels={list(channels)} in {db_name}.{col_name}")
            meta = pd.DataFrame(rows)
            meta["time"] = pd.to_datetime(meta["time"], errors="coerce", utc=True).dt.tz_localize(None)
            order = np.argsort(meta["time"].values)
            X, meta = np.vstack(spectra)[order], meta.iloc[order].reset_index(drop=True)
            for ch, g in meta.groupby("channel"):
                print(f"  Channel {ch}: {len(g)} scans | exposure(s) {sorted(g['exposure'].unique())} ms | "
                      f"{g['time'].min()} → {g['time'].max()}")
            return X, meta

        X_pres, meta_pres = load_raman_mongodb_new(PRES_RUN_ID, PRES_CHANNELS.keys())
        wl_pres = np.linspace(200, 3300, X_pres.shape[1])   # same axis as the Run 5 blocks above
        meta_pres["days"] = (meta_pres["time"] - PRES_RUN_START) / pd.Timedelta(days=1)

        # Register Poppins from the system and per-user Windows font folders so matplotlib can find it
        _font_dirs = [os.path.join(os.environ.get('WINDIR', r'C:\Windows'), 'Fonts'),
                      os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Microsoft', 'Windows', 'Fonts')]
        for _d in _font_dirs:
            for _f in glob.glob(os.path.join(_d, 'Poppins-*.ttf')):
                font_manager.fontManager.addfont(_f)

        _PFS  = 15      # shared font size for ALL presentation figures - keep figures the same size so text matches on slides
        _PFIG = (10,8)  # shared figure size (matches the pressure presentation figures)
        # inferno minus its near-white yellow end, so the latest lines stay visible
        _pres_cmap = ListedColormap(plt.cm.inferno(np.linspace(0.0, 0.85, 256)))

        # Target days: shared across channels so every panel uses the same colours
        d_lo = PRES_DAY_RANGE[0] if PRES_DAY_RANGE[0] is not None else meta_pres["days"].min()
        d_hi = PRES_DAY_RANGE[1] if PRES_DAY_RANGE[1] is not None else meta_pres["days"].max()
        target_days = np.arange(d_lo, d_hi + 1e-9, PRES_DAY_STEP)
        norm = Normalize(vmin=target_days[0], vmax=target_days[-1])
        xm = (wl_pres >= PRES_XLIM[0]) & (wl_pres <= PRES_XLIM[1])

        with plt.rc_context({'font.family': 'Poppins',
                             'figure.facecolor': 'none',     # area around the plots
                             'axes.facecolor': 'none',       # area inside each panel
                             'savefig.transparent': True}):  # keep it transparent when saving

            fig, axes = plt.subplots(len(PRES_CHANNELS), 1, figsize=_PFIG, sharex=True, squeeze=False)
            axes = axes[:, 0]

            for ax, (ch, name) in zip(axes, PRES_CHANNELS.items()):
                sel = meta_pres["channel"].eq(ch).values
                Xc, days_c = X_pres[sel][:, xm], meta_pres.loc[sel, "days"].to_numpy()
                exposure = meta_pres.loc[sel, "exposure"].mode().iloc[0]
                for d in target_days:
                    i = int(np.argmin(np.abs(days_c - d)))
                    if abs(days_c[i] - d) > PRES_DAY_STEP / 2:   # data gap - no scan near this day
                        continue
                    lo = max(0, i - PRES_N_AVG // 2)
                    ax.plot(wl_pres[xm], Xc[lo:lo + PRES_N_AVG].mean(axis=0),
                            color=_pres_cmap(norm(d)), lw=1)
                ax.text(0.985, 0.92, f"{name} | {int(exposure)} ms", transform=ax.transAxes,
                        ha="right", va="top", fontsize=_PFS-1)
                ax.set_ylabel("Intensity (a.u.)", fontsize=_PFS)
                ax.tick_params(labelsize=_PFS)
                ax.ticklabel_format(axis="y", style="sci", scilimits=(3, 3))
                ax.yaxis.get_offset_text().set_fontsize(_PFS-2)
                ax.margins(x=0)

            if PRES_SHARED_Y:
                lo = min(ax.get_ylim()[0] for ax in axes); hi = max(ax.get_ylim()[1] for ax in axes)
                for ax in axes:
                    ax.set_ylim(lo, hi)
            axes[-1].set_xlabel(r"Raman Shift (cm$^{-1}$)", fontsize=_PFS)  # mathtext: Poppins has no superscript minus

            plt.tight_layout()
            # Colorbar in place of a per-line legend: reads as a continuous time scale
            cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=_pres_cmap), ax=axes, pad=0.02, aspect=30)
            cb.set_label("Days Post Inoculation", fontsize=_PFS)
            cb.ax.tick_params(labelsize=_PFS)
            plt.show()
# endregion

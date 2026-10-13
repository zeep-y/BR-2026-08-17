#region Setup
from functools import reduce
import time
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
import matplotlib.pyplot as plt
from datetime import datetime

size = (12,4)
moving_window = 24

#endregion
##########################################################################################
#region Plotting Func
def plot_three_series(elapsed_time, y1, y2, y3, *,
                      name1="Series 1", name2="Series 2", name3="Series 3",
                      col1 = 'black', col2 = 'red', col3 = 'blue',
                      ls1 = '-', ls2 = '-', ls3 = '-',
                      title="Pressure Over Time",
                      swap = False, days_since = 0, figsize=size, xlim=None, ylim=None,
                      ylabel="Pressure (mbar)", xlabel="Elapsed Time (Days)", nbins_y=None):

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(elapsed_time, y1, label=name1, linewidth=1.0, color = col1, linestyle = ls1)
    ax.plot(elapsed_time, y2, label=name2, linewidth=1.0, color = col2, linestyle = ls2)
    ax.plot(elapsed_time, y3, label=name3, linewidth=1.0, color = col3, linestyle = ls3)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)


    if swap:
        ax.axvline(x=days_since, color='black', linestyle='--', linewidth=1.5, label = 'ATF Swap')

    ax.legend(loc='best')
    ax.ticklabel_format(axis='x', style='plain', useOffset=False)
    if nbins_y is not None:
        ax.locator_params(axis='y', nbins=nbins_y)
    fig.tight_layout()

    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)

    plt.show()
    
def plot_two_series(elapsed_time, y1, y2, *,
                      name1="Series 1", name2="Series 2",
                      col1 = 'black', col2 = 'red',
                      title="Pressure Over Time", 
                      swap = False, days_since = 0, figsize=size, xlim=None, ylim=None,
                      ylabel="Pressure (mbar)", xlabel="Elapsed Time (Days)"):
    
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(elapsed_time, y1, label=name1, linewidth=1.0, color = col1)
    ax.plot(elapsed_time, y2, label=name2, linewidth=1.0, color = col2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)

    if swap:
        ax.axvline(x=days_since, color='black', linestyle='--', linewidth=1.5, label = 'ATF Swap')
    
    ax.legend()
    ax.ticklabel_format(axis='x', style='plain', useOffset=False)
    fig.tight_layout()

    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)

    plt.show()
    
def plot_one_series(elapsed_time, y1, *,
                          name1="Series 1", col = 'black',
                          title="Pressure Over Time", swap = False,
                          days_since = 0, figsize=size, xlim=None, ylim=None,
                          ylabel="Pressure (mbar)", xlabel="Elapsed Time (Days)", nbins_y=None):

        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(elapsed_time, y1, label=name1, linewidth=1.0, color = col)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3)

        if swap:
            ax.axvline(x=days_since, color='black', linestyle='--', linewidth=1.5, label = 'ATF Swap')

        # ax.legend()
        ax.ticklabel_format(axis='x', style='plain', useOffset=False)
        if nbins_y is not None:
            ax.locator_params(axis='y', nbins=nbins_y)
        fig.tight_layout()

        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)
        plt.show()

#endregion        
##########################################################################################
#region Analyze Oscillation Func

def analyze_oscillations(
    time, pressure, *,
    x_units="days",
    segment_minutes=30,
    prominence_k=4,
    min_width_s=0.5,
    min_distance_s=5,
    ref_time=None,
    plot=True,
):
    """
    Detects pressure oscillation peaks/troughs within 30-min segments,
    adapts thresholds locally, skips corrupted segments, and stitches
    results into a global output table with optional global plot.
    """
        #Convert to arrays
    p = np.asarray(pressure, dtype=float)
    t_arr = np.asarray(time)

    #Handle time units
    if np.issubdtype(t_arr.dtype, np.datetime64):
        t_series = pd.to_datetime(t_arr)
        ref_time = pd.to_datetime(ref_time) if ref_time is not None else t_series.min()
        t_sec = (t_series - ref_time) / pd.Timedelta(seconds=1)
        t_x = t_series
    else:
        scale = 86400.0 if x_units == "days" else 1.0
        t_num = t_arr.astype(float)
        t_sec = (t_num - float(ref_time)) * scale if ref_time is not None else t_num * scale
        t_series = pd.to_datetime(t_sec, unit="s", origin="unix")
        t_x = t_sec / scale

    #Clean inputs
    m = np.isfinite(t_sec) & np.isfinite(p)
    t_sec, p = t_sec[m], p[m]
    t_series = t_series[m]
    order = np.argsort(t_sec)
    t_sec, p, t_series = t_sec[order], p[order], t_series[order]
    keep = np.hstack(([True], np.diff(t_sec) > 0))
    t_sec, p, t_series = t_sec[keep], p[keep], t_series[keep]

    if len(t_sec) < 3:
        raise ValueError("Not enough valid points.")

    #Create dataframe and segment loop
    df = pd.DataFrame({'t_sec': t_sec, 'pressure': p}, index=t_series)
    segs = []
    start_time = df.index.min()
    end_time = df.index.max()
    seg_delta = pd.Timedelta(minutes=segment_minutes)

    while start_time < end_time:
        seg = df.loc[start_time : start_time + seg_delta]
        if len(seg) < 3:
            start_time += seg_delta
            continue

        p_seg = seg['pressure']
        t_seg = seg['t_sec'].values

        # --- Skip corrupted segments ---
        if (
            p_seg.std() > 1000 or
            (p_seg.max() - p_seg.min()) > 7000 or
            ((p_seg.abs() > 5000).sum() / len(p_seg)) > 0.3
        ):
            start_time += seg_delta
            continue

        dt = np.median(np.diff(t_seg))
        if not np.isfinite(dt) or dt <= 0:
            start_time += seg_delta
            continue
        fs = 1.0 / dt
        width_pts = max(1, int(round(min_width_s * fs)))
        distance_pts = max(1, int(round(min_distance_s * fs)))

        d = np.diff(p_seg)
        mad = np.median(np.abs(d - np.median(d)))
        sigma = 1.4826 * mad if mad > 1e-12 else np.std(d)
        if not np.isfinite(sigma) or sigma < 1e-6:
            srange = np.percentile(p_seg, 95) - np.percentile(p_seg, 5)
            sigma = max(1e-9, srange / 30.0)
        min_prom = max(1e-9, prominence_k * sigma)

        max_idx, _ = find_peaks( p_seg,  prominence=min_prom, width=width_pts, distance=distance_pts)
        min_idx, _ = find_peaks(-p_seg,  prominence=min_prom, width=width_pts, distance=distance_pts)

        # Pair max → next min
        j = 0
        for i in range(len(max_idx)):
            imax = max_idx[i]
            while j < len(min_idx) and min_idx[j] <= imax:
                j += 1
            if j >= len(min_idx):
                break
            imin = min_idx[j]
            if i + 1 < len(max_idx) and max_idx[i+1] < imin:
                continue

            t_max_s = t_seg[imax]
            t_min_s = t_seg[imin]
            p_max = p_seg.iloc[imax]
            p_min = p_seg.iloc[imin]

            segs.append({
                "t_max_s": t_max_s,
                "t_min_s": t_min_s,
                "p_max": p_max,
                "p_min": p_min,
                "t_mid_s": 0.5 * (t_max_s + t_min_s),
                "time_max_to_min_s": t_min_s - t_max_s,
                "amplitude": p_max - p_min,
            })

        start_time += seg_delta

    # Output
    out = pd.DataFrame(segs)
    if out.empty:
        raise ValueError("No oscillations detected in any segment.")

    factor = 1.0 / 86400.0 if x_units == "days" else 1.0
    out["t_max_"+x_units] = out["t_max_s"] * factor
    out["t_min_"+x_units] = out["t_min_s"] * factor
    out["t_mid_"+x_units] = out["t_mid_s"] * factor
    out["time_max_to_min_"+x_units] = out["time_max_to_min_s"] * factor

    # Global plot
    if plot:
        fig, ax = plt.subplots(figsize=(12,4))
        ax.plot(t_x, p, lw=1.0, label="P3", color='maroon')
        ax.plot(out["t_max_"+x_units], out["p_max"], "o", ms=4, label="max")
        ax.plot(out["t_min_"+x_units], out["p_min"], "v", ms=4, label="min")
        # ax.set_title("Segment-wise Max and Min of Oscillations")
        ax.set_xlabel("Elapsed Time (%s)" % x_units)
        ax.set_ylabel("Pressure (mbar)")
        ax.grid(alpha=0.3)
        ax.legend(loc='lower left')
        ax.ticklabel_format(axis='x', style='plain', useOffset=False)
        fig.tight_layout()
        ax.set_xlim(4, 4.005)
        ax.set_ylim(-90, 100)
        plt.show()

    return out

#endregion
##########################################################################################
#region Resampling and Outlier Filtering

def build_time_index(results, resample_rule='0.5h', anchor=pd.Timestamp('1970-01-01')):
    # --- Build time-indexed tables from sub ---
    ATFA_Max = results[['t_max_s', 'p_max']].copy()
    ATFA_Max['elapsed'] = pd.to_timedelta(ATFA_Max['t_max_s'], unit='s')
    ATFA_Max = ATFA_Max.set_index('elapsed').sort_index().drop(columns='t_max_s')
    ATFA_Max.index.name = 'elapsed_time'

    ATFA_Min = results[['t_min_s', 'p_min']].copy()
    ATFA_Min['elapsed'] = pd.to_timedelta(ATFA_Min['t_min_s'], unit='s')
    ATFA_Min = ATFA_Min.set_index('elapsed').sort_index().drop(columns='t_min_s')
    ATFA_Min.index.name = 'elapsed_time'

    # --- Build hourly (1H) max/min on a shared anchor so bins align ---
    hourly_max = resample_hourly(ATFA_Max, 'p_max', resam = resample_rule, anchor=anchor)
    hourly_min = resample_hourly(ATFA_Min, 'p_min', resam = resample_rule, anchor=anchor)

    ATFA_PAvg = (hourly_max['p_max_mean'] + hourly_min['p_min_mean']) / 2

    # --- Join and compute midpoint only when both exist ---
    hourly_mean = hourly_max.join(hourly_min, how='outer').sort_index()
    both = hourly_mean[['p_max_mean', 'p_min_mean']].notna().all(axis=1)
    hourly_mean['p_mid_mean'] = np.where(
        both,
        (hourly_mean['p_max_mean'] + hourly_mean['p_min_mean']) / 2,
        np.nan
    )

    hourly_mean['elapsed_days'] = hourly_mean.index / pd.Timedelta(days=1)

    return {
        'ATFA_Max': ATFA_Max,
        'ATFA_Min': ATFA_Min,
        'ATFA_PAvg': ATFA_PAvg,
        'hourly_max': hourly_max,
        'hourly_min': hourly_min,
        'hourly_mean': hourly_mean,
    }

def iqr_mean(g):
    s = pd.to_numeric(g, errors='coerce').dropna()
    if s.empty: return np.nan
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0: return s.mean()
    s = s[(s >= q1 - 1.5*iqr) & (s <= q3 + 1.5*iqr)]
    return s.mean()


def resample_hourly(shared_df, value_col, resam = '0.5h', anchor=pd.Timestamp('1970-01-01')):
    tmp = shared_df.copy()
    tmp = tmp.set_index(anchor + tmp.index)

    out = (tmp.resample(resam, origin=anchor, label='left', closed='left')
              .apply(iqr_mean)
              .rename(columns={value_col: f'{value_col}_mean'}))

    out.index = out.index - anchor
    out.index.name = 'elapsed_time'
    return out

def iqr_filter(series):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    return series[(series >= q1 - 1.5 * iqr) & (series <= q3 + 1.5 * iqr)]

def filter_and_average(df, freq='1h'):
    result_frames = []
    for col in df.columns:
        grouped = df[col].groupby(pd.Grouper(freq=freq))
        
        #For each group, filter outliers then take mean
        col_avg = grouped.apply(lambda g: iqr_filter(g).mean())
        col_avg.name = col  #Name the resulting Series
        result_frames.append(col_avg)
    return pd.concat(result_frames, axis=1)

#endregion
##########################################################################################
#region Time Conversion Utilities

def elapsed_days_to_iso(t0, days, *, utc=True, out="iso"):
    """
    Convert elapsed days (float) since t0 -> ISO datetime string (UTC by default).
    t0: pandas Timestamp / datetime-like
    days: float or array-like
    out: "iso" | "ts" (Timestamp) | "dt" (python datetime)
    """
    t0 = pd.Timestamp(t0)
    if utc:
        # Ensure t0 is timezone-aware UTC
        if t0.tzinfo is None:
            t0 = t0.tz_localize("UTC")
        else:
            t0 = t0.tz_convert("UTC")

    dt = t0 + pd.to_timedelta(days, unit="D")

    if out == "ts":
        return dt
    if out == "dt":
        return dt.to_pydatetime() if hasattr(dt, "to_pydatetime") else dt
    # out == "iso"
    if isinstance(dt, pd.Series):
        return dt.dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def iso_to_elapsed_days(t0, iso_dt, *, utc=True):
    """
    Convert ISO datetime (string or datetime-like) -> elapsed days since t0.
    Returns float days.
    """
    t0 = pd.Timestamp(t0)
    dt = pd.Timestamp(iso_dt)

    if utc:
        if t0.tzinfo is None:
            t0 = t0.tz_localize("UTC")
        else:
            t0 = t0.tz_convert("UTC")

        if dt.tzinfo is None:
            dt = dt.tz_localize("UTC")
        else:
            dt = dt.tz_convert("UTC")

    return (dt - t0) / pd.Timedelta(days=1)


def days_or_iso_to_other(t0, x, *, utc=True):
    """
    If x is numeric -> return ISO.
    If x is datetime/string -> return elapsed days.
    """
    if isinstance(x, (int, float, np.number)):
        return elapsed_days_to_iso(t0, float(x), utc=utc)
    else:
        return float(iso_to_elapsed_days(t0, x, utc=utc))

#endregion
##########################################################################################
##########################################################################################
#region Live Plotting Work
def get_new_data(col, last_time=None):
    query = {}
    if last_time is not None:
        query = {"time": {"$gt": last_time}}

    projection = {"_id": 0, "time": 1, "p1": 1, "p2": 1, "p3": 1}
    cursor = col.find(query, projection).sort("time", 1)
    df_new = pd.DataFrame.from_records(cursor)
    if not df_new.empty:
        df_new['time'] = pd.to_datetime(df_new['time'])
        df_new = df_new.set_index('time')
    return df_new

def init_plot():
    fig, ax = plt.subplots(figsize=(12, 4))
    line, = ax.plot([], [], linewidth=1.5)
    ax.set_xlabel("Elapsed time (days)")  # 1 day = 24 h
    ax.set_ylabel("Pressure (mbar)")
    ax.set_xlim(0, moving_window / 24)     # 24 h window -> 1 day on axis
    ax.set_ylim(0, 1)                     # temporary; will autoscale once data exists
    ax.grid(True)
    plt.tight_layout()
    return fig, ax, line

def get_new_data(col, last_time=None):
    if last_time is None:
        query = {}          # get everything on first call
    else:
        query = {"time": {"$gt": last_time}}

    projection = {"_id": 0, "time": 1, "p1": 1, "p2": 1, "p3": 1}
    cursor = col.find(query, projection).sort("time", 1)
    df = pd.DataFrame.from_records(cursor)

    if not df.empty:
        df['time'] = pd.to_datetime(df['time'])
        df.set_index('time', inplace=True)

    return df

def load_full_pendo_from_mongo(col, time_field="time", batch_size=50_000, chunk_docs=200_000):
    cursor = (col.find({}, {"_id": 0}, no_cursor_timeout=True)
                .sort(time_field, 1)
                .batch_size(batch_size))

    chunks = []
    buf = []

    try:
        for doc in cursor:
            buf.append(doc)
            if len(buf) >= chunk_docs:
                chunks.append(pd.DataFrame.from_records(buf))
                buf.clear()
        if buf:
            chunks.append(pd.DataFrame.from_records(buf))
    finally:
        cursor.close()

    df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()

    # Normalize to your CSV contract
    if time_field in df.columns:
        df = df.rename(columns={time_field: "Time"})

    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    df = df.dropna(subset=["Time"]).sort_values("Time")

    return df

#endregion
############################################################################################
#region Controller Interp
def flat_dataframe(df):
    extracted_variables = {}
    # list of column/field/category names
    column_names = [col for col in df.columns.tolist() if col not in ['_id', 'var_names']]
    # print(column_names)
    for col in column_names:
        cat = df[col]
        if isinstance(cat[min(cat.index.tolist())], dict):
            for key in cat[max(cat.index.tolist())].keys():
                var_name = f'{key}_{col}'
                extracted_variables[var_name] = extract_variable(df, col, key) 
        else:
            var_name = f'{col}'
            extracted_variables[var_name] = list(df[col])
    return extracted_variables

def extract_variable(df, category, key):
    """
    Extract a specific variable from nested dictionaries in a DataFrame column (catergory).
    """
    return [item[key] if isinstance(item, dict) and key in item else None for item in df[category]]

def convert_mongo_timestamp(df, column):
    df[column] = df[column].apply(
        lambda x: pd.to_datetime(x['$date']) if isinstance(x, dict) else pd.to_datetime(x))
    return df

#endregion
############################################################################################
#region Load MFCS
def load_reactor_data(MFCS_data_path):
    """Load reactor MFCS data"""
    
    def add_elapsed_time(df, time_col='PDatTime__'):
        df[time_col] = pd.to_datetime(df[time_col], format="%Y-%m-%d %I:%M:%S %p", errors='coerce')
        df = df.dropna(subset=[time_col])
        start_time = df[time_col].iloc[0]
        df['elapsed_days'] = (df[time_col] - start_time).dt.total_seconds() / 86400
        return df
    
    # Extract headers
    with open(MFCS_data_path, 'r', encoding='utf-8-sig') as f:
        header_line = f.readline().strip()
        type_line = f.readline().strip()
        unit_line = f.readline().strip()
    
    column_headers = header_line.split(';')
    column_types = type_line.split(';')
    column_units = unit_line.split(';')
    
    combined_headers = [
        f"{h}_{t}_{u}".replace(" ", "").replace('\ufeff', '') or f"Unnamed_{i}"
        for i, (h, t, u) in enumerate(zip(column_headers, column_types, column_units))
    ]
    print("Available columns:", combined_headers)
    
    # Load ID columns
    id_cols = ['BatchId', 'PDatTime']
    id_indices = [i for i, h in enumerate(column_headers) if h in id_cols]
    id_names = [combined_headers[i] for i in id_indices]
    
    id_chunks = []
    chunk_reader = pd.read_csv(
        MFCS_data_path, skiprows=1, sep=';', usecols=id_indices,
        names=id_names, header=None, chunksize=100000, low_memory=False
    )
    for chunk in chunk_reader:
        id_chunks.append(chunk)
    id_df = pd.concat(id_chunks, ignore_index=True)
    
    # Load temperature columns
    columns_of_interest = ['FWEIGHT_A_Value_g']
    
    merged_dataframe = [id_df]
    
    for i, col_name in enumerate(combined_headers):
        if col_name not in columns_of_interest:
            continue
        
        col_chunks = []
        try:
            chunk_reader = pd.read_csv(
                MFCS_data_path, skiprows=1, sep=';', usecols=[i],
                names=[col_name], header=None, chunksize=100000, low_memory=False
            )
            
            for chunk in chunk_reader:
                if not chunk[col_name].isnull().all():
                    col_chunks.append(chunk)
            
            if col_chunks:
                full_col = pd.concat(col_chunks, ignore_index=True)
                merged_dataframe.append(full_col)
                print(f"✓ Loaded {col_name}, shape: {full_col.shape}")
        
        except Exception as e:
            print(f"⚠️ Skipping column {i} ({col_name}): {e}")
    
    # Process data
    id_df = merged_dataframe[0].copy()
    signal_dfs = merged_dataframe[1:]
    final_dfs = {}
    
    for df in signal_dfs:
        col_name = df.columns[0]
        temp_df = pd.concat([id_df[['PDatTime__']], df], axis=1)
        temp_df[col_name] = pd.to_numeric(temp_df[col_name], errors='coerce')
        temp_df = temp_df.dropna(subset=[col_name])
        temp_df = add_elapsed_time(temp_df)
        final_dfs[col_name] = temp_df
    
    return final_dfs
#endregion
############################################################################################
#region Flowrates via MFCS
def Surge_Flowrate(data, runStart, resam='3h', event_rate_threshold=5, max_hold_bins=6):
    """
    event_rate_threshold: leniency knob, in mL/min (assuming 1 g = 1 mL), for
    how much the smoothed flowrate is allowed to change from one accepted
    reading to the next before it's treated as an event -- the surge vessel
    being dumped, or permeate being drawn off to a downstream process for a
    while -- rather than real filtration dynamics. This is a RELATIVE
    threshold checked against the last ACCEPTED flowrate, not a fixed
    absolute ceiling: the reference stays frozen at the pre-event value for
    as long as readings keep failing the check, so a withdrawal lasting many
    resample bins holds flat for its whole duration, not just its first
    instant. Lower = stricter (flags more), higher = more lenient.

    max_hold_bins: escape hatch, in resampled bins (independent of
    event_rate_threshold). A real event ends and the frozen reference should
    be allowed to reconnect with reality; without a limit, a reading that
    trips the threshold once (a genuine event, or just a noisy bin) freezes
    the reference forever, since every later reading -- even a totally
    legitimate one -- gets checked against that same increasingly stale
    value instead of where the flow actually is now. After max_hold_bins
    consecutive rejections, give up waiting and re-anchor last_good to the
    current (valid) reading, accepting it and resuming normal tracking from
    there. Set to None to restore the old indefinite-hold behavior.
    """
    dfs = []

    for k, df in data.items():
        df = df.copy()
        df["ElapsedTime_h"] = (df["PDatTime__"] - runStart).dt.total_seconds() / 3600.0
        df['elapsed_days'] = df["ElapsedTime_h"] / 24.0
        dfs.append(df)

    data = reduce(
        lambda left, right: pd.merge(
            left,
            right,
            on=["PDatTime__", "elapsed_days", "ElapsedTime_h"],
            how="outer"
        ),
        dfs
    ).sort_values("PDatTime__").reset_index(drop=True)

    value_col = [c for c in data.columns if c not in ("PDatTime__", "elapsed_days", "ElapsedTime_h")][0]

    # Smooth the raw weight trace BEFORE differentiating. Differentiating raw,
    # per-sample readings first divides load-cell noise by a tiny dt, blowing
    # it up to the same order as the true ~1 mL/min signal -- smoothing first
    # keeps that noise in check.
    weight_smoothed = data.set_index("PDatTime__")[value_col].resample(resam).mean()

    dt_min = weight_smoothed.index.to_series().diff().dt.total_seconds() / 60.0
    flowrate_raw = weight_smoothed.diff() / dt_min  # g/min ~= mL/min (assuming 1 g = 1 mL)

    # The vessel only ever fills from real permeate, so a negative reading is
    # never true flow. And rather than judging each reading against a fixed
    # ceiling, compare it to the last ACCEPTED flowrate: if it jumps by more
    # than event_rate_threshold, hold that last value instead of trusting it.
    # Because the reference doesn't move while readings are being held, this
    # stays flat through an entire sustained dump/withdrawal, however many
    # bins it spans, so cumulative permeate volume keeps accumulating
    # sensibly across it.
    cleaned = []
    last_good = np.nan
    hold_count = 0
    for val in flowrate_raw:
        if pd.isna(val) or val < 0:
            cleaned.append(last_good)
            hold_count += 1
            continue

        if np.isnan(last_good) or abs(val - last_good) <= event_rate_threshold:
            last_good = val
            cleaned.append(val)
            hold_count = 0
        else:
            hold_count += 1
            if max_hold_bins is not None and hold_count >= max_hold_bins:
                last_good = val
                cleaned.append(val)
                hold_count = 0
            else:
                cleaned.append(last_good)

    Flowrates_Smoothed = flowrate_raw.rename("Flowrate_Surge_Raw").reset_index()
    Flowrates_Smoothed["Flowrate_Surge_Cleaned"] = cleaned
    Flowrates_Smoothed["elapsed_days"] = (Flowrates_Smoothed["PDatTime__"] - runStart).dt.total_seconds() / 86400
    Flowrates_Smoothed["ElapsedTime_h"] = Flowrates_Smoothed["elapsed_days"] * 24

    return data, Flowrates_Smoothed

#endregion

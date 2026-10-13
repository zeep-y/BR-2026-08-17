from functools import reduce
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pymongo import MongoClient

#-----------------------------------------------------------------------------------------------------------------------------
#%%
#region Set Up

# Run identity
###################################################################################
# Noon Eastern on 8/26 -- matches the offline sample log's day-0 anchor
# (BR-20260817-Offline.xlsx timestamps are local Eastern, not UTC). Mongo
# timestamps are UTC (see SLIxSLSxMFCS_Logger_LS_Rev1.py's
# datetime.now(timezone.utc)) and get converted to Eastern below, in the Data
# Import region, before anything is compared against this. Using a real IANA
# zone rather than a fixed UTC+N offset means this stays correct across the
# EDT/EST daylight-saving transition without needing to be hand-adjusted.
runStart = pd.to_datetime("2026-08-26T12:00:00")
###################################################################################

# Mongo Connection & Data Source
###################################################################################
MONGO_URI = "mongodb://localhost:27017"
MONGO_DATABASE = "Reactor-Runs"
MONGO_COLLECTION = "BR-20260817-L-CHO-PermFlow"
###################################################################################

# Surge Weight -> Flowrate Settings
###################################################################################
SurgeResample = '0.25h'  #Resample rate for surge weight -> flowrate conversion
SurgeEventThreshold = 5   #mL/min relative-jump threshold before a reading is treated as a bump (see Surge_Flowrate)
SurgeMaxHoldBins = 6      #Max consecutive held bins before re-anchoring to a new reading (None = hold forever)
###################################################################################

# Pump Setpoint -> Flow Calibration
###################################################################################
# BDCU pump setpoint (%) -> expected flow rate (mL/min) calibration table.
# Values outside [2, 25.5]% are clamped to the nearest calibrated endpoint
# rather than extrapolated, since the calibration curve's behavior beyond
# the measured points is unknown.
PUMP_SETPOINT_CAL_PCT = [2, 4.5, 9, 14, 19, 25.5]
PUMP_SETPOINT_CAL_FLOW_ML_MIN = [0.5, 1, 2, 3, 4.2, 5.75]
PumpFlow_MinElapsed_h = 135  #Don't plot the pump-setpoint flow estimate before this many hours into the run
###################################################################################

# Membrane -> Flux
###################################################################################
MEMBRANE_AREA_M2 = 0.13  #ATF membrane area (m^2), used to convert flowrate to flux (LMH)
###################################################################################

#Loading/Plotting Variables
###################################################################################
size = (12, 6)   #plotsize
MA_Window = 1000  #moving average window (samples) applied to each flow sensor
#----
Plot_SLI = False          #Plot SLI-2000 flow sensor?
Plot_SLS = True          #Plot SLS-1500 flow sensor?
Plot_SurgeFlow = False    #Plot cleaned surge-vessel-derived flowrate?
Plot_PumpEst = True      #Plot estimated flow via pump setpoint calibration?
Plot_SurgeWeight = False #Plot raw surge vessel weight (right axis)?
###################################################################################

# X-axis start — matches Combined/BR-20260817-Combined-Pres-Flow-Rev1.py
###################################################################################
PLOT_FROM_STARTDATE = True  # True = x-axis starts at 0 (runStart, the official run start),
                             # showing any gap before the sensors' first reading.
                             # False = auto-scale to wherever the actual data begins.

TRIM_ELAPSED_DAYS = (0, 24)  # (start_day, end_day) window (elapsed days post-inoculation)
                                   # to trim every plot's x-axis to. Either side can be None,
                                   # and a given start_day overrides PLOT_FROM_STARTDATE's left=0:
                                   #   start of data through a specific day:  (None, 14)
                                   #   a specific day through the end of data: (5, None)
                                   #   a specific window:                      (5, 14)
###################################################################################

#endregion
#-----------------------------------------------------------------------------------------------------------------------------
#%%
#region Helper Funcs

"""Load reactor MFCS data"""
def load_mfcs_data(MFCS_data_path, MFCS_cols='FWEIGHT_A_Value_g'):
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
        f"{h}_{t}_{u}".replace(" ", "").replace('﻿', '') or f"Unnamed_{i}"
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
    columns_of_interest = MFCS_cols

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

def Surge_Flowrate(data, runStart, resam='3h', event_rate_threshold=5, max_hold_bins=6):
    """
    event_rate_threshold: leniency knob, in mL/min (assuming 1 g = 1 mL), for
    how much the smoothed flowrate is allowed to change from one accepted
    reading to the next before it's treated as an event -- most commonly the
    surge vessel getting physically bumped -- rather than real filtration
    dynamics. This is a RELATIVE threshold checked against the last ACCEPTED
    flowrate, not a fixed absolute ceiling: the reference stays frozen at the
    pre-event value for as long as readings keep failing the check, so a bump
    lasting many resample bins holds flat for its whole duration, not just
    its first instant. Lower = stricter (flags more), higher = more lenient.

    max_hold_bins: escape hatch, in resampled bins (independent of
    event_rate_threshold). Without a limit, a reading that trips the
    threshold once (a real event, or just a noisy bin) would freeze the
    reference forever, since every later reading -- even a legitimate one --
    gets checked against that same increasingly stale value. After
    max_hold_bins consecutive rejections, give up waiting and re-anchor to
    the current (valid) reading, resuming normal tracking from there. Set to
    None to restore indefinite-hold behavior.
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
    # per-sample readings first (as before) divides load-cell noise by a tiny
    # dt, blowing it up to the same order as the true ~1 mL/min signal -- no
    # amount of clipping/averaging after the fact recovers a clean signal from
    # that. Smoothing first, then differentiating, keeps the noise in check.
    weight_smoothed = data.set_index("PDatTime__")[value_col].resample(resam).mean()

    dt_min = weight_smoothed.index.to_series().diff().dt.total_seconds() / 60.0
    flowrate_raw = weight_smoothed.diff() / dt_min  # g/min ~= mL/min (assuming 1 g = 1 mL)

    # The vessel only ever fills from real permeate, so a negative reading is
    # never true flow. And rather than judging each reading against a fixed
    # ceiling, compare it to the last ACCEPTED flowrate: if it jumps by more
    # than event_rate_threshold (most likely the vessel getting bumped), hold
    # that last value instead of trusting it. Because the reference doesn't
    # move while readings are being held, this stays flat through the whole
    # bump, however many bins it spans.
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

def pump_setpoint_to_flow(setpoint_pct):
    return np.interp(setpoint_pct, PUMP_SETPOINT_CAL_PCT, PUMP_SETPOINT_CAL_FLOW_ML_MIN)

def days_since(index, start):
    # FlowSensor_Data's timestamps come from a Mongo export and are tz-aware
    # (UTC); PDatTime__ from the MFCS CSVs is tz-naive local time. Strip tz so
    # this doesn't blow up -- NOTE: this does NOT correct for a UTC/local
    # offset, so if the two clocks aren't already the same wall-clock time,
    # FlowSensor_Data will be visually misaligned on this axis.
    if getattr(index, "tz", None) is not None:
        index = index.tz_localize(None)
    return np.asarray((index - start).total_seconds() / 86400.0)

def apply_startdate_xlim(ax):
    """Matches Combined/BR-20260817-Combined-Pres-Flow-Rev1.py's apply_startdate_xlim."""
    left, right = TRIM_ELAPSED_DAYS
    if left is None and PLOT_FROM_STARTDATE:
        left = 0
    if left is not None or right is not None:
        ax.set_xlim(left=left, right=right)

#endregion
#-----------------------------------------------------------------------------------------------------------------------------
#%%
#region Data Import
# Weight and flow now arrive together in one Mongo document per sample (see
# SLIxMFCS_Logger_LS_Rev1.py), at a much higher rate than the old MFCS CSV
# export, so there's no separate MFCS import to do anymore.
mongo_client = MongoClient(MONGO_URI)
records = list(mongo_client[MONGO_DATABASE][MONGO_COLLECTION].find({}))
mongo_client.close()

FlowSensor_Data = pd.DataFrame(records)
FlowSensor_Data["_id"] = FlowSensor_Data["_id"].astype(str)
# Logged as datetime.now(timezone.utc) -- convert UTC -> Eastern (DST-aware),
# then drop the tz so it's a plain naive timestamp comparable to runStart.
FlowSensor_Data["time"] = (
    pd.to_datetime(FlowSensor_Data["time"], utc=True)
    .dt.tz_convert("America/New_York")
    .dt.tz_localize(None)
)
FlowSensor_Data = FlowSensor_Data.set_index("time").sort_index()
print(FlowSensor_Data.head())
#endregion
#-----------------------------------------------------------------------------------------------------------------------------
#%%
#region Surge Weight -> Flowrate
# Surge_Flowrate expects a dict of DataFrames shaped like load_mfcs_data's
# output (PDatTime__, <value column>, elapsed_days), so reshape the Mongo
# weight column to match rather than changing the helper itself.
weight_df = (
    FlowSensor_Data['surge_weight']
    .dropna()
    .reset_index()
    .rename(columns={'time': 'PDatTime__'})
)
SurgeWeight = {'surge_weight': weight_df}
RunStart = runStart  # fixed inoculation time, not the weight data's own start

#Converting Surge Weight to Flowrate
True_Plant, True_Smooth = Surge_Flowrate(
    SurgeWeight, RunStart, resam=SurgeResample,
    event_rate_threshold=SurgeEventThreshold, max_hold_bins=SurgeMaxHoldBins
)

surge_weight = weight_df.set_index('PDatTime__')['surge_weight']
#endregion
#-----------------------------------------------------------------------------------------------------------------------------
#%%
#region Derived Signals

#Moving average applied to each flow sensor (uL/min -> mL/min)
FlowSensor_Data['SLI_Moving_Average_Python'] = abs(FlowSensor_Data['sli_flow_uL_min'].rolling(window=MA_Window, min_periods=1).mean())
FlowSensor_Data['SLS_Moving_Average_Python'] = abs(FlowSensor_Data['sls_flow_uL_min'].rolling(window=MA_Window, min_periods=1).mean())

#Estimated flow via pump setpoint calibration curve
FlowSensor_Data['Pump_Estimated_Flow_mLmin'] = pump_setpoint_to_flow(FlowSensor_Data['permeate_pump_setpoint'])

#Elapsed time (days), used consistently as the x-axis for every series below
FlowSensor_Elapsed = days_since(FlowSensor_Data.index, RunStart)
SurgeWeight_Elapsed = days_since(surge_weight.index, RunStart)

#Pump-setpoint flow estimate is only meaningful once the pump has actually
#been ramped up and running for a while -- mask out everything before then
PumpFlow_Mask = FlowSensor_Elapsed >= (PumpFlow_MinElapsed_h / 24.0)
#endregion
#-----------------------------------------------------------------------------------------------------------------------------
#%%
#region Plot: Flows & Surge Weight
fig, ax1 = plt.subplots(figsize=(6,4))

if Plot_SLI:
    ax1.plot(FlowSensor_Elapsed, FlowSensor_Data['SLI_Moving_Average_Python']/1000,
              label='SLI Flow Sensor (mL/min)', color='purple', alpha=0.5)
if Plot_SLS:
    ax1.plot(FlowSensor_Elapsed, FlowSensor_Data['SLS_Moving_Average_Python']/1000,
              label='SLS Flow Sensor (mL/min)', color='orange', alpha=0.5)
if Plot_SurgeFlow:
    ax1.plot(True_Smooth['elapsed_days'], True_Smooth['Flowrate_Surge_Cleaned'],
              label='Surge Flowrate (mL/min)', color='red', alpha=0.7)
if Plot_PumpEst:
    ax1.plot(FlowSensor_Elapsed[PumpFlow_Mask], FlowSensor_Data['Pump_Estimated_Flow_mLmin'].to_numpy()[PumpFlow_Mask],
              label='Estimated Flow via Pump Setpoint (mL/min)', color='green', alpha=0.7)

ax1.set_xlabel('Days Post Inoculation')
ax1.set_ylabel('Flowrate (mL/min)')
ax1.set_ylim(2.5, 6.5)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = [], []

if Plot_SurgeWeight:
    ax2 = ax1.twinx()
    ax2.plot(SurgeWeight_Elapsed, surge_weight.values, label='Surge Weight', color='blue')
    ax2.set_ylabel('Weight (g)', color='blue')
    ax2.tick_params(axis='y', labelcolor='blue')
    ax2.set_ylim(0, 6000)
    lines2, labels2 = ax2.get_legend_handles_labels()

ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
plt.margins(x=0)
apply_startdate_xlim(ax1)

plt.title('Flows Over Time')
plt.tight_layout()
ax1.grid()
plt.show()

#endregion
#-----------------------------------------------------------------------------------------------------------------------------
#%%
#region Permeate Volume
# Cumulative permeate volume from the SLS flow sensor (mL/min), trapezoidally
# integrated over elapsed time from inoculation onward -- FlowSensor_Elapsed
# can start slightly before 0 depending on when the flow sensor first logged,
# so anything before that is excluded from the integral.
FlowIntegration_Mask = FlowSensor_Elapsed >= 0
t_days = FlowSensor_Elapsed[FlowIntegration_Mask]
t_min = t_days * 24 * 60
sls_flow_mLmin = (FlowSensor_Data['SLS_Moving_Average_Python'] / 1000).to_numpy()[FlowIntegration_Mask]

cumulative_volume_mL = np.concatenate((
    [0.0],
    np.cumsum(0.5 * (sls_flow_mLmin[1:] + sls_flow_mLmin[:-1]) * np.diff(t_min))
))

total_volume_L = cumulative_volume_mL[-1] / 1000
print(f"Estimated total permeate volume: {total_volume_L:.2f} L")

fig, ax = plt.subplots(figsize=size)
ax.plot(t_days, cumulative_volume_mL / 1000, color='steelblue')
ax.set_xlabel('Days Post Inoculation')
ax.set_ylabel('Cumulative Permeate Volume (L)')
ax.set_title('Estimated Cumulative Permeate Volume')
ax.margins(x=0)
apply_startdate_xlim(ax)
ax.set_ylim(bottom=0)
ax.grid()
plt.tight_layout()
plt.show()

#endregion
#-----------------------------------------------------------------------------------------------------------------------------
#%%
#region mAb Production Estimate
# Estimates cumulative mAb mass produced by integrating (SLS permeate flowrate)
# x (permeate mAb concentration) over time. Daily mAb concentration comes from
# the "Permeate - Sample Data" sheet of the offline workbook; concentration
# between sampled days is assumed to vary linearly (np.interp), held at 0
# before the first measured day and flat at the last measured value after the
# last sampled day.

# Hard-coded rather than derived from __file__: in a reused VS Code Interactive
# Window kernel, __file__ reflects whichever script last started that kernel
# (not necessarily this one), which silently resolves relative paths against
# the wrong directory.
RUN_ROOT = r"C:\Users\zeepu\OneDrive\Employment\Work\2022 - 2026 Latulippe Lab\Work\ATF Project\Reactor Runs\BR-2026-08-17"
OFFLINE_EXCEL_PATH = os.path.join(RUN_ROOT, "BR-20260817-Offline.xlsx")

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

MAB_CONC_COL = 'Average Permeate mAb concentration [mg/mL]'
mAb_df = read_excel_live(
    OFFLINE_EXCEL_PATH, sheet_name='Permeate - Sample Data', skiprows=1,
    usecols=['Date', 'Days Since Inoculation', MAB_CONC_COL]
)
mAb_df[MAB_CONC_COL] = pd.to_numeric(mAb_df[MAB_CONC_COL], errors='coerce')  # '#DIV/0!' -> NaN
mAb_df = mAb_df.dropna(subset=[MAB_CONC_COL]).sort_values('Days Since Inoculation')

mAb_days = mAb_df['Days Since Inoculation'].to_numpy()
mAb_conc = mAb_df[MAB_CONC_COL].to_numpy()  # mg/mL

def mAb_concentration(elapsed_days):
    conc = np.interp(elapsed_days, mAb_days, mAb_conc)
    conc[elapsed_days < mAb_days[0]] = 0.0
    return conc

# Reuses t_days / t_min / sls_flow_mLmin from the Permeate Volume region above.
mass_rate_mg_min = sls_flow_mLmin * mAb_concentration(t_days)  # mL/min * mg/mL = mg/min
cumulative_mAb_mg = np.concatenate((
    [0.0],
    np.cumsum(0.5 * (mass_rate_mg_min[1:] + mass_rate_mg_min[:-1]) * np.diff(t_min))
))

total_mAb_mg = cumulative_mAb_mg[-1]
print(f"Estimated total mAb produced: {total_mAb_mg:.1f} mg ({total_mAb_mg / 1000:.3f} g)")

fig, ax = plt.subplots(figsize=size)
ax.plot(t_days, cumulative_mAb_mg / 1000, color='darkviolet')
ax.set_xlabel('Days Post Inoculation')
ax.set_ylabel('Cumulative mAb Produced (g)')
ax.set_title('Estimated Cumulative mAb Production')
ax.margins(x=0)
apply_startdate_xlim(ax)
ax.set_ylim(bottom=0)
ax.grid()
plt.tight_layout()
plt.show()

#endregion
#-----------------------------------------------------------------------------------------------------------------------------
#%%
#region Presentation Plots
Pres_Plots = True
if Pres_Plots:
    from matplotlib import font_manager
    import glob

    # Register Poppins from the system and per-user Windows font folders so matplotlib can find it
    _font_dirs = [os.path.join(os.environ.get('WINDIR', r'C:\Windows'), 'Fonts'),
                  os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Microsoft', 'Windows', 'Fonts')]
    for _d in _font_dirs:
        for _f in glob.glob(os.path.join(_d, 'Poppins-*.ttf')):
            font_manager.fontManager.addfont(_f)

    _PFS = 20 #14 shared font size for ALL presentation figures - keep figures the same size so text matches on slides
    _PFIG = (8, 4)#(10, 6.5)#(10,6.5)  # shared figure size (same width as the pressure presentation figures)
    _PBW = 1.25  # shared border (axes frame + tick marks) line width for ALL presentation figures (matplotlib default is 0.8)
    _PXSTEP = 0.5  # spacing between x-axis tick labels in days; raise this if labels overlap

    def _inferno(n):
        """n distinct inferno colors, skipping the near-white yellow end so every line stays visible."""
        return plt.cm.inferno(np.linspace(0.1, 0.8, n))

    def _pres_xticks(ax):
        """x ticks every _PXSTEP days, skipping a tick on the left edge so it doesn't collide with the y-axis labels."""
        lo, hi = ax.get_xlim()
        ticks = np.arange(np.floor(lo / _PXSTEP) * _PXSTEP, hi + 1e-9, _PXSTEP)
        ax.set_xticks(ticks[ticks > lo + 1e-9])

    pres_xlim = (27, 28.7) #x-window in days, e.g. (5, 28); None = edge of the data

    with plt.rc_context({'font.family': 'Poppins',
                         'axes.linewidth': _PBW,         # border around each panel
                         'xtick.major.width': _PBW,      # tick marks match the border
                         'ytick.major.width': _PBW,
                         'figure.facecolor': 'none',     # area around the plots
                         'axes.facecolor': 'none',       # area inside each panel
                         'savefig.transparent': True}):  # keep it transparent when saving

        ################## Permeate Flowrate ###################
        c = _inferno(2)
        fig, ax = plt.subplots(figsize=_PFIG)
        ax.plot(FlowSensor_Elapsed, FlowSensor_Data['SLS_Moving_Average_Python']/1000,
                color=c[1], label='Flow Sensor')
        ax.plot(FlowSensor_Elapsed[PumpFlow_Mask], FlowSensor_Data['Pump_Estimated_Flow_mLmin'].to_numpy()[PumpFlow_Mask],
                color=c[0], label='Pump Setpoint')
        ax.set_xlabel('Days Post Inoculation', fontsize=_PFS)
        ax.set_ylabel('Flowrate (mL/min)', fontsize=_PFS)
        ax.tick_params(labelsize=_PFS)
        # ax.legend(loc='upper left', fontsize=_PFS-1)
        ax.margins(x=0)
        ax.set_xlim(*pres_xlim)
        ax.set_ylim(3, 6)
        _pres_xticks(ax)
        # Flux axis: mL/min * (60 min/h) / (1000 mL/L) / membrane area = L/(m^2*h)
        _mLmin_to_LMH = 60 / 1000 / MEMBRANE_AREA_M2
        ax_flux = ax.secondary_yaxis('right', functions=(lambda q: q * _mLmin_to_LMH,
                                                         lambda j: j / _mLmin_to_LMH))
        ax_flux.set_ylabel('Flux (LMH)', fontsize=_PFS)
        ax_flux.tick_params(labelsize=_PFS)
        plt.tight_layout()
        plt.show()

        ################## Cumulative mAb ###################
        fig, ax = plt.subplots(figsize=_PFIG)
        ax.plot(t_days, cumulative_mAb_mg / 1000, color=plt.cm.inferno(0.4))
        ax.set_xlabel('Days Post Inoculation', fontsize=_PFS)
        ax.set_ylabel('Cumulative mAb Produced (g)', fontsize=_PFS)
        ax.tick_params(labelsize=_PFS)
        ax.margins(x=0)
        ax.set_xlim(*pres_xlim)
        ax.set_ylim(bottom=0)
        _pres_xticks(ax)
        plt.tight_layout()
        plt.show()

#endregion

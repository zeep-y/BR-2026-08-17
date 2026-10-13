#%% Combined Pressure + Flow Dashboard — Rev1
# Imported Goods
# Bridges:
#   - Pressure/BR-20260817-Pres-Rev1.py  (PendoTech + XCell pressure, oscillation "bleaching")
#   - Flow/BR-20260817-Flow-Rev1.py      (SLI/SLS/Surge/Pump-estimate flow)
#
# Everything below is controlled by the toggles in the Set Up region — no code
# changes needed to turn a sensor/source/series on or off, same convention the
# two source scripts already use.
#
# Grids produced (each gated by its own SHOW_* toggle):
#   Grid A — Pressurize / Average / Exhaust, one row per enabled sensor (P1/P2/P3/TMP),
#            PendoTech + XCell overlaid within a row when both are toggled on
#            (TMP, like P1, has no XCell equivalent), optional Flow row
#            (or twin-axis overlay onto one row).
#   Grid B — Peak-to-Peak amplitude, same dynamic row layout as Grid A,
#            including the same Flow row/overlay option.
#   Grid C — Dedicated PendoTech-vs-XCell comparison (only meaningful for P2/P3,
#            since XCell has no P1 equivalent): one Average-overlay figure per
#            sensor, plus one combined Peak-to-Peak overlay figure.

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pymongo import MongoClient

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "Pressure"))
import MidStrFuncs_v3 as MSF

# ═══════════════════════════════════════════════════════════════════════════════
#%% Set Up
#region Set Up

# Run identity / swap handling (mirrors Pressure/BR-20260817-Pres-Rev1.py)
###################################################################################
runStart     = pd.to_datetime("2026-08-26T17:00:00")  # start of run, UTC(+5h) clock
Did_Swap     = False       # did the ATFs get swapped mid-run?
Primary_ATF  = 'B'         # which ATF was primary at the start of the run
runSwap      = pd.to_datetime("2026-02-16T19:17:00")   # when the swap happened (if Did_Swap)
timenow      = pd.to_datetime("now")

MONGO_URI          = "mongodb://localhost:27017"
MONGO_DATABASE     = "Reactor-Runs"
MONGO_COL_PRESSURE = "BR-20260817-L-CHO-Pendocell"
MONGO_COL_FLOW     = "BR-20260817-L-CHO-PermFlow"
###################################################################################

# Sensor rows — turn a whole ATF pressure sensor's row off in every grid
###################################################################################
PLOT_P1  = True   # PendoTech P1 (reactor side; no XCell equivalent)
PLOT_P2  = True   # PendoTech + XCell P2
PLOT_P3  = True   # PendoTech + XCell P3
PLOT_TMP = False  # PendoTech TMP = (P1+P2)/2 - P3; no XCell equivalent
###################################################################################

# Data-source toggles — apply across every grid/plot below
###################################################################################
PLOT_PENDO       = True   # include PendoTech (oscillation-bleached) data at all
PLOT_PENDO_STEPS = True   # PendoTech: show Pressurize+Exhaust steps (False = Average line only)

PLOT_XCELL       = False   # include XCell (controller-reported) data at all — P2/P3 only
PLOT_XCELL_STEPS = False   # XCell: show Pressurize+Exhaust steps (False = Average line only)
###################################################################################

# Flow — which series, and how it's placed relative to the pressure grid
###################################################################################
PLOT_FLOW_SLI          = False    # SLI-2000 flow sensor
PLOT_FLOW_SLS          = True    # SLS-1500 flow sensor
PLOT_FLOW_SURGE        = False    # cleaned surge-vessel-derived flowrate
PLOT_FLOW_PUMPEST      = True    # estimated flow via pump setpoint calibration
PLOT_FLOW_SURGE_WEIGHT = False   # raw surge vessel weight, right axis (only in 'separate' mode)

FLOW_MODE = 'separate'   # 'separate' = its own row in Grid A | 'overlay' = twin y-axis on one sensor's row | 'off' = not shown
FLOW_OVERLAY_TARGET = 'P3'   # which sensor row's axes to attach the flow twin-axis to, when FLOW_MODE == 'overlay'
FLOW_YLIM = (2.5,6)   # (bottom, top) in mL/min to clamp the flow y-axis, e.g. (0, 3). None = auto-scale.
                   # Either side can be None to leave it automatic, e.g. (None, 3) or (1, None).
###################################################################################

# Which grids to build
###################################################################################
SHOW_MAIN_GRID          = True   # Grid A: Pressurize / Average / Exhaust
SHOW_PEAK_GRID          = True   # Grid B: Peak-to-Peak amplitude
SHOW_XCELL_PENDO_OVERLAY = True  # Grid C: dedicated PendoTech-vs-XCell comparison (P2/P3 only)
###################################################################################

size = (12, 12)   # base figure width, height-per-row for the grids

# X-axis start — matches the original "All" grid's plt.xlim(left=0)
###################################################################################
PLOT_FROM_STARTDATE = True   # True = x-axis starts at 0 (runStart, the official run start),
                              # showing any gap before the sensors' first reading.
                              # False = auto-scale to wherever the actual data begins.

TRIM_ELAPSED_DAYS = (22, 28.9)   # (start_day, end_day) window (elapsed days post-inoculation)
                                    # to trim every grid's x-axis to. Either side can be None,
                                    # and a given start_day overrides PLOT_FROM_STARTDATE's left=0:
                                    #   start of data through a specific day:  (None, 14)
                                    #   a specific day through the end of data: (5, None)
                                    #   a specific window:                      (5, 14)
###################################################################################

#endregion
# ═══════════════════════════════════════════════════════════════════════════════
#%% Colors (kept consistent with the source scripts' established conventions)
#region Colors
# P1 has no second instrument to compare against, so linestyle encodes step-type
# (dashed=Pressurize, solid=Average, dashdot=Exhaust) the same way the original
# "All" grid in BR-20260817-Pres-Rev1.py did.
#
# P2/P3 have both PendoTech and XCell, so linestyle is reserved for instrument
# (solid=PendoTech, dashed=XCell) and color instead encodes step-type — the same
# convention BR-20260817-Pres-Rev1.py's P_XCell overlay block already used.
SENSOR_COLORS = {
    'P1':  dict(pressurize='#49644E', average='#8BA988', exhaust='#312E06'),
    'P2':  dict(pressurize='dodgerblue', average='cyan',  exhaust='blue'),
    'P3':  dict(pressurize='indianred',  average='red',   exhaust='salmon'),
    'TMP': dict(pressurize='rebeccapurple', average='violet', exhaust='plum'),
}
SENSOR_PEAK_COLOR = {'P1': 'olive', 'P2': 'teal', 'P3': 'crimson', 'TMP': 'indigo'}
XCELL_COLS = {
    'P2': ('ATF-P2-Average-Pressure', 'ATF-P2-Average-Exhaust'),
    'P3': ('ATF-P3-Average-Pressure', 'ATF-P3-Average-Exhaust'),
}
#endregion
# ═══════════════════════════════════════════════════════════════════════════════
#%% Data Import — Pressure (PendoTech + XCell)
#region Data Import: Pressure
with MongoClient(MONGO_URI) as mongo_client:
    db = mongo_client.get_database(MONGO_DATABASE)
    col = db.get_collection(MONGO_COL_PRESSURE)
    cursor = col.find(
        {}, {"_id": 0, "time": 1,
             "Pendo_P1": 1, "Pendo_P2": 1, "Pendo_P3": 1,
             "ATF-A-P2-Average-Pressure": 1, "ATF-A-P2-Average-Exhaust": 1,
             "ATF-A-P3-Average-Pressure": 1, "ATF-A-P3-Average-Exhaust": 1,
             "ATF-B-P2-Average-Pressure": 1, "ATF-B-P2-Average-Exhaust": 1,
             "ATF-B-P3-Average-Pressure": 1, "ATF-B-P3-Average-Exhaust": 1,
             }
    ).sort("time", 1)
    data = list(cursor)
    print("Pressure documents loaded:", len(data))
    Pendocell = pd.DataFrame(data)
    Pendocell['time'] = pd.to_datetime(Pendocell['time'])
    Pendocell = Pendocell.set_index('time')

Pendocell['Time_s'] = (Pendocell.index - runStart).total_seconds()
Pendocell['elapsed_days'] = Pendocell['Time_s'] / (24 * 3600)
t0 = Pendocell.index[0]

# TMP = (P1+P2)/2 - P3, same definition as Pressure/BR-20260817-Pres-Rev1.py
PendoTMP = (Pendocell['Pendo_P1'] + Pendocell['Pendo_P2']) / 2 - Pendocell['Pendo_P3']
#endregion
# ─────────────────────────────────────────────────────────────────────────────
#%% Data Import — Flow
#region Data Import: Flow
mongo_client = MongoClient(MONGO_URI)
flow_records = list(mongo_client[MONGO_DATABASE][MONGO_COL_FLOW].find({}))
mongo_client.close()

FlowSensor_Data = pd.DataFrame(flow_records)
FlowSensor_Data["_id"] = FlowSensor_Data["_id"].astype(str)
FlowSensor_Data["time"] = pd.to_datetime(FlowSensor_Data["time"])
FlowSensor_Data = FlowSensor_Data.set_index("time").sort_index()
#endregion
# ═══════════════════════════════════════════════════════════════════════════════
#%% Processing — XCell (ATF A/B swap handling)
#region Processing: XCell swap
# Same logic as BR-20260817-Pres-Rev1.py: fold ATF-A-/ATF-B- prefixed columns
# down to generic ATF- columns, splitting on the swap date if one happened.
if Did_Swap:
    pre = Pendocell[Pendocell.index < runSwap]
    post = Pendocell[Pendocell.index >= runSwap]
    if Primary_ATF == 'A':
        pre_swap_ATF, post_swap_ATF = pre.filter(regex=r'ATF-A-'), post.filter(regex=r'ATF-B-')
    else:
        pre_swap_ATF, post_swap_ATF = pre.filter(regex=r'ATF-B-'), post.filter(regex=r'ATF-A-')
    pre_swap_ATF.columns  = pre_swap_ATF.columns.str.replace(r'^ATF-[AB]-', 'ATF-', regex=True)
    post_swap_ATF.columns = post_swap_ATF.columns.str.replace(r'^ATF-[AB]-', 'ATF-', regex=True)
    pre_swap_ATF  = pre_swap_ATF.loc[pre_swap_ATF.notna().any(axis=1)]
    post_swap_ATF = post_swap_ATF.loc[post_swap_ATF.notna().any(axis=1)]
    XPell = pd.concat([pre_swap_ATF, post_swap_ATF], axis=0).sort_index()
else:
    prefix = 'ATF-A-' if Primary_ATF == 'A' else 'ATF-B-'
    XPell = Pendocell.filter(regex=prefix)
    XPell.columns = XPell.columns.str.replace(r'^ATF-[AB]-', 'ATF-', regex=True)

swap_date = ((runSwap - runStart).total_seconds() / (24 * 3600)) if Did_Swap else None
#endregion
# ─────────────────────────────────────────────────────────────────────────────
#%% Processing — PendoTech bleaching (oscillation peak/trough detection)
#region Processing: PendoTech bleaching
def bleach(series):
    results = MSF.analyze_oscillations(time=Pendocell.index.tz_localize(None), pressure=series,
                                       x_units='days', ref_time=runStart, plot=False)
    tbl = MSF.build_time_index(results, resample_rule='1h')
    hmean = tbl['hourly_mean']
    diff = hmean['p_max_mean'] - hmean['p_min_mean']
    return hmean, diff

HMEAN, DIFF_PENDO = {}, {}
if PLOT_P1 and PLOT_PENDO:
    HMEAN['P1'], DIFF_PENDO['P1'] = bleach(Pendocell['Pendo_P1'])
if PLOT_P2 and PLOT_PENDO:
    HMEAN['P2'], DIFF_PENDO['P2'] = bleach(Pendocell['Pendo_P2'])
if PLOT_P3 and PLOT_PENDO:
    HMEAN['P3'], DIFF_PENDO['P3'] = bleach(Pendocell['Pendo_P3'])
if PLOT_TMP and PLOT_PENDO:
    HMEAN['TMP'], DIFF_PENDO['TMP'] = bleach(PendoTMP)
#endregion
# ─────────────────────────────────────────────────────────────────────────────
#%% Processing — XCell cleaning (hourly IQR-filtered mean)
#region Processing: XCell cleaning
XCELL_AVG, DIFF_XCELL = {}, {}
if PLOT_XCELL and (PLOT_P2 or PLOT_P3):
    XPell_Clean = MSF.filter_and_average(XPell)
    XPell_Clean_Elapsed = (XPell_Clean.index - runStart) / pd.Timedelta(days=1)
    if PLOT_P2:
        XCELL_AVG['P2'] = (XPell_Clean['ATF-P2-Average-Exhaust'] + XPell_Clean['ATF-P2-Average-Pressure']) / 2
        DIFF_XCELL['P2'] = XPell_Clean['ATF-P2-Average-Pressure'] - XPell_Clean['ATF-P2-Average-Exhaust']
    if PLOT_P3:
        XCELL_AVG['P3'] = (XPell_Clean['ATF-P3-Average-Exhaust'] + XPell_Clean['ATF-P3-Average-Pressure']) / 2
        DIFF_XCELL['P3'] = XPell_Clean['ATF-P3-Average-Pressure'] - XPell_Clean['ATF-P3-Average-Exhaust']
#endregion
# ─────────────────────────────────────────────────────────────────────────────
#%% Processing — Flow derived signals
#region Processing: Flow
MA_Window = 1000  # moving average window (samples) applied to each flow sensor

# Same shared runStart as the pressure data, NOT the flow script's own
# weight-derived start, so every grid row lines up on one x-axis.
RunStart = runStart

weight_df = (FlowSensor_Data['surge_weight'].dropna().reset_index()
             .rename(columns={'time': 'PDatTime__'}))
SurgeWeight = {'surge_weight': weight_df}

SurgeResample = '0.025h'
SurgeEventThreshold = 5
SurgeMaxHoldBins = 6
_, True_Smooth = MSF.Surge_Flowrate(SurgeWeight, RunStart, resam=SurgeResample,
                                    event_rate_threshold=SurgeEventThreshold,
                                    max_hold_bins=SurgeMaxHoldBins)
surge_weight = weight_df.set_index('PDatTime__')['surge_weight']

PUMP_SETPOINT_CAL_PCT = [2, 4.5, 9, 14, 19, 25.5]
PUMP_SETPOINT_CAL_FLOW_ML_MIN = [0.5, 1, 2, 3, 4.2, 5.75]
PumpFlow_MinElapsed_h = 5.5 * 24  # pump estimate isn't meaningful before day 5.5

def pump_setpoint_to_flow(setpoint_pct):
    return np.interp(setpoint_pct, PUMP_SETPOINT_CAL_PCT, PUMP_SETPOINT_CAL_FLOW_ML_MIN)

def days_since(index, start):
    if getattr(index, "tz", None) is not None:
        index = index.tz_localize(None)
    return np.asarray((index - start).total_seconds() / 86400.0)

FlowSensor_Data['SLI_Moving_Average_Python'] = abs(FlowSensor_Data['sli_flow_uL_min'].rolling(window=MA_Window, min_periods=1).mean())
FlowSensor_Data['SLS_Moving_Average_Python'] = abs(FlowSensor_Data['sls_flow_uL_min'].rolling(window=MA_Window, min_periods=1).mean())
FlowSensor_Data['Pump_Estimated_Flow_mLmin'] = pump_setpoint_to_flow(FlowSensor_Data['permeate_pump_setpoint'])

FlowSensor_Elapsed = days_since(FlowSensor_Data.index, RunStart)
SurgeWeight_Elapsed = days_since(surge_weight.index, RunStart)
PumpFlow_Mask = FlowSensor_Elapsed >= (PumpFlow_MinElapsed_h / 24.0)
#endregion
# ═══════════════════════════════════════════════════════════════════════════════
#%% Drawing helpers
#region Drawing helpers
def active_sensors():
    rows = []
    if PLOT_P1: rows.append('P1')
    if PLOT_P2: rows.append('P2')
    if PLOT_P3: rows.append('P3')
    if PLOT_TMP: rows.append('TMP')
    return rows

def draw_pressure_row(ax, sensor):
    """Pressurize / Average / Exhaust for one sensor row (Grid A)."""
    col = SENSOR_COLORS[sensor]
    if sensor in ('P1', 'TMP'):
        # No XCell equivalent, so linestyle/color encode step-type only.
        if PLOT_PENDO and sensor in HMEAN:
            h = HMEAN[sensor]
            if PLOT_PENDO_STEPS:
                ax.plot(h['elapsed_days'], h['p_max_mean'], linestyle='-', color=col['pressurize'], label=f'{sensor} Pressurize')
                ax.plot(h['elapsed_days'], h['p_min_mean'], linestyle='-', color=col['exhaust'],    label=f'{sensor} Exhaust')
            ax.plot(h['elapsed_days'], h['p_mid_mean'], linestyle='-', color=col['average'], label=f'{sensor} Average')
        return
    # P2 / P3: color = step-type, linestyle = instrument (solid=PendoTech, dashed=XCell)
    if PLOT_PENDO and sensor in HMEAN:
        h = HMEAN[sensor]
        if PLOT_PENDO_STEPS:
            ax.plot(h['elapsed_days'], h['p_max_mean'], linestyle='-', color=col['pressurize'], label=f'{sensor} Pressurize (Pendo)')
            ax.plot(h['elapsed_days'], h['p_min_mean'], linestyle='-', color=col['exhaust'],    label=f'{sensor} Exhaust (Pendo)')
        ax.plot(h['elapsed_days'], h['p_mid_mean'], linestyle='-', color=col['average'], label=f'{sensor} Average (Pendo)')
    if PLOT_XCELL and sensor in XCELL_AVG:
        pres_c, exh_c = XCELL_COLS[sensor]
        if PLOT_XCELL_STEPS:
            ax.plot(XPell_Clean_Elapsed, XPell_Clean[pres_c], linestyle='--', color=col['pressurize'], label=f'{sensor} Pressurize (XCell)')
            ax.plot(XPell_Clean_Elapsed, XPell_Clean[exh_c],  linestyle='--', color=col['exhaust'],    label=f'{sensor} Exhaust (XCell)')
        ax.plot(XPell_Clean_Elapsed, XCELL_AVG[sensor], linestyle='--', color=col['average'], label=f'{sensor} Average (XCell)')

def draw_peak_row(ax, sensor):
    """Peak-to-peak amplitude for one sensor row (Grid B)."""
    peakcol = SENSOR_PEAK_COLOR[sensor]
    if PLOT_PENDO and sensor in DIFF_PENDO:
        ax.plot(HMEAN[sensor]['elapsed_days'], DIFF_PENDO[sensor], linestyle='-', color=peakcol, label=f'{sensor} Peak-to-Peak (Pendo)')
    if PLOT_XCELL and sensor in DIFF_XCELL:
        ax.plot(XPell_Clean_Elapsed, DIFF_XCELL[sensor], linestyle='--', color=peakcol, label=f'{sensor} Peak-to-Peak (XCell)')

def draw_flow(ax):
    if PLOT_FLOW_SURGE:
        ax.plot(True_Smooth['elapsed_days'], True_Smooth['Flowrate_Surge_Cleaned'],
                color='red', alpha=0.5, label='Surge Flowrate (mL/min)')
    if PLOT_FLOW_SLI:
        ax.plot(FlowSensor_Elapsed, FlowSensor_Data['SLI_Moving_Average_Python'] / 1000,
                color='purple', alpha=0.7, label='SLI Flow (mL/min)')
    if PLOT_FLOW_SLS:
        ax.plot(FlowSensor_Elapsed, FlowSensor_Data['SLS_Moving_Average_Python'] / 1000,
                color='orange', alpha=0.7, label='SLS Flow (mL/min)')
    if PLOT_FLOW_PUMPEST:
        ax.plot(FlowSensor_Elapsed[PumpFlow_Mask], FlowSensor_Data['Pump_Estimated_Flow_mLmin'].to_numpy()[PumpFlow_Mask],
                color='green', alpha=0.7, label='Pump-Est Flow (mL/min)')
    ax.set_ylabel('Flowrate (mL/min)')
    if FLOW_YLIM is not None:
        ax.set_ylim(bottom=FLOW_YLIM[0], top=FLOW_YLIM[1])

def any_flow_series():
    return any([PLOT_FLOW_SLI, PLOT_FLOW_SLS, PLOT_FLOW_SURGE, PLOT_FLOW_PUMPEST])

def flow_extra_rows():
    """Extra grid rows needed for a separate Flow row (0 or 1) — call before
    plt.subplots() so the figure is sized to fit it."""
    return 1 if (FLOW_MODE == 'separate' and any_flow_series()) else 0

def attach_flow(axes, sensors, legend_axes, surge_weight_allowed=False):
    """Draws Flow per FLOW_MODE: 'overlay' twin-axes onto FLOW_OVERLAY_TARGET's
    row, or 'separate' onto the last (pre-sized) row of axes. No-op if 'off' or
    no flow series are toggled on. Shared by Grid A and Grid B."""
    if not any_flow_series():
        return
    if FLOW_MODE == 'overlay':
        for i, sensor in enumerate(sensors):
            if sensor == FLOW_OVERLAY_TARGET:
                axf = axes[i].twinx()
                draw_flow(axf)
                legend_axes.append(axf)
    elif FLOW_MODE == 'separate':
        draw_flow(axes[-1])
        axes[-1].grid(alpha=0.3)
        if surge_weight_allowed and PLOT_FLOW_SURGE_WEIGHT:
            axw = axes[-1].twinx()
            axw.plot(SurgeWeight_Elapsed, surge_weight.values, color='blue', label='Surge Weight (g)')
            axw.set_ylabel('Weight (g)', color='blue')
            axw.tick_params(axis='y', labelcolor='blue')
            legend_axes.append(axw)

def add_swap_line(fig, axes):
    """ATF-swap marker spanning every row, drawn in figure coordinates so it
    crosses the gaps between subplots too (see BR-20260817-Pres-Rev1.py)."""
    if not Did_Swap or swap_date is None:
        return
    x_disp = axes[0].transData.transform((swap_date, 0))[0]
    x_fig = fig.transFigure.inverted().transform((x_disp, 0))[0]
    y_top = axes[0].get_position().y1
    y_bot = axes[-1].get_position().y0
    line = plt.Line2D([x_fig, x_fig], [y_bot, y_top], transform=fig.transFigure,
                       color='black', linestyle='--', linewidth=1.5)
    fig.add_artist(line)

def apply_startdate_xlim(ax):
    """With sharex=True this only needs calling on one axis in a grid; for a
    standalone single-axis plot (Grid C) call it on that plot's own ax."""
    left, right = TRIM_ELAPSED_DAYS
    if left is None and PLOT_FROM_STARTDATE:
        left = 0
    if left is not None or right is not None:
        ax.set_xlim(left=left, right=right)

def combined_legend(fig, axes_list, anchor=0.9):
    handles, labels = [], []
    for ax in axes_list:
        h, l = ax.get_legend_handles_labels()
        handles += h; labels += l
    fig.legend(handles, labels, loc='center left', bbox_to_anchor=(anchor, 0.5), fontsize=9)
#endregion
# ═══════════════════════════════════════════════════════════════════════════════
#%% Grid A — Pressurize / Average / Exhaust
#region Grid A
if SHOW_MAIN_GRID:
    sensors = active_sensors()
    n = len(sensors) + flow_extra_rows()

    if n == 0:
        print("Grid A: nothing toggled on, skipping.")
    else:
        fig, axes = plt.subplots(n, 1, figsize=(size[0], 2.6 * n), sharex=True)
        axes = np.atleast_1d(axes)
        legend_axes = list(axes)

        for i, sensor in enumerate(sensors):
            draw_pressure_row(axes[i], sensor)
            axes[i].set_ylabel('Pressure (mbar)')
            axes[i].set_title(sensor, loc='left', fontsize=10, color='gray')
            axes[i].grid(alpha=0.3)

        attach_flow(axes, sensors, legend_axes, surge_weight_allowed=True)

        axes[-1].set_xlabel('Days Post Inoculation')
        for ax in axes:
            ax.margins(x=0)
        apply_startdate_xlim(axes[0])
        combined_legend(fig, legend_axes)
        add_swap_line(fig, axes)
        fig.suptitle('ATF Pressure Profile' + (' and Permeate Flowrate' if (FLOW_MODE != 'off' and any_flow_series()) else ''))
        plt.tight_layout(rect=[0, 0, 0.86, 1])
        plt.show()
#endregion
# ─────────────────────────────────────────────────────────────────────────────
#%% Grid B — Peak-to-Peak amplitude
#region Grid B
if SHOW_PEAK_GRID:
    sensors = active_sensors()
    n = len(sensors) + flow_extra_rows()

    if n == 0:
        print("Grid B: nothing toggled on, skipping.")
    else:
        fig, axes = plt.subplots(n, 1, figsize=(size[0], 2.6 * n), sharex=True)
        axes = np.atleast_1d(axes)
        legend_axes = list(axes)

        for i, sensor in enumerate(sensors):
            draw_peak_row(axes[i], sensor)
            axes[i].set_ylabel('Peak-to-Peak (mbar)')
            axes[i].set_title(sensor, loc='left', fontsize=10, color='gray')
            axes[i].grid(alpha=0.3)

        # Surge weight (right-axis raw weight) doesn't have a peak-to-peak
        # analog, so it's not offered on this grid even in 'separate' mode.
        attach_flow(axes, sensors, legend_axes, surge_weight_allowed=False)

        axes[-1].set_xlabel('Days Post Inoculation')
        for ax in axes:
            ax.margins(x=0)
        apply_startdate_xlim(axes[0])
        combined_legend(fig, legend_axes)
        add_swap_line(fig, axes)
        fig.suptitle('Peak-to-Peak Pressure Amplitude' + (' + Flow' if (FLOW_MODE != 'off' and any_flow_series()) else ''))
        plt.tight_layout(rect=[0, 0, 0.86, 1])
        plt.show()
#endregion
# ─────────────────────────────────────────────────────────────────────────────
#%% Grid C — dedicated PendoTech vs XCell comparison (P2/P3 only)
#region Grid C
if SHOW_XCELL_PENDO_OVERLAY and PLOT_PENDO and PLOT_XCELL:
    overlay_sensors = [s for s in ('P2', 'P3') if s in active_sensors() and s in HMEAN and s in XCELL_AVG]

    for sensor in overlay_sensors:
        col = SENSOR_COLORS[sensor]
        pres_c, exh_c = XCELL_COLS[sensor]
        h = HMEAN[sensor]

        fig, ax = plt.subplots(figsize=size)
        ax.plot(h['elapsed_days'], h['p_max_mean'], color=col['pressurize'], label=f'PendoTech {sensor} Pressurize')
        ax.plot(h['elapsed_days'], h['p_mid_mean'], color=col['average'],    label=f'PendoTech {sensor} Average')
        ax.plot(h['elapsed_days'], h['p_min_mean'], color=col['exhaust'],    label=f'PendoTech {sensor} Exhaust')
        ax.plot(XPell_Clean_Elapsed, XPell_Clean[pres_c],  color=col['pressurize'], linestyle='--', label=f'XCell {sensor} Pressurize')
        ax.plot(XPell_Clean_Elapsed, XCELL_AVG[sensor],    color=col['average'],    linestyle='--', label=f'XCell {sensor} Average')
        ax.plot(XPell_Clean_Elapsed, XPell_Clean[exh_c],   color=col['exhaust'],    linestyle='--', label=f'XCell {sensor} Exhaust')
        ax.set_xlabel('Days Post Inoculation'); ax.set_ylabel('Pressure (mbar)')
        if Did_Swap:
            ax.axvline(x=swap_date, color='black', linestyle='--', linewidth=1.5, label='ATF Swap')
        ax.legend(loc='upper left'); ax.grid(True); ax.margins(x=0)
        apply_startdate_xlim(ax)
        ax.set_title(f'PendoTech vs XCell — {sensor} Pressure Overlay')
        plt.tight_layout(); plt.show()

    if overlay_sensors:
        fig, ax = plt.subplots(figsize=size)
        for sensor in overlay_sensors:
            peakcol = SENSOR_PEAK_COLOR[sensor]
            ax.plot(HMEAN[sensor]['elapsed_days'], DIFF_PENDO[sensor], color=peakcol, label=f'PendoTech {sensor}')
            ax.plot(XPell_Clean_Elapsed, DIFF_XCELL[sensor], color=peakcol, linestyle='--', label=f'XCell {sensor}')
        ax.set_xlabel('Days Post Inoculation'); ax.set_ylabel('Peak-to-Peak (mbar)')
        if Did_Swap:
            ax.axvline(x=swap_date, color='black', linestyle='--', linewidth=1.5, label='ATF Swap')
        ax.legend(loc='upper left'); ax.grid(True); ax.margins(x=0)
        apply_startdate_xlim(ax)
        ax.set_title('PendoTech vs XCell — Peak-to-Peak Overlay')
        plt.tight_layout(); plt.show()
#endregion

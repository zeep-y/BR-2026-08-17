import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pymongo import MongoClient

# Categorical colors (fixed per sensor across every plot) + a neutral reference-line color.
SLI_COLOR = "#02bc1b"
SLS_COLOR = "#070200"
REF_LINE_COLOR = "#820000"

# Manufacturer accuracy specs (medium H2O, 23°C), from the SLI and SLS-1500 datasheets:
# accuracy is "X% of measured value OR Y% of full scale, whichever error is larger."
SLI_FULL_SCALE_ML_MIN = 5.0    # SLI-2000, H2O full scale = 5000 µL/min
SLI_ACCURACY_PCT_MV = 5.0
SLI_ACCURACY_PCT_FS = 0.2

SLS_FULL_SCALE_ML_MIN = 40.0   # SLS-1500, H2O full scale = 40 mL/min
SLS_ACCURACY_PCT_MV = 5.0
SLS_ACCURACY_PCT_FS = 

#---------------------------------------------------------------------------------------------------------------------
#region Helper Funcs
def accuracy_band_pct(flow_mL_min, full_scale_mL_min, pct_of_mv, pct_of_fs):
    """Manufacturer accuracy spec expressed as a %-of-reading envelope, following the
    datasheet's 'whichever error is larger' rule: a flat %-of-measured-value term vs. a
    %-of-full-scale term (a fixed absolute error) that grows as a percentage of the
    reading once flow drops below the crossover point."""
    flow = np.abs(np.asarray(flow_mL_min, dtype=float))
    pct_from_fs = (pct_of_fs / 100 * full_scale_mL_min) / flow * 100
    return np.maximum(pct_of_mv, pct_from_fs)
def linfit_flowrate(elapsed_min, weight_g):
    """Fit surge vessel weight (g) vs elapsed time (min) with a line. The slope is the
    gravimetric flowrate (mL/min, assuming 1 g = 1 mL); the slope's standard error is
    returned as its uncertainty, since point-to-point differencing of the raw weight
    signal is too noisy to use directly as an error bar."""
    n = len(elapsed_min)
    if n < 2:
        return np.nan, np.nan

    slope, intercept = np.polyfit(elapsed_min, weight_g, 1)
    dof = n - 2
    if dof <= 0:
        return slope, np.nan

    residuals = weight_g - (slope * elapsed_min + intercept)
    mse = np.sum(residuals ** 2) / dof
    sxx = np.sum((elapsed_min - elapsed_min.mean()) ** 2)
    slope_se = np.sqrt(mse / sxx) if sxx > 0 else np.nan

    return slope, slope_se


def segment_by_setpoint(df, setpoint_col='setpoint'):
    """Assign a segment id to each contiguous block of rows sharing the same setpoint value,
    so a setpoint that's revisited later in the run is treated as its own hold rather than
    merged with an earlier hold at the same value."""
    return (df[setpoint_col] != df[setpoint_col].shift()).cumsum()
#endregion
#%% Main Block
# ---------------------------------------------------------------------------------------------------
#region Load Calibration Data (MongoDB)
MONGO_URI = "mongodb://localhost:27017"
MONGO_DATABASE = "Flow-Trials"
MONGO_COLLECTION = "20260813-SLIxSLS-Calibration"

SETTLING_TRIM_S = 60  # seconds dropped from the start of each setpoint hold before computing stats

mongo_client = MongoClient(MONGO_URI)
records = list(mongo_client[MONGO_DATABASE][MONGO_COLLECTION].find({}))
mongo_client.close()

CalData = pd.DataFrame(records)
CalData["_id"] = CalData["_id"].astype(str)
CalData["time"] = pd.to_datetime(CalData["time"])
CalData = CalData.sort_values("time").reset_index(drop=True)
print(CalData.head())
#endregion
#region Segment by Setpoint & Trim Settling Period
CalData["segment_id"] = segment_by_setpoint(CalData, "setpoint")
CalData["elapsed_in_segment_s"] = CalData.groupby("segment_id")["time"].transform(
    lambda t: (t - t.iloc[0]).dt.total_seconds()
)

SteadyState = CalData[CalData["elapsed_in_segment_s"] >= SETTLING_TRIM_S].copy()
#endregion
#region Per-Setpoint Calibration Stats
rows = []
segment_details = []  # elapsed time/weight per segment, kept for the regression diagnostic grid below
for (segment_id, setpoint), group in SteadyState.groupby(["segment_id", "setpoint"]):
    elapsed_min = (group["time"] - group["time"].iloc[0]).dt.total_seconds().to_numpy() / 60.0
    weight_g = group["surge_weight"].to_numpy()

    sli_mLmin = group["sli_flow_moving_avg_uL_min"].to_numpy() / 1000.0
    sls_mLmin = group["sls_flow_moving_avg_uL_min"].to_numpy() / 1000.0
    surge_mean, surge_std = linfit_flowrate(elapsed_min, weight_g)

    rows.append({
        "setpoint": setpoint,
        "n_samples": len(group),
        "sli_mean": sli_mLmin.mean(),
        "sli_std": sli_mLmin.std(ddof=1) if len(sli_mLmin) > 1 else 0.0,
        "sls_mean": sls_mLmin.mean(),
        "sls_std": sls_mLmin.std(ddof=1) if len(sls_mLmin) > 1 else 0.0,
        "surge_mean": surge_mean,
        "surge_std": surge_std,
    })
    segment_details.append({
        "setpoint": setpoint,
        "elapsed_min": elapsed_min,
        "weight_g": weight_g,
        "surge_mean": surge_mean,
        "surge_std": surge_std,
    })

CalStats = pd.DataFrame(rows).sort_values("setpoint").reset_index(drop=True)
segment_details.sort(key=lambda d: d["setpoint"])
print(CalStats)
#endregion
#region Plot: Surge Weight vs. Time Regressions (Diagnostic Grid)
# One subplot per setpoint hold, showing the raw weight trace and its fitted line, so the
# quality of every gravimetric flowrate estimate can be checked at a glance.
n_segments = len(segment_details)
ncols = min(4, n_segments) if n_segments > 0 else 1
nrows = int(np.ceil(n_segments / ncols))

fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 3), squeeze=False)

for i, detail in enumerate(segment_details):
    ax = axes[i // ncols][i % ncols]
    elapsed_min = detail["elapsed_min"]
    weight_g = detail["weight_g"]

    ax.scatter(elapsed_min, weight_g, s=10, color=REF_LINE_COLOR, alpha=0.6)

    if len(elapsed_min) >= 2:
        slope, intercept = np.polyfit(elapsed_min, weight_g, 1)
        ax.plot(elapsed_min, slope * elapsed_min + intercept, '-', color='black', linewidth=1.5)

    ax.set_title(
        f"Setpoint {detail['setpoint']:.2f} mL/min\nFit: {detail['surge_mean']:.3f} ± {detail['surge_std']:.3f} mL/min",
        fontsize=9
    )
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.3)

for j in range(n_segments, nrows * ncols):
    axes[j // ncols][j % ncols].axis('off')

fig.supxlabel('Elapsed Time in Hold [min]')
fig.supylabel('Surge Weight [g]')
fig.suptitle('Surge Vessel Weight vs. Time — Per-Setpoint Linear Fits', fontsize=14)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()
#endregion
#region Plot: Flow Cell Readings vs Setpoint
fig, (ax_sli, ax_sls) = plt.subplots(1, 2, figsize=(14, 6))

for ax, mean_col, std_col, title, color in (
    (ax_sli, "sli_mean", "sli_std", "SLI-2000 Flow Rate Readings", SLI_COLOR),
    (ax_sls, "sls_mean", "sls_std", "SLS-1500 Flow Rate Readings", SLS_COLOR),
):
    ax.errorbar(
        CalStats["setpoint"], CalStats[mean_col], yerr=CalStats[std_col],
        fmt='o', markersize=7, color=color, ecolor=color, capsize=4, label='Mean ± SD'
    )
    lims = [0, max(CalStats["setpoint"].max(), CalStats[mean_col].max()) * 1.05]
    ax.plot(lims, lims, '--', color=REF_LINE_COLOR, linewidth=1.5, label='Perfect Agreement')
    ax.set_xlabel('Set Flow Rate [mL/min]')
    ax.set_ylabel('Recorded Flow Rate [mL/min]')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()

plt.tight_layout()
plt.show()
#endregion
#region Plot: Flow Cells vs Surge Vessel
fig, ax = plt.subplots(figsize=(8, 8))

ax.errorbar(
    CalStats["surge_mean"], CalStats["sli_mean"],
    xerr=CalStats["surge_std"], yerr=CalStats["sli_std"],
    fmt='o', markersize=7, color=SLI_COLOR, ecolor=SLI_COLOR, capsize=4, label='SLI-2000'
)
ax.errorbar(
    CalStats["surge_mean"], CalStats["sls_mean"],
    xerr=CalStats["surge_std"], yerr=CalStats["sls_std"],
    fmt='o', markersize=7, color=SLS_COLOR, ecolor=SLS_COLOR, capsize=4, label='SLS-1500'
)

lims = [0, CalStats[["surge_mean", "sli_mean", "sls_mean"]].max().max() * 1.05]
ax.plot(lims, lims, '--', color=REF_LINE_COLOR, linewidth=1.5, label='Perfect Agreement')
ax.set_xlabel('Surge Vessel Flow Rate [mL/min]')
ax.set_ylabel('Flow Cell Reading [mL/min]')
ax.set_title('Flow Cells vs. Surge Vessel Flow Rate')
ax.grid(True, alpha=0.3)
ax.legend()

plt.tight_layout()
plt.show()
#endregion
#region Plot: Percent Error vs Setpoint & vs Surge Vessel (Ground Truth)
fig, (ax_setpoint, ax_surge) = plt.subplots(1, 2, figsize=(16, 6))

# Manufacturer accuracy-spec envelopes, evaluated across the tested setpoint range (both
# subplots share the setpoint axis, so one pair of curves covers both panels).
band_x_min = CalStats.loc[CalStats["setpoint"] > 0, "setpoint"].min()
band_x_max = CalStats["setpoint"].max()
AccuracyBandX = np.linspace(band_x_min, band_x_max, 300)
sli_accuracy_band = accuracy_band_pct(AccuracyBandX, SLI_FULL_SCALE_ML_MIN, SLI_ACCURACY_PCT_MV, SLI_ACCURACY_PCT_FS)
sls_accuracy_band = accuracy_band_pct(AccuracyBandX, SLS_FULL_SCALE_ML_MIN, SLS_ACCURACY_PCT_MV, SLS_ACCURACY_PCT_FS)

# Reference = commanded setpoint. Setpoint 0 is excluded since percent error is undefined at a zero denominator.
SetpointRef = CalStats[CalStats["setpoint"] > 0].copy()
SetpointRef["sli_pct_error"] = (SetpointRef["sli_mean"] - SetpointRef["setpoint"]) / SetpointRef["setpoint"] * 100
SetpointRef["sls_pct_error"] = (SetpointRef["sls_mean"] - SetpointRef["setpoint"]) / SetpointRef["setpoint"] * 100

ax_setpoint.scatter(SetpointRef["setpoint"], SetpointRef["sli_pct_error"], color=SLI_COLOR, s=50, label='SLI-2000')
ax_setpoint.scatter(SetpointRef["setpoint"], SetpointRef["sls_pct_error"], color=SLS_COLOR, s=50, label='SLS-1500')
ax_setpoint.plot(AccuracyBandX, sli_accuracy_band, ':', color=SLI_COLOR, linewidth=1.5, label='SLI-2000 Accuracy Spec')
ax_setpoint.plot(AccuracyBandX, -sli_accuracy_band, ':', color=SLI_COLOR, linewidth=1.5)
ax_setpoint.plot(AccuracyBandX, sls_accuracy_band, ':', color=SLS_COLOR, linewidth=1.5, label='SLS-1500 Accuracy Spec')
ax_setpoint.plot(AccuracyBandX, -sls_accuracy_band, ':', color=SLS_COLOR, linewidth=1.5)
ax_setpoint.set_xlabel('Set Flow Rate [mL/min]')
ax_setpoint.set_ylabel('Percent Error of Recorded Data (%)')
ax_setpoint.set_title('Percent Error vs. Setpoint')
ax_setpoint.grid(True, alpha=0.3)
ax_setpoint.legend()

# Reference = surge vessel gravimetric flow ("ground truth"), instead of the commanded setpoint.
# Segments where the fitted surge flowrate is ~0 (or unfit, e.g. too few samples) are excluded
# since percent error is undefined/unstable at a near-zero denominator.
SurgeRef = CalStats[CalStats["surge_mean"].notna() & (CalStats["surge_mean"].abs() > 1e-9)].copy()
SurgeRef["sli_pct_error"] = (SurgeRef["sli_mean"] - SurgeRef["surge_mean"]) / SurgeRef["surge_mean"] * 100
SurgeRef["sls_pct_error"] = (SurgeRef["sls_mean"] - SurgeRef["surge_mean"]) / SurgeRef["surge_mean"] * 100

ax_surge.scatter(SurgeRef["setpoint"], SurgeRef["sli_pct_error"], color=SLI_COLOR, s=50, label='SLI-2000')
ax_surge.scatter(SurgeRef["setpoint"], SurgeRef["sls_pct_error"], color=SLS_COLOR, s=50, label='SLS-1500')
ax_surge.plot(AccuracyBandX, sli_accuracy_band, ':', color=SLI_COLOR, linewidth=1.5, label='SLI-2000 Accuracy Spec')
ax_surge.plot(AccuracyBandX, -sli_accuracy_band, ':', color=SLI_COLOR, linewidth=1.5)
ax_surge.plot(AccuracyBandX, sls_accuracy_band, ':', color=SLS_COLOR, linewidth=1.5, label='SLS-1500 Accuracy Spec')
ax_surge.plot(AccuracyBandX, -sls_accuracy_band, ':', color=SLS_COLOR, linewidth=1.5)
ax_surge.set_xlabel('Set Flow Rate [mL/min]')
ax_surge.set_ylabel('Percent Error vs. Surge Vessel (%)')
ax_surge.set_title('Percent Error vs. Surge Vessel (Ground Truth)')
ax_surge.grid(True, alpha=0.3)
ax_surge.legend()

plt.tight_layout()
plt.show()
#endregion
#region Plot: Absolute Percent Error vs Setpoint & vs Surge Vessel (Ground Truth)
fig, (ax_setpoint_abs, ax_surge_abs) = plt.subplots(1, 2, figsize=(16, 6))

ax_setpoint_abs.scatter(SetpointRef["setpoint"], SetpointRef["sli_pct_error"].abs(), color=SLI_COLOR, s=50, label='SLI-2000')
ax_setpoint_abs.scatter(SetpointRef["setpoint"], SetpointRef["sls_pct_error"].abs(), color=SLS_COLOR, s=50, label='SLS-1500')
ax_setpoint_abs.plot(AccuracyBandX, sli_accuracy_band, ':', color=SLI_COLOR, linewidth=1.5, label='SLI-2000 Accuracy Spec')
ax_setpoint_abs.plot(AccuracyBandX, sls_accuracy_band, ':', color=SLS_COLOR, linewidth=1.5, label='SLS-1500 Accuracy Spec')
ax_setpoint_abs.set_xlabel('Set Flow Rate [mL/min]')
ax_setpoint_abs.set_ylabel('Absolute Percent Error of Recorded Data (%)')
ax_setpoint_abs.set_title('Absolute Percent Error vs. Setpoint')
ax_setpoint_abs.set_ylim(bottom=0)
ax_setpoint_abs.grid(True, alpha=0.3)
ax_setpoint_abs.legend()

ax_surge_abs.scatter(SurgeRef["setpoint"], SurgeRef["sli_pct_error"].abs(), color=SLI_COLOR, s=50, label='SLI-2000')
ax_surge_abs.scatter(SurgeRef["setpoint"], SurgeRef["sls_pct_error"].abs(), color=SLS_COLOR, s=50, label='SLS-1500')
ax_surge_abs.plot(AccuracyBandX, sli_accuracy_band, ':', color=SLI_COLOR, linewidth=1.5, label='SLI-2000 Accuracy Spec')
ax_surge_abs.plot(AccuracyBandX, sls_accuracy_band, ':', color=SLS_COLOR, linewidth=1.5, label='SLS-1500 Accuracy Spec')
ax_surge_abs.set_xlabel('Set Flow Rate [mL/min]')
ax_surge_abs.set_ylabel('Absolute Percent Error vs. Surge Vessel (%)')
ax_surge_abs.set_title('Absolute Percent Error vs. Surge Vessel (Ground Truth)')
ax_surge_abs.set_ylim(bottom=0)
ax_surge_abs.grid(True, alpha=0.3)
ax_surge_abs.legend()

plt.tight_layout()
plt.show()
#endregion

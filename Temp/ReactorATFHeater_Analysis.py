#%% Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pymongo import MongoClient

#%% Set up
pltSize = (12, 6)

runStart = pd.to_datetime("2026-08-26T17:00:00")# + 5 * pd.Timedelta(hours=1)  # Start of the run, converted to UTC

Mongo_Client = "mongodb://localhost:27017"  # MongoDB Host
Mongo_DB = "Reactor-Runs"  # MongoDB Database Name
Mongo_Collection = "BR-20260817-L-CHO-Temp"  # MongoDB Collection holding all sensor/heater/reactor data

sensor_cols = ["t1", "t2", "t3", "t4"]
sensor_labels = {  # t2/t3 probes were physically swapped, so t2 now reads the old t3 location and vice versa
    "t1": "Reactor: External",
    "t2": "ATF: Top",
    "t3": "A2B Line",
    "t4": "ATF: Bottom",
}
heater_cols = ["ColumnTemp", "ColumnSetpoint", "ColumnHeaterOutput"]
reactor_cols = ["reactor_temp", "reactor_setpoint", "reactor_heater_output"]
data_cols = sensor_cols + heater_cols + reactor_cols

# Column-heater calibration (same empirical relationship used by the logger to
# convert a desired sensor/process temperature into a heater setpoint):
#     sensor temperature = 0.85 * heater temperature + 3.52
# Both ColumnSetpoint and ColumnTemp are logged in raw heater-probe units (the
# MonoSleeve's own internal reading), so they both need this calibration to
# read in the same sensor/process-temperature units as t1-t4.
HEATER_TO_SENSOR_SLOPE = 0.85
HEATER_TO_SENSOR_INTERCEPT = 3.52

#%%
##############################################################################################################################################
# Importing ATF/Heater/Reactor Data from MongoDB
##############################################################################################################################################
with MongoClient(Mongo_Client) as mongo_client:
    db = mongo_client[Mongo_DB]
    col = db[Mongo_Collection]

    cursor = col.find(
        {},
        {"_id": 0, "time": 1, **{c: 1 for c in data_cols}}
    )

    data = list(cursor)
    print("Documents loaded:", len(data))

df = pd.DataFrame(data)
df["time"] = pd.to_datetime(df["time"], errors="coerce")
df = df.dropna(subset=["time"]).set_index("time").sort_index()
df[data_cols] = df[data_cols].apply(pd.to_numeric, errors="coerce")
df["ColumnSetpoint_Calibrated"] = HEATER_TO_SENSOR_SLOPE * df["ColumnSetpoint"] + HEATER_TO_SENSOR_INTERCEPT
df["ColumnTemp_Calibrated"] = HEATER_TO_SENSOR_SLOPE * df["ColumnTemp"] + HEATER_TO_SENSOR_INTERCEPT

t0_win = runStart
df["elapsed_min"] = (df.index - t0_win) / pd.Timedelta(minutes=1)
df["elapsed_hr"] = (df.index - t0_win) / pd.Timedelta(hours=1)
df["elapsed_days"] = (df.index - t0_win) / pd.Timedelta(days=1)

# ---------- Per-10min resampled version (all columns) ----------
minute = df[data_cols].resample("10min").mean()
minute["ColumnSetpoint_Calibrated"] = HEATER_TO_SENSOR_SLOPE * minute["ColumnSetpoint"] + HEATER_TO_SENSOR_INTERCEPT
minute["ColumnTemp_Calibrated"] = HEATER_TO_SENSOR_SLOPE * minute["ColumnTemp"] + HEATER_TO_SENSOR_INTERCEPT
minute["elapsed_min"] = (minute.index - t0_win) / pd.Timedelta(minutes=1)
minute["elapsed_hr"] = (minute.index - t0_win) / pd.Timedelta(hours=1)
minute["elapsed_days"] = (minute.index - t0_win) / pd.Timedelta(days=1)

#######################################################################
#%% Plot Full Window (around hour 21, reactor at 36.8 C)
#region Temp Plot
plt.figure(figsize=pltSize)
df.plot(x="elapsed_days", y=sensor_cols, color=["crimson", "violet", "indigo", "blue"], ax=plt.gca(), linewidth=2)

plt.title("ATF Raw Temperatures - Reactor @ 36.8°C")
plt.xlabel("Days Since Inoculation")
plt.ylabel("Temperature (°C)")
plt.legend(sensor_cols, loc="upper left")
plt.ylim(32, 37)
plt.grid(True)
plt.margins(x=0)
plt.tight_layout()
plt.show()

plt.figure(figsize=pltSize)
minute.plot(x="elapsed_days", y=sensor_cols, color=["crimson", "violet", "indigo", "blue"], ax=plt.gca(), linewidth=2)

plt.title("ATF Temperature - Reactor @ 36.8°C")
plt.xlabel("Days Since Inoculation")
plt.ylabel("Temperature (°C)")
plt.legend(sensor_cols, loc="upper left")
plt.ylim(33, 36)
plt.grid(True)
plt.margins(x=0)
plt.tight_layout()
plt.show()
#endregion
#######################################################################
#%% Plot Full Window (around hour 21, reactor at 36.8 C)
#region Heater Plots
fig, ax1 = plt.subplots(figsize=pltSize)

ax1.plot(df["elapsed_days"], df["ColumnTemp"], color="dimgray", linestyle=":", label="Column Heater: Temp")
ax1.plot(df["elapsed_days"], df["ColumnTemp_Calibrated"], color="black", linestyle="-.", label="Column Heater: Temp (Calibrated)")
ax1.plot(df["elapsed_days"], df["ColumnSetpoint_Calibrated"], color="darkgray", linestyle="-.", label="Column Heater: Setpoint (Calibrated)")

ax1.plot(df["elapsed_days"], df["t1"], color="crimson", alpha=0.7, label=sensor_labels["t1"])
ax1.plot(df["elapsed_days"], df["t2"], color="violet", alpha=0.7, label=sensor_labels["t2"])
ax1.plot(df["elapsed_days"], df["t3"], color="indigo", alpha=0.7, label=sensor_labels["t3"])
ax1.plot(df["elapsed_days"], df["t4"], color="blue", alpha=0.7, label=sensor_labels["t4"])

ax2 = ax1.twinx()
ax2.plot(df["elapsed_days"], df["ColumnHeaterOutput"], color="grey", linestyle="--", label="Column Heater: Heater Output")
ax2.set_ylabel("Heater Output (%)")

plt.title("ATF Raw Temperatures - Reactor @ 36.8°C")
plt.xlabel("Days Since Inoculation")
ax1.grid(True)
ax1.set_axisbelow(True)
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
ax1.set_ylim(32, 37)
ax1.set_xlim(0, 14)
plt.margins(x=0)
plt.tight_layout()
plt.show()

fig, ax1 = plt.subplots(figsize=pltSize)

ax1.plot(minute["elapsed_days"], minute["t1"], color="crimson", alpha=0.7, label=sensor_labels["t1"])
ax1.plot(minute["elapsed_days"], minute["t2"], color="violet", alpha=0.7, label=sensor_labels["t2"])
ax1.plot(minute["elapsed_days"], minute["t3"], color="indigo", alpha=0.7, label=sensor_labels["t3"])
ax1.plot(minute["elapsed_days"], minute["t4"], color="blue", alpha=0.7, label=sensor_labels["t4"])

ax1.plot(minute["elapsed_days"], minute["ColumnTemp"], color="green", linestyle=":", label="Column Heater: Temp")
ax1.plot(minute["elapsed_days"], minute["ColumnTemp_Calibrated"], color="darkgreen", linestyle="-.", label="Column Heater: Temp (Calibrated)")
ax1.plot(minute["elapsed_days"], minute["ColumnSetpoint_Calibrated"], color="black", linestyle=":", label="Column Heater: Setpoint (Calibrated)")
ax2 = ax1.twinx()
ax2.plot(minute["elapsed_days"], minute["ColumnHeaterOutput"], color="dodgerblue", linestyle=":", label="Column Heater: Heater Output")

ax2.set_ylabel("Heater Output (%)")
ax1.set_xlabel("Days Since Inoculation")
ax1.set_ylabel("Temperature (°C)")

plt.title("ATF & Column Heater Temperatures - Reactor @ 36.8°C")
plt.xlabel("Days Since Inoculation")
ax1.grid(True)
ax1.set_axisbelow(True)
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
ax1.set_ylim(32, 50)
ax1.set_xlim(13.5, 18.04)
plt.margins(x=0)
plt.tight_layout()
plt.show()
#endregion
#######################################################################

#%% Full Duration Plot
#region Full Plot
df.plot(x="elapsed_days", y=sensor_cols, figsize=pltSize, color=["crimson", "violet", "indigo", "blue"], linewidth=2)
plt.title("Temperature Logger Data")
plt.xlabel("Days Since Inoculation")
plt.ylabel("Temperature (°C)")
plt.legend(sensor_cols, loc="upper left")
plt.grid()
plt.margins(x=0)
plt.show()
#endregion
#######################################################################
#%% Reactor (formerly MFCS) Temperature Plot
#region Reactor Only
fig, ax1 = plt.subplots(figsize=pltSize)

ax1.plot(df["elapsed_days"], df["reactor_temp"], label="Reactor Temp", color="black")
ax1.plot(df["elapsed_days"], df["reactor_setpoint"], label="Setpoint Temp", color="orange")
ax1.set_xlabel("Days Since Inoculation")
ax1.set_ylabel("Temperature (°C)")
ax1.grid(True)

ax2 = ax1.twinx()
ax2.plot(df["elapsed_days"], df["reactor_heater_output"], label="Heater Output", linestyle="--", color="red")
ax2.set_ylabel("Heater Output (%)")

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")

plt.title("Temperature Profile During Water Trial")
plt.show()
#endregion
#######################################################################
#%% Plot Full Window (around hour 21, reactor at 36.8 C)
#region Reactor + ATF
fig, ax1 = plt.subplots(figsize=pltSize)

ax1.plot(df["elapsed_days"], df["t1"], color="crimson", alpha=0.7, label=sensor_labels["t1"])
ax1.plot(df["elapsed_days"], df["t2"], color="violet", alpha=0.7, label=sensor_labels["t2"])
ax1.plot(df["elapsed_days"], df["t3"], color="indigo", alpha=0.7, label=sensor_labels["t3"])
ax1.plot(df["elapsed_days"], df["t4"], color="blue", alpha=0.7, label=sensor_labels["t4"])

ax1.set_xlabel("Days Since Inoculation")
ax1.set_ylabel("Temperature (°C)")
ax1.grid(True)

ax1.plot(df["elapsed_days"], df["reactor_temp"], label="Reactor: Temp", color="black", linewidth=2)
ax1.plot(df["elapsed_days"], df["reactor_setpoint"], label="Reactor: Setpoint", color="orange", linewidth=2)

ax2 = ax1.twinx()
ax2.plot(df["elapsed_days"], df["reactor_heater_output"], label="Reactor: Heater Output", linestyle="--", color="red", linewidth=2)
ax2.set_ylabel("Heater Output (%)")

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
ax1.set_xlim(df["elapsed_days"].min(), 14)
ax1.set_ylim(33, 38)

plt.title("Temperature Profile - Reactor + ATF")
plt.tight_layout()
ax1.margins(x=0)
plt.show()

fig, ax1 = plt.subplots(figsize=pltSize)

ax1.plot(minute["elapsed_days"], minute["t1"], color="crimson", alpha=0.7, label=sensor_labels["t1"])
ax1.plot(minute["elapsed_days"], minute["t2"], color="violet", alpha=0.7, label=sensor_labels["t2"])
ax1.plot(minute["elapsed_days"], minute["t3"], color="indigo", alpha=0.7, label=sensor_labels["t3"])
ax1.plot(minute["elapsed_days"], minute["t4"], color="blue", alpha=0.7, label=sensor_labels["t4"])

ax1.set_xlabel("Days Since Inoculation")
ax1.set_ylabel("Temperature (°C)")
ax1.grid(True)

ax1.plot(minute["elapsed_days"], minute["ColumnTemp"], color="green", linestyle=":", label="Column Heater: Temp")
ax1.plot(minute["elapsed_days"], minute["ColumnTemp_Calibrated"], color="darkgreen", linestyle="-.", label="Column Heater: Temp (Calibrated)")
ax1.plot(minute["elapsed_days"], minute["ColumnSetpoint_Calibrated"], color="black", linestyle=":", label="Column Heater: Setpoint (Calibrated)")

ax1.plot(df["elapsed_days"], df["reactor_temp"], label="Reactor: Temp", color="black", linewidth=2)
ax1.plot(df["elapsed_days"], df["reactor_setpoint"], label="Reactor: Setpoint", color="orange", linewidth=2)

ax2 = ax1.twinx()
ax2.plot(minute["elapsed_days"], minute["ColumnHeaterOutput"], color="dodgerblue", linestyle=":", label="Column Heater: Heater Output")
ax2.plot(df["elapsed_days"], df["reactor_heater_output"], label="Reactor: Heater Output", linestyle="--", color="red", alpha=0.2, linewidth=2)
ax2.set_ylabel("Heater Output (%)")

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="center left", bbox_to_anchor=(1.08, 0.5), borderaxespad=0.)
ax1.set_xlim(df["elapsed_days"].min(), 18.05)
ax1.set_ylim(32, 38)
ax2.set_ylim(0, 15)

plt.title("Temperature Profile - Reactor + ATF + Column Heater")
plt.tight_layout()
plt.show()

# ---------- 3-Panel subplot version ----------
fig, (ax_sp, ax_reactor, ax_atf) = plt.subplots(3, 1, figsize=(pltSize[0], pltSize[1] * 1.5), sharex=True)

# --- Subplot 1: Setpoints and Heater Outputs ---
ax_sp.plot(minute["elapsed_days"], minute["ColumnSetpoint_Calibrated"], color="black", linestyle=":", label="Column Heater: Setpoint (Calibrated)")
ax_sp.plot(df["elapsed_days"], df["reactor_setpoint"], color="orange", linewidth=2, label="Reactor: Setpoint")
ax_sp.set_ylabel("Temperature (°C)")
ax_sp.grid(True)
ax_sp.set_axisbelow(True)
ax_sp.set_ylim(32, 38)

ax_sp2 = ax_sp.twinx()
ax_sp2.plot(minute["elapsed_days"], minute["ColumnHeaterOutput"], color="dodgerblue", linestyle=":", label="Column Heater: Heater Output")
ax_sp2.plot(df["elapsed_days"], df["reactor_heater_output"], color="red", linestyle="--", alpha=0.5, linewidth=2, label="Reactor: Heater Output")
ax_sp2.set_ylabel("Heater Output (%)")
ax_sp2.set_ylim(0, 15)

lines1, labels1 = ax_sp.get_legend_handles_labels()
lines2, labels2 = ax_sp2.get_legend_handles_labels()
ax_sp.legend(lines1 + lines2, labels1 + labels2, loc="lower left")

# --- Subplot 2: Reactor Temp, External Temp, A2B Line ---
ax_reactor.plot(minute["elapsed_days"], minute["t1"], color="crimson", alpha=0.7, label=sensor_labels["t1"])
ax_reactor.plot(minute["elapsed_days"], minute["t3"], color="violet", alpha=0.7, label=sensor_labels["t3"])
ax_reactor.plot(df["elapsed_days"], df["reactor_temp"], color="black", linewidth=2, label="Reactor: Temp")
ax_reactor.set_ylabel("Temperature (°C)")
ax_reactor.grid(True)
ax_reactor.set_axisbelow(True)
ax_reactor.legend(loc="lower left")
ax_reactor.set_ylim(32, 38)

# --- Subplot 3: ATF Temps and Column Heater Temp ---
ax_atf.plot(minute["elapsed_days"], minute["t2"], color="indigo", alpha=0.7, label=sensor_labels["t2"])
ax_atf.plot(minute["elapsed_days"], minute["t4"], color="blue", alpha=0.7, label=sensor_labels["t4"])
# ax_atf.plot(minute["elapsed_days"], minute["ColumnTemp"], color="green", linestyle=":", label="Column Heater: Temp")
#Calibrated is below
ax_atf.plot(minute["elapsed_days"], minute["ColumnTemp_Calibrated"], color="darkgreen", linestyle="-.", label="Column Heater: Temp")
ax_atf.set_ylabel("Temperature (°C)")
ax_atf.set_xlabel("Days Since Inoculation")
ax_atf.grid(True)
ax_atf.set_axisbelow(True)
ax_atf.legend(loc="lower left")
ax_atf.set_ylim(30, 38)
# ax_atf.set_xlim(df["elapsed_days"].min(), 18.05)


fig.suptitle("Temperature Profile - Reactor + ATF + Column Heater")
plt.tight_layout()
plt.margins(x=0)
plt.show()
#endregion
#######################################################################
#%% Stats
#region Stats

runStats = False
if runStats:
    import importlib
    import main_Stats as Sts
    starting = 250.0
    ending = 50.0
    resampling = "1min"
    aggregation = "mean"

    df["time_h"] = (df.index - runStart) / pd.Timedelta(hours=1)
    summary = Sts.summarize_temps(df, start=starting, end=ending, mode="hours",
                                   resample_rule=resampling, agg=aggregation)
    print(summary.mean_per_sensor)
    print(summary.std_per_sensor)
    print("Pooled mean/std:", summary.mean_all, summary.std_all)

    anova = Sts.anova_oneway_sensors(df, start=starting, end=ending, mode="hours",
                                      resample_rule=resampling, agg=aggregation)
    print("ANOVA F:", anova["F"])
    print("ANOVA p:", anova["p"])

    Sts.boxplot_sensors(df, start=starting, end=ending, mode="hours",
                         resample_rule=resampling, agg=aggregation,
                         showfliers=False,
                         title="ATF Sensor Temperatures on Reactor Over Range")

    # Tost Equivalancy and ICC
    df_region = df[(df["time_h"] >= 5) & (df["time_h"] <= 60)]

    tost = Sts.tost_equivalence(df_region, delta=0.25, resample_rule="1min")
    icc = Sts.compute_icc(df_region, resample_rule="1min")

    print(tost)
    print("ICC:", icc)
#endregion
#######################################################################
#%% Presentation Plots
#region Presentation Plots
Pres_Plots = True
if Pres_Plots:
    from matplotlib import font_manager
    import glob
    import os

    # Register Poppins from the system and per-user Windows font folders so matplotlib can find it
    _font_dirs = [os.path.join(os.environ.get('WINDIR', r'C:\Windows'), 'Fonts'),
                  os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Microsoft', 'Windows', 'Fonts')]
    for _d in _font_dirs:
        for _f in glob.glob(os.path.join(_d, 'Poppins-*.ttf')):
            font_manager.fontManager.addfont(_f)

    _PFS = 14  # shared font size for ALL presentation figures - keep figures the same size so text matches on slides
    _PFIG = (10,6.5)  # shared figure size (matches the pressure presentation figures)

    def _inferno(n):
        """n distinct inferno colors, skipping the near-white yellow end so every line stays visible."""
        return plt.cm.inferno(np.linspace(0.1, 0.8, n))

    pres_xlim = (0, 28.7) #x-window in days, e.g. (5, 30); None = edge of the data

    with plt.rc_context({'font.family': 'Poppins',
                         'figure.facecolor': 'none',     # area around the plots
                         'axes.facecolor': 'none',       # area inside each panel
                         'savefig.transparent': True}):  # keep it transparent when saving

        fig, (ax_sp, ax_reactor, ax_atf) = plt.subplots(3, 1, figsize=_PFIG, sharex=True)

        # --- Panel 1: Setpoints (left axis) and Heater Outputs (right axis) ---
        c = _inferno(4)
        ax_sp.plot(minute["elapsed_days"], minute["ColumnSetpoint_Calibrated"], color=c[0], linestyle=":", label="Column Heater - Setpoint")
        ax_sp.plot(minute["elapsed_days"], minute["reactor_setpoint"], color=c[1], linestyle="-", label="Reactor - Setpoint")
        ax_sp.set_ylim(30, 38)
        ax_sp2 = ax_sp.twinx()
        ax_sp2.plot(minute["elapsed_days"], minute["ColumnHeaterOutput"], color=c[2], linestyle="-.", label="Column Heater - Output")
        ax_sp2.plot(minute["elapsed_days"], minute["reactor_heater_output"], color=c[3], linestyle="--", label="Reactor - Heater Output")
        ax_sp2.set_ylabel("Heater Output (%)", fontsize=_PFS)
        ax_sp2.tick_params(labelsize=_PFS)
        ax_sp2.set_ylim(0, 15)
        lines1, labels1 = ax_sp.get_legend_handles_labels()
        lines2, labels2 = ax_sp2.get_legend_handles_labels()
        # Pushed further right than the other legends to clear the right-hand axis labels
        ax_sp.legend(lines1 + lines2, labels1 + labels2, loc="center left", bbox_to_anchor=(1.12, 0.5), fontsize=_PFS-1)

        # --- Panel 2: Reactor Temp, External Temp, A2B Line ---
        c = _inferno(3)
        ax_reactor.plot(minute["elapsed_days"], minute["reactor_temp"], color=c[0], linestyle="-", label="Reactor - Temp")
        ax_reactor.plot(minute["elapsed_days"], minute["t1"], color=c[1], linestyle="--", label="Reactor - External Temp")
        ax_reactor.plot(minute["elapsed_days"], minute["t3"], color=c[2], linestyle=":", label="Retentate - External Temp")
        ax_reactor.set_ylim(30, 38)

        # --- Panel 3: ATF Temps and Column Heater Temp ---
        ax_atf.plot(minute["elapsed_days"], minute["t2"], color=c[0], linestyle="-", label="ATF - Top External Temp")
        ax_atf.plot(minute["elapsed_days"], minute["t4"], color=c[1], linestyle="--", label="ATF - Bottom External Temp")
        ax_atf.plot(minute["elapsed_days"], minute["ColumnTemp_Calibrated"], color=c[2], linestyle="-.", label="Column Heater - Temp")
        ax_atf.set_ylim(30, 38)
        ax_atf.set_xlabel("Days Post Inoculation", fontsize=_PFS)

        for ax in (ax_sp, ax_reactor, ax_atf):
            ax.set_ylabel("Temperature (°C)", fontsize=_PFS)
            ax.tick_params(labelsize=_PFS)
            ax.margins(x=0)
        for ax in (ax_reactor, ax_atf):
            ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=_PFS-1)
        ax_atf.set_xlim(*pres_xlim)

        plt.tight_layout()
        plt.show()

        ################## Legends Inside ###################
        # Same figure with each legend inside its own panel. The y-ranges are stretched
        # below the data to open up an empty strip for the legend; the tick labels are
        # kept to the real range so the extra space doesn't read as data.
        fig, (ax_sp, ax_reactor, ax_atf) = plt.subplots(3, 1, figsize=_PFIG, sharex=True)

        # --- Panel 1: Setpoints (left axis) and Heater Outputs (right axis) ---
        c = _inferno(4)
        ax_sp.plot(minute["elapsed_days"], minute["ColumnSetpoint_Calibrated"], color=c[0], linestyle=":", label="Column Heater: Setpoint")
        ax_sp.plot(minute["elapsed_days"], minute["reactor_setpoint"], color=c[1], linestyle="-", label="Reactor: Setpoint")
        ax_sp.set_ylim(28, 38)  # 32 degC and 0 % sit at the same height on both axes
        ax_sp.set_yticks([32, 34, 36, 38])
        ax_sp2 = ax_sp.twinx()
        ax_sp2.plot(minute["elapsed_days"], minute["ColumnHeaterOutput"], color=c[2], linestyle="-.", label="Column Heater: Output")
        ax_sp2.plot(minute["elapsed_days"], minute["reactor_heater_output"], color=c[3], linestyle="--", label="Reactor: Heater Output")
        ax_sp2.set_ylabel("Heater Output (%)", fontsize=_PFS)
        ax_sp2.tick_params(labelsize=_PFS)
        ax_sp2.set_ylim(-10, 15)
        ax_sp2.set_yticks([0, 5, 10, 15])
        lines1, labels1 = ax_sp.get_legend_handles_labels()
        lines2, labels2 = ax_sp2.get_legend_handles_labels()
        ax_sp.legend(lines1 + lines2, labels1 + labels2, loc="lower center", ncol=2, fontsize=_PFS-3)

        # --- Panel 2: Reactor Temp, External Temp, A2B Line ---
        c = _inferno(3)
        ax_reactor.plot(minute["elapsed_days"], minute["reactor_temp"], color=c[0], linestyle="-", label="Reactor: Temp")
        ax_reactor.plot(minute["elapsed_days"], minute["t1"], color=c[1], linestyle="--", label=sensor_labels["t1"])
        ax_reactor.plot(minute["elapsed_days"], minute["t3"], color=c[2], linestyle=":", label=sensor_labels["t3"])
        ax_reactor.set_ylim(30, 38)
        ax_reactor.set_yticks([32, 34, 36, 38])
        ax_reactor.legend(loc="lower center", ncol=3, fontsize=_PFS-3)

        # --- Panel 3: ATF Temps and Column Heater Temp ---
        ax_atf.plot(minute["elapsed_days"], minute["t2"], color=c[0], linestyle="-", label=sensor_labels["t2"])
        ax_atf.plot(minute["elapsed_days"], minute["t4"], color=c[1], linestyle="--", label=sensor_labels["t4"])
        ax_atf.plot(minute["elapsed_days"], minute["ColumnTemp_Calibrated"], color=c[2], linestyle="-.", label="Column Heater: Temp")
        ax_atf.set_ylim(30, 38)
        ax_atf.legend(loc="lower right", fontsize=_PFS-3)  # empty after the day-16 step, below the ATF lines
        ax_atf.set_xlabel("Days Post Inoculation", fontsize=_PFS)

        for ax in (ax_sp, ax_reactor, ax_atf):
            ax.set_ylabel("Temperature (°C)", fontsize=_PFS)
            ax.tick_params(labelsize=_PFS)
            ax.margins(x=0)
        ax_atf.set_xlim(*pres_xlim)

        plt.tight_layout()
        plt.show()

        ################## Reactor + ATF (No Column Heater) ###################
        # Two-panel version for slides: ATF temps on top, reactor heater output + temps
        # below, with a marker where the ATF heater was switched on.
        from matplotlib.lines import Line2D
        from matplotlib import transforms

        atf_heater_on_day = 16  # day the ATF column heater was turned on

        fig, (ax_atf, ax_rx) = plt.subplots(2, 1, figsize=_PFIG, sharex=True)

        # --- Panel 1: ATF Temps ---
        c = _inferno(2)
        ax_atf.plot(minute["elapsed_days"], minute["t2"], color=c[0], linestyle="-", label="ATF - Top External Temp")
        ax_atf.plot(minute["elapsed_days"], minute["t4"], color=c[1], linestyle="--", label="ATF - Bottom External Temp")
        ax_atf.set_ylim(34, 36)
        ax_atf.set_ylabel("Temperature (°C)", fontsize=_PFS)
        ax_atf.legend(loc="upper left", fontsize=_PFS-1)

        # --- Panel 2: Reactor Heater Output (left axis), Reactor Temp + External Temp (right axis) ---
        c = _inferno(3)
        ax_rx.plot(minute["elapsed_days"], minute["reactor_heater_output"], color=c[2], linestyle="-.", label="Reactor - Heater Output")
        ax_rx.set_ylim(0, 15)
        ax_rx.set_ylabel("Heater Output (%)", fontsize=_PFS)
        ax_rx.set_xlabel("Days Post Inoculation", fontsize=_PFS)
        ax_rx2 = ax_rx.twinx()
        ax_rx2.plot(minute["elapsed_days"], minute["reactor_temp"], color=c[0], linestyle="-", label="Reactor - Temp")
        ax_rx2.plot(minute["elapsed_days"], minute["t1"], color=c[1], linestyle="--", label="Reactor - External Temp")
        ax_rx2.set_ylim(34, 38)
        ax_rx2.set_ylabel("Temperature (°C)", fontsize=_PFS)
        ax_rx2.tick_params(labelsize=_PFS)
        lines1, labels1 = ax_rx.get_legend_handles_labels()
        lines2, labels2 = ax_rx2.get_legend_handles_labels()
        ax_rx2.legend(lines2 + lines1, labels2 + labels1, loc="lower left", fontsize=_PFS-1)  # on the twin so it sits above both sets of lines

        for ax in (ax_atf, ax_rx):
            ax.tick_params(labelsize=_PFS)
            ax.margins(x=0)
        ax_rx.set_xlim(*pres_xlim)

        plt.tight_layout(h_pad=2.5)  # extra space between panels to hold the heater label

        # ATF heater marker: one continuous line from the bottom of the reactor panel to the
        # top of the ATF panel (drawn after tight_layout so the panel positions are final)
        y_bot = ax_rx.get_position().y0
        y_top = ax_atf.get_position().y1
        trans = transforms.blended_transform_factory(ax_atf.transData, fig.transFigure)
        fig.add_artist(Line2D([atf_heater_on_day, atf_heater_on_day], [y_bot, y_top], transform=trans,
                              color="red", linewidth=3, zorder=10))
        # Horizontal label in the gap between the two panels, just right of the line
        y_gap = (ax_rx.get_position().y1 + ax_atf.get_position().y0) / 2 -0.005
        fig.text(atf_heater_on_day + 0.3, y_gap, "ATF Heater Turned On", transform=trans,
                 ha="left", va="center", color="red", fontsize=_PFS, fontweight="bold")

        plt.show()
#endregion

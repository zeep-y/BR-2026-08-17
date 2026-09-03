#%%
from importlib import reload
import time
import numpy as np
from pymongo import MongoClient
import matplotlib.pyplot as plt
import pandas as pd
from pybaselines.whittaker import asls
import os
import sys
import MidStrFuncs_v3 as MSF
import duckdb

#-----------------------------------------------------------------------------------------------------------------------------
#%% 
#region Set up

# Set Up Variables & Dates
###################################################################################
runStart = pd.to_datetime("2026-08-26T17:00:00") #Start of the run in UTC (+ 5 hr)
Did_Swap = False #Did we swap ATFs?
Primary_ATF = 'B' #Which ATF was primary at the start of the run?
runSwap = pd.to_datetime("2026-02-16T19:17:00") #When was the swap?
timenow = pd.to_datetime("now") #pd.to_datetime("2026-03-06T16:00:00") #Current or end time of run
MongoData = "BR-20260817-L-CHO-Pendocell"
# MFCS_data_path = "BR-20260126-L-CHO-01-U01.csv"
###################################################################################


#Loading/Plotting Variables
###################################################################################
size = (12,6) #plotsize
P_Raw = False #Plot raw PendoTech data?
P_Subsec = False #Plot raw PendoTech data for a subsection of the run?
P_Bleached = True #Plot bleached PendoTech data?
P_eaks = False #Plot PendoTech peak differences?
P_TMP = False #Plot PendoTech TMP data?
X_Raw = False #Plot raw XCell data?
X_Clean = True #Plot XCell data?
P_XCell = False #Plot PendoTech and XCell data together?
P_XCell_Peaks = False #Plot PendoTech and XCell peak differences together?
#----
Load_TruePlant = False #Load in MFCS Data from csv
Load_DigitalPlant = False #Load in controller setpoints/data
Other_Plots = False
###################################################################################

#Determine swap in days and printing variables
print('Started:', runStart)
print('Run Duration:', f"{(timenow - runStart).total_seconds() / (24 * 3600):.2f} days")
if Did_Swap:
    swap_date = (runSwap - runStart).total_seconds() / (24 * 3600)  # Convert to days
    print("ATF Swap:", f"{swap_date:.2f} days into run")
else:
    swap_date = None

#Day Conversion from elapsed to exact dates into the run
DayQuery = 10
MSF.days_or_iso_to_other = lambda runStart, x: (runStart + pd.Timedelta(days=x)).isoformat() if isinstance(x, (int, float)) else (pd.to_datetime(x) - runStart).total_seconds() / (24 * 3600)
print(DayQuery, 'days into the run corresponds to date', MSF.days_or_iso_to_other(runStart, DayQuery))

#endregion
#-----------------------------------------------------------------------------------------------------------------------------
#%% MongoDB DATA IMPORT
#region Data Import
if __name__ == "__main__":
    #Importing data from MongoDB
    with MongoClient("mongodb://localhost:27017") as mongo_client:
        db = mongo_client.get_database("Reactor-Runs")
        col = db.get_collection(MongoData)
        cursor = col.find(
            {},
            {"_id": 0, "time": 1, 
             
            #PENDOTECH DATA
                "Pendo_P1": 1, 
                "Pendo_P2": 1, 
                "Pendo_P3": 1,
             
            #XCELL DATA
            #Various (Uncomment for import)
                # "ATF-A-Flowmeter-Data-Quality-(0=Good_1=Sensor-Err_2=Data-Chk-Err_3=Both)": 1,
                # "ATF-B-Flowmeter-Data-Quality-(0=Good_1=Sensor-Err_2=Data-Chk-Err_3=Both)": 1,

                # "ATF-A-Pressure-Stroke-Time-(ms)": 1,
                # "ATF-A-Exhaust-Stroke-Time-(ms)": 1,
                # "ATF-B-Pressure-Stroke-Time-(ms)": 1,
                # "ATF-B-Exhaust-Stroke-Time-(ms)": 1,

                # "ATF-A-Flow-Process-Value": 1, 
                # "ATF-A-Flow-Average-Value": 1,
                # "ATF-B-Flow-Process-Value": 1,
                # "ATF-B-Flow-Average-Value": 1,

            #ATF A Pressures
                # "ATF-A-Transmembrane-Pressure": 1,

                # "ATF-A-P2-Process-Value": 1,
                "ATF-A-P2-Average-Pressure": 1,
                "ATF-A-P2-Average-Exhaust": 1,

                # "ATF-A-P3-Process-Value": 1,
                "ATF-A-P3-Average-Pressure": 1,
                "ATF-A-P3-Average-Exhaust": 1,

            #ATF B Pressures
                # "ATF-B-Transmembrane-Pressure": 1,
                
                # "ATF-B-P2-Process-Value": 1,
                "ATF-B-P2-Average-Pressure": 1,
                "ATF-B-P2-Average-Exhaust": 1,

                # "ATF-B-P3-Process-Value": 1,
                "ATF-B-P3-Average-Pressure": 1,
                "ATF-B-P3-Average-Exhaust": 1,
             }
        ).sort("time", 1) #sorting in ascending order according to time

        # Convert cursor  to a list of documents and convert to utc 
        data = list(cursor)
        print("Documents loaded:", len(data))
        Pendocell = pd.DataFrame(data)
        
        Pendocell['time'] = pd.to_datetime(Pendocell['time']) #+ 5 * pd.Timedelta(hours=1) #Converting to datetime and adjusting for timezone (UTC-5)
        Pendocell = Pendocell.set_index('time')
   
    #Adding time elapsed and time in seconds
    # Pendocell['Time_s'] = (Pendocell.index - Pendocell.index[0]).total_seconds()
    Pendocell['Time_s'] = (Pendocell.index - runStart).total_seconds()
    Pendocell['elapsed_days'] = Pendocell['Time_s'] / (24 * 3600)
    t0 = Pendocell.index[0] 
    #endregion
    #-----------------------------------------------------------------------------------------------------------------------------
    #%% XCell Process
    #region XCell Processing

    #If there was a swap, we split data apart into A and B and merge based on which was was "primary" - used first
    if Did_Swap:
        pre = Pendocell[Pendocell.index < runSwap]
        post = Pendocell[Pendocell.index >= runSwap]

        if Primary_ATF == 'A':
            pre_swap_ATF = pre.filter(regex=r'ATF-A-')
            post_swap_ATF = post.filter(regex=r'ATF-B-')
            print("ATF A Active:", f"{(runSwap - t0).total_seconds() / (24 * 3600):.2f}", "days")
            print("ATF B Active:", f"{(timenow - runSwap).total_seconds() / (24 * 3600):.2f}", "days")
        elif Primary_ATF == 'B':
            pre_swap_ATF = pre.filter(regex=r'ATF-B-')
            post_swap_ATF = post.filter(regex=r'ATF-A-')
            print("ATF B Active:", f"{(runSwap - t0).total_seconds() / (24 * 3600):.2f}", "days")
            print("ATF A Active:", f"{(timenow - runSwap).total_seconds() / (24 * 3600):.2f}", "days")
        else: 
            print("Error: Primary_ATF variable must be 'A' or 'B'. Defaulting to ATF A as primary.")
            pre_swap_ATF = pre.filter(regex=r'ATF-A-')
            post_swap_ATF = post.filter(regex=r'ATF-A-')
            print("Current ATF Active:", f"{(timenow - t0).total_seconds() / (24 * 3600):.2f}", "days")
        
        # ---- Strip prefixes BEFORE concatenation ----
        pre_swap_ATF.columns  = pre_swap_ATF.columns.str.replace(r'^ATF-[AB]-', 'ATF-', regex=True)
        post_swap_ATF.columns = post_swap_ATF.columns.str.replace(r'^ATF-[AB]-', 'ATF-', regex=True)

        # ---- Concatenate vertically ----
        pre_swap_ATF  = pre_swap_ATF.loc[pre_swap_ATF.notna().any(axis=1)]
        post_swap_ATF = post_swap_ATF.loc[post_swap_ATF.notna().any(axis=1)]

        XPell = pd.concat([pre_swap_ATF, post_swap_ATF], axis=0).sort_index()

    else:
        if Primary_ATF == 'A':
            XPell = Pendocell.filter(regex=r'ATF-A-')
            XPell.columns  = XPell.columns.str.replace(r'^ATF-[AB]-', 'ATF-', regex=True)
            print("ATF A Active:", (timenow - t0).total_seconds() / (24 * 3600), "days")
        if Primary_ATF == 'B':
            XPell = Pendocell.filter(regex=r'ATF-B-')
            XPell.columns  = XPell.columns.str.replace(r'^ATF-[AB]-', 'ATF-', regex=True)
            print("ATF B Active:", (timenow - t0).total_seconds() / (24 * 3600), "days")
        else: 
            print("Error: Primary_ATF variable must be 'A' or 'B'. Defaulting to ATF A as primary.")
            XPell = Pendocell.filter(regex=r'ATF-A-')
            XPell.columns  = XPell.columns.str.replace(r'^ATF-[AB]-', 'ATF-', regex=True)
            print("Current ATF Active:", (timenow - t0).total_seconds() / (24 * 3600), "days")

    #endregion
    #-----------------------------------------------------------------------------------------------------------------------------
    #%%
    #region P - Raw
    #Calculating TMP
    PendoTMP = (Pendocell['Pendo_P1']+Pendocell['Pendo_P2'])/2 - Pendocell['Pendo_P3']

    ## All P
    if P_Raw:
        MSF.plot_three_series(Pendocell['elapsed_days'], Pendocell['Pendo_P1'], Pendocell['Pendo_P2'], Pendocell['Pendo_P3']
                        , name1="P1", name2="P2", name3="P3", col1 = 'darkgreen', col2 = 'navy', col3 = 'maroon',
                        title="Raw PendoTech Data: ATF A", figsize = size, swap = Did_Swap, days_since=swap_date, xlim=None, ylim=None)

        ## Individual P
        MSF.plot_one_series(Pendocell['elapsed_days'], Pendocell['Pendo_P1'], name1="Pendo_P1", col = 'darkgreen', figsize = size, 
                        title="P1: Raw PendoTech Data", swap = Did_Swap, days_since=swap_date, xlim=None, ylim=None)
        MSF.plot_one_series(Pendocell['elapsed_days'], Pendocell['Pendo_P2'], name1="Pendo_P2", col = 'navy', figsize = size,
                        title="P2: Raw PendoTech Data", swap = Did_Swap, days_since=swap_date, xlim=None, ylim=None, nbins_y=5)
        MSF.plot_one_series(Pendocell['elapsed_days'], Pendocell['Pendo_P3'], name1="Pendo_P3", col = 'maroon', figsize = size, 
                        title="P3: Raw PendoTech Data", swap = Did_Swap, days_since=swap_date, xlim=None, ylim=None)

        #TMP Plot raw
        MSF.plot_one_series(Pendocell['elapsed_days'], PendoTMP, name1="TMP", col = 'indigo',
                        title="Raw PendoTech TMP Data", figsize=size, swap = Did_Swap, days_since=swap_date, xlim=None, ylim=None)
    
    #endregion
    #-----------------------------------------------------------------------------------------------------------------------------
    #%%
    #region P - Raw Subsec
    if P_Subsec:
        reload(MSF)
        day = 1.1
        #Building subsection
        t0 = Pendocell.index[0]
        start = t0 + pd.Timedelta(days=day)
        end = t0 + pd.Timedelta(days=day + 0.001)
        subset = Pendocell.loc[(Pendocell.index >= start) & (Pendocell.index <= end)].copy()
        x_days = (subset.index - t0) / pd.Timedelta(days=1) - day
        x_minutes = x_days * 24 * 60

        #Individual P in minutes and PSI
        MSF.plot_one_series(x_minutes, subset['Pendo_P1']/68.948, name1="P1", col = 'darkgreen',
                        title="Real Process: P1 Pressure Profile", ylabel="Pressure (PSI)", xlabel="Time (min)",
                        figsize = size)
        MSF.plot_one_series(x_minutes, subset['Pendo_P2']/68.948, name1="P2", col = 'navy',
                        title="Real Process: P2 Pressure Profile", ylabel="Pressure (PSI)", xlabel="Time (min)",
                        figsize = size, nbins_y=5)
        MSF.plot_one_series(x_minutes, subset['Pendo_P3']/68.948, name1="P3", col = 'maroon',
                        title="Real Process: P3 Pressure Profile", ylabel="Pressure (PSI)", xlabel="Time (min)",
                        figsize = size)
        
        # # Write subsection to CSV for CAPSTONE GROUP
        # subset_out = subset.copy()
        # subset_out.insert(0, "x_minutes", x_minutes.values)
        # subset_out.insert(1, "P1", subset['Pendo_P1']/68.948)
        # subset_out.insert(2, "P2", subset['Pendo_P2']/68.948)
        # subset_out.insert(3, "P3", subset['Pendo_P3']/68.948)

        # out_name = f"ATF2_Small_Dataset.csv"

        # subset_out.to_csv(out_name, index=True)
        # print(f"Subset written to: {out_name}")

        ################# All #####################
        fig, axes = plt.subplots(3, 1, figsize=(8,8), sharex=True)

        # All key timepoints
        axes[0].set_ylabel('Pressure (mbar)')
        axes[0].grid(True)
        axes[1].set_ylabel('Pressure (mbar)')
        axes[1].grid(True)
        axes[2].set_xlabel('Elapsed Time (min)')
        axes[2].set_ylabel('Pressure (mbar)')
        axes[2].grid(True)

        # P1
        axes[0].plot(x_minutes, subset['Pendo_P1'], label='P1', linestyle='-', color='darkgreen')

        # P2
        axes[2].plot(x_minutes, subset['Pendo_P2'], label='P2', linestyle='-', color='navy')

        # P3
        axes[1].plot(x_minutes, subset['Pendo_P3'], label='P3', linestyle='-', color='maroon')

        for ax in axes:
            ax.margins(x=0)

        axes[2].locator_params(axis='y', nbins=5)
        # --- Make room for legend ---
        plt.tight_layout(rect=[0, 0, 0.85, 1])
        plt.show()

    #endregion
    #-----------------------------------------------------------------------------------------------------------------------------
    #%%
    #region P - Bleached
    #Bleaching Pendo_P1 data
    results_Pendo_P1 = MSF.analyze_oscillations(time = Pendocell.index.tz_localize(None), 
                                        pressure = Pendocell['Pendo_P1'], x_units ='days', ref_time=runStart, 
                                        plot = False)
    tbl_Pendo_P1 = MSF.build_time_index(results_Pendo_P1, resample_rule='1h'); hMean_Pendo_P1 = tbl_Pendo_P1['hourly_mean']
    Diff_Pendo_P1 = hMean_Pendo_P1['p_max_mean'] - hMean_Pendo_P1['p_min_mean']

    #Bleaching Pendo_P2 data
    results_Pendo_P2 = MSF.analyze_oscillations(time = Pendocell.index.tz_localize(None), 
                                        pressure = Pendocell['Pendo_P2'], x_units ='days', ref_time=runStart,
                                        plot = False)
    tbl_Pendo_P2 = MSF.build_time_index(results_Pendo_P2, resample_rule='1h'); hMean_Pendo_P2 = tbl_Pendo_P2['hourly_mean']
    Diff_Pendo_P2 = hMean_Pendo_P2['p_max_mean'] - hMean_Pendo_P2['p_min_mean']

    #Bleaching Pendo_P3 data
    results_Pendo_P3 = MSF.analyze_oscillations(time = Pendocell.index.tz_localize(None), 
                                        pressure = Pendocell['Pendo_P3'], x_units ='days', ref_time=runStart,
                                        plot = False)
    tbl_Pendo_P3 = MSF.build_time_index(results_Pendo_P3, resample_rule='1h'); hMean_Pendo_P3 = tbl_Pendo_P3['hourly_mean']
    Diff_Pendo_P3 = hMean_Pendo_P3['p_max_mean'] - hMean_Pendo_P3['p_min_mean']


    if P_Bleached:
        reload(MSF)
        
        ################## Pendo_P1 ###################
        #Bleached Pendo_P1 Plot
        MSF.plot_three_series(hMean_Pendo_P1['elapsed_days'], hMean_Pendo_P1['p_max_mean'], hMean_Pendo_P1['p_min_mean'], 
                        hMean_Pendo_P1['p_mid_mean'], 
                        name1="Pressurize Step", name2="Exhaust Step", name3="Average", 
                        col1 = 'limegreen', col2 = 'mediumseagreen', col3 = 'lime',
                        title="Cleaned PendoTech P1 Data", 
                        figsize=size, swap = Did_Swap, days_since=swap_date, xlim=None, ylim=None)

        ################## Pendo_P2 ###################
        #Bleached Pendo_P2 Plot
        MSF.plot_three_series(hMean_Pendo_P2['elapsed_days'], hMean_Pendo_P2['p_max_mean'], hMean_Pendo_P2['p_min_mean'],
                        hMean_Pendo_P2['p_mid_mean'],
                        name1="Pressurize Step", name2="Exhaust Step", name3="Average",
                        col1 = 'dodgerblue', col2 = 'blue', col3 = 'cyan',
                        title="Cleaned PendoTech P2 Data",
                        figsize=size, swap = Did_Swap, days_since=swap_date, xlim=None, ylim=None, nbins_y=5)

        ################## Pendo_P3 ###################
        #Bleached Pendo_P3 Plot
        MSF.plot_three_series(hMean_Pendo_P3['elapsed_days'], hMean_Pendo_P3['p_max_mean'], hMean_Pendo_P3['p_min_mean'], 
                        hMean_Pendo_P3['p_mid_mean'], 
                        name1="Pressurize Step", name2="Exhaust Step", name3="Average", 
                        col1 = 'indianred', col2 = 'salmon', col3 = 'red',
                        title="Cleaned PendoTech P3 Data", 
                        figsize=size, swap = Did_Swap, days_since=swap_date, xlim=None, ylim=None)


        ################## ALL ###################
        #Bleached Pendo_P1, Pendo_P2, and Pendo_P3
        MSF.plot_three_series(hMean_Pendo_P2['elapsed_days'], hMean_Pendo_P1['p_mid_mean'], hMean_Pendo_P2['p_mid_mean'], 
                        hMean_Pendo_P3['p_mid_mean'], 
                        name1="P1 Average", name2="P2 Average", name3="P3 Average", 
                        col1 = 'lime', col2 = 'cyan', col3 = 'red',
                        title="Cleaned PendoTech Data Averages", 
                        figsize=size, swap = Did_Swap, days_since=swap_date, xlim=None, ylim=None)

    ################## Peaks ###################
    if P_eaks:
        MSF.plot_one_series(hMean_Pendo_P1['elapsed_days'], Diff_Pendo_P1, name1="P1: Peak-to-Peak Amplitude", col = 'olive',
                            title="Cleaned PendoTech P1 Data", 
                            figsize=size, swap = Did_Swap, days_since=swap_date, xlim=None, ylim=None)
        MSF.plot_one_series(hMean_Pendo_P2['elapsed_days'], Diff_Pendo_P2, name1="P2: Peak-to-Peak Amplitude", col = 'teal',
                            title="Cleaned PendoTech P2 Data",
                            figsize=size, swap = Did_Swap, days_since=swap_date, xlim=None, ylim=None, nbins_y=5)
        MSF.plot_one_series(hMean_Pendo_P3['elapsed_days'], Diff_Pendo_P3, name1="Pendo_P3: Peak-to-Peak Amplitude", col = 'crimson',
                            title="Cleaned PendoTech Pendo_P3 Data", 
                            figsize=size, swap = Did_Swap, days_since=swap_date, xlim=None, ylim=None)

        #Bleached Pendo_P1, Pendo_P2, and Pendo_P3
        MSF.plot_three_series(hMean_Pendo_P3['elapsed_days'], Diff_Pendo_P1, Diff_Pendo_P2, Diff_Pendo_P3, 
                            name1="P1", name2="P2", name3="P3", 
                            col1 = 'olive', col2 = 'teal', col3 = 'crimson',
                            title="Peak-to-Peak Amplitudes of Cleaned PendoTech Data", 
                            figsize=size, swap = Did_Swap, days_since=swap_date, xlim=None, ylim=None)

        if P_TMP:
            ################## TMP ###################    
            #Bleaching TMP data
            results_TMP = MSF.analyze_oscillations(time = PendoTMP.index.tz_localize(None), 
                                            pressure = PendoTMP, x_units ='days', ref_time=runStart,
                                            plot = False)
            tbl_TMP = MSF.build_time_index(results_TMP, resample_rule='1h'); hMean_Pendo_TMP = tbl_TMP['hourly_mean']

            #Plotting Bleached TMP
            MSF.plot_three_series(hMean_Pendo_TMP['elapsed_days'], hMean_Pendo_TMP['p_max_mean'], hMean_Pendo_TMP['p_min_mean'],
                            hMean_Pendo_TMP['p_mid_mean'],
                            name1="Pressurize Step", name2="Exhaust Step", name3="Average",
                            col1 = 'rebeccapurple', col2 = 'plum', col3 = 'violet',
                            title="Cleaned PendoTech TMP Data",
                            figsize=size, swap = Did_Swap, days_since=swap_date, xlim=None, ylim=None)

    ################## All ###################
    All = True
    if All:
        fig, axes = plt.subplots(3, 1, figsize=(10,8), sharex=True)

        # All key timepoints
        axes[0].set_ylabel('Pressure (mbar)', fontsize=_FS-3)
        if Did_Swap:
            axes[0].text(swap_date-0.6, 0.4, "ATF Swap", transform=axes[0].get_xaxis_transform(), fontsize=_FS-4,
                        color="black", rotation=90, horizontalalignment="center", verticalalignment="bottom", fontstyle="italic")
        axes[1].set_ylabel('Pressure (mbar)', fontsize=_FS-3)
        axes[2].set_xlabel('Days Post Inoculation', fontsize=_FS-3)
        axes[2].set_ylabel('Pressure (mbar)', fontsize=_FS-3)

        # P1
        axes[0].plot(hMean_Pendo_P1['elapsed_days'], hMean_Pendo_P1['p_max_mean'], linestyle='--', color='#49644E', label='P1 Pressurize')
        axes[0].plot(hMean_Pendo_P1['elapsed_days'], hMean_Pendo_P1['p_mid_mean'], linestyle='-', color='#8BA988', label='P1 Average')
        axes[0].plot(hMean_Pendo_P1['elapsed_days'], hMean_Pendo_P1['p_min_mean'], linestyle='-.', color='#312E06', label='P1 Exhaust')

        # P2
        axes[2].plot(hMean_Pendo_P2['elapsed_days'], hMean_Pendo_P2['p_max_mean'], linestyle='--', color='#6396E2', label='P2 Pressurize')
        axes[2].plot(hMean_Pendo_P2['elapsed_days'], hMean_Pendo_P2['p_mid_mean'], linestyle='-', color='#98B9EB', label='P2 Average')
        axes[2].plot(hMean_Pendo_P2['elapsed_days'], hMean_Pendo_P2['p_min_mean'], linestyle='-.', color='#0B2C66', label='P2 Exhaust')

        # P3
        axes[1].plot(hMean_Pendo_P3['elapsed_days'], hMean_Pendo_P3['p_max_mean'], linestyle='--', color='#DB629F', label='P3 Pressurize')
        axes[1].plot(hMean_Pendo_P3['elapsed_days'], hMean_Pendo_P3['p_mid_mean'], linestyle='-', color='#F88C9D', label='P3 Average')
        axes[1].plot(hMean_Pendo_P3['elapsed_days'], hMean_Pendo_P3['p_min_mean'], linestyle='-.', color='#963153', label='P3 Exhaust')

        axes[0].locator_params(axis='y', nbins=8)
        axes[1].locator_params(axis='y', nbins=7)
        axes[2].locator_params(axis='y', nbins=6)

        # Combined legend for all three subplots, placed to the right of the figure
        handles_all, labels_all = [], []
        for ax in axes:
            ax.margins(x=0)
            ax.tick_params(labelsize=_FS-3)
            h, l = ax.get_legend_handles_labels()
            handles_all.extend(h)
            labels_all.extend(l)
        fig.legend(handles_all, labels_all, loc='center left', bbox_to_anchor=(0.84, 0.5), fontsize=_FS-4)

        plt.xlim(left=0)
        plt.tight_layout(rect=[0, 0, 0.85, 1])

        # ATF Swap line spanning all three subplots, including the gaps between
        # them. axvline is clipped to its own axes, so a single continuous line
        # across the whole figure has to be drawn in figure coordinates instead:
        # convert swap_date (a data x-value, identical on all axes since
        # sharex=True) to a figure-fraction x, then run a Line2D from the top of
        # the first subplot to the bottom of the last using their bounding boxes.
        if Did_Swap:
            x_disp = axes[0].transData.transform((swap_date, 0))[0]
            x_fig = fig.transFigure.inverted().transform((x_disp, 0))[0]
            y_top = axes[0].get_position().y1
            y_bot = axes[-1].get_position().y0
            swap_line = plt.Line2D([x_fig, x_fig], [y_bot, y_top], transform=fig.transFigure,
                                    color='black', linestyle='--', linewidth=1.5)
            fig.add_artist(swap_line)

        plt.show()

    #endregion
    #-----------------------------------------------------------------------------------------------------------------------------
    #%%
    #region XCell - Raw
    if X_Raw:
        XPell_Elapsed = (XPell.index - runStart) / pd.Timedelta(days=1)
        XPell_P2_AVG = (XPell['ATF-P2-Average-Exhaust'] + XPell['ATF-P2-Average-Pressure'])/2
        
        #Pre-Processed XCell_P2 Plot
        MSF.plot_three_series(XPell_Elapsed, XPell['ATF-P2-Average-Pressure'],
                        XPell['ATF-P2-Average-Exhaust'], XPell_P2_AVG,
                        name1="Pressurize Step", name2="Exhaust Step", name3="Average",
                        col1 = 'dodgerblue', col2 = 'blue', col3 = 'cyan',
                        title="Raw XCell P2 Data: ATF A", swap = Did_Swap, days_since=swap_date, xlim=None, ylim=None, figsize=size, nbins_y=5)

        ###############################################################################

        #Averaging Pendo_P3
        XPell_P3_AVG = (XPell['ATF-P3-Average-Exhaust'] + XPell['ATF-P3-Average-Pressure'])/2

        #Pre-Processed XCell P3 Plot
        MSF.plot_three_series(XPell_Elapsed, XPell['ATF-P3-Average-Pressure'], 
                        XPell['ATF-P3-Average-Exhaust'], XPell_P3_AVG,
                        name1="Pressurize Step", name2="Exhaust Step", name3="Average", 
                        col1 = 'indianred', col2 = 'salmon', col3 = 'red',
                        title="Raw XCell P3 Data: ATF A", swap = Did_Swap, days_since=swap_date, xlim=None, ylim=None, figsize=size)

    #endregion
    #-----------------------------------------------------------------------------------------------------------------------------
    #%%
    #region XCell- Cleaned
    XPell_Clean = MSF.filter_and_average(XPell)
    XPell_Clean_Elapsed = (XPell_Clean.index - runStart) / pd.Timedelta(days=1)
    XPell_Clean_P2_AVG = (XPell_Clean['ATF-P2-Average-Exhaust'] + XPell_Clean['ATF-P2-Average-Pressure'])/2
    XPell_Clean_P3_AVG = (XPell_Clean['ATF-P3-Average-Exhaust'] + XPell_Clean['ATF-P3-Average-Pressure'])/2

    if X_Clean:        
        #Pre-Processed XCell_P2 Plot
        MSF.plot_three_series(XPell_Clean_Elapsed, XPell_Clean['ATF-P2-Average-Pressure'],
                        XPell_Clean['ATF-P2-Average-Exhaust'], XPell_Clean_P2_AVG,
                        name1="Pressurize Step", name2="Exhaust Step", name3="Average",
                        col1 = 'dodgerblue', col2 = 'blue', col3 = 'cyan',
                        title="Cleaned XCell P2 Data: ATF A", swap = Did_Swap, days_since=swap_date, xlim=None, ylim=None, figsize=size, nbins_y=5)

        #Pre-Processed XCell P3 Plot
        MSF.plot_three_series(XPell_Clean_Elapsed, XPell_Clean['ATF-P3-Average-Pressure'], 
                        XPell_Clean['ATF-P3-Average-Exhaust'], XPell_Clean_P3_AVG,
                        name1="Pressurize Step", name2="Exhaust Step", name3="Average", 
                        col1 = 'indianred', col2 = 'salmon', col3 = 'red',
                        title="Cleaned XCell P3 Data: ATF A", swap = Did_Swap, days_since=swap_date, xlim=None, ylim=None, figsize=size)

    # endregion
    #-----------------------------------------------------------------------------------------------------------------------------
    #%%
    #region XCell + Pendo
    if P_XCell: 
        ################## P2 ###################
        #Plotting Pendo_P2 and XCell_P2 together
        fig, ax1 = plt.subplots(figsize=size)

        ax1.plot(hMean_Pendo_P2['elapsed_days'], hMean_Pendo_P2['p_max_mean'], label='PendoTech P2 Pressurize Step', color='dodgerblue')
        ax1.plot(hMean_Pendo_P2['elapsed_days'], hMean_Pendo_P2['p_mid_mean'], label='PendoTech P2 Average', color='cyan')
        ax1.plot(hMean_Pendo_P2['elapsed_days'], hMean_Pendo_P2['p_min_mean'], label='PendoTech P2 Exhaust Step', color='blue')

        ax1.plot(XPell_Clean_Elapsed, XPell_Clean['ATF-P2-Average-Pressure'], label='XCell P2 Pressurize Step', color='dodgerblue', linestyle='--')
        ax1.plot(XPell_Clean_Elapsed, XPell_Clean_P2_AVG, label='XCell P2 Average', color='cyan', linestyle='--')
        ax1.plot(XPell_Clean_Elapsed, XPell_Clean['ATF-P2-Average-Exhaust'], label='XCell P2 Exhaust Step', color='blue', linestyle='--')

        ax1.set_xlabel('Days Post Inoculation')
        ax1.set_ylabel('Pressure (mbar)')
        if Did_Swap:
            ax1.axvline(x=swap_date, color='black', linestyle='--', linewidth=1.5, label = 'ATF Swap')

        lines_1, labels_1 = ax1.get_legend_handles_labels()
        ax1.legend(lines_1, labels_1, loc = 'upper left')
        ax1.grid(True)
        ax1.locator_params(axis='y', nbins=5)
        plt.title('PendoTech and XCell P2 Pressure Over Time')
        plt.tight_layout()
        plt.show()

        ################## P3 ###################
        #Plotting Pendo_P2 and XCell_P2 together
        fig, ax1 = plt.subplots(figsize=size)

        ax1.plot(hMean_Pendo_P3['elapsed_days'], hMean_Pendo_P3['p_max_mean'], label='PendoTech P3 Pressurize Step', color='indianred')
        ax1.plot(hMean_Pendo_P3['elapsed_days'], hMean_Pendo_P3['p_mid_mean'], label='PendoTech P3 Average', color='red')
        ax1.plot(hMean_Pendo_P3['elapsed_days'], hMean_Pendo_P3['p_min_mean'], label='PendoTech P3 Exhaust Step', color='salmon')

        ax1.plot(XPell_Clean_Elapsed, XPell_Clean['ATF-P3-Average-Pressure'], label='XCell P3 Pressurize Step', color='indianred', linestyle='--')
        ax1.plot(XPell_Clean_Elapsed, XPell_Clean_P3_AVG, label='XCell P3 Average', color='red', linestyle='--')
        ax1.plot(XPell_Clean_Elapsed, XPell_Clean['ATF-P3-Average-Exhaust'], label='XCell P3 Exhaust Step', color='salmon', linestyle='--')

        ax1.set_xlabel('Days Post Inoculation')
        ax1.set_ylabel('Pressure (mbar)')
        if Did_Swap:
            ax1.axvline(x=swap_date, color='black', linestyle='--', linewidth=1.5, label = 'ATF Swap')

        lines_1, labels_1 = ax1.get_legend_handles_labels()
        ax1.legend(lines_1, labels_1, loc = 'upper left')
        ax1.grid(True)
        plt.title('PendoTech and XCell P3 Pressure Over Time')
        plt.tight_layout()
        plt.show()


    if P_XCell_Peaks:
        ################## Peak 2 Peak ###################
        #Plotting Pendo_P2 and XCell_P2 together
        fig, ax1 = plt.subplots(figsize=size)

        Diff_XCell_P2 = XPell_Clean['ATF-P2-Average-Pressure'] - XPell_Clean['ATF-P2-Average-Exhaust']
        ax1.plot(hMean_Pendo_P2['elapsed_days'], Diff_Pendo_P2, label='PendoTech P2', color='teal')
        ax1.plot(XPell_Clean_Elapsed, Diff_XCell_P2, label='XCell P2', color='teal', linestyle='--')
        
        Diff_XCell_P3 = XPell_Clean['ATF-P3-Average-Pressure'] - XPell_Clean['ATF-P3-Average-Exhaust']
        ax1.plot(hMean_Pendo_P3['elapsed_days'], Diff_Pendo_P3, label='PendoTech P3', color='crimson')
        ax1.plot(XPell_Clean_Elapsed, Diff_XCell_P3, label='XCell P3', color='crimson', linestyle='--')

        ax1.set_xlabel('Days Post Inoculation')
        ax1.set_ylabel('Pressure (mbar)')
        if Did_Swap:
            ax1.axvline(x=swap_date, color='black', linestyle='--', linewidth=1.5, label = 'ATF Swap')

        lines_1, labels_1 = ax1.get_legend_handles_labels()
        ax1.legend(lines_1, labels_1, loc = 'upper left')
        ax1.grid(True)
        ax1.locator_params(axis='y', nbins=5)
        plt.title('PendoTech and XCell Peak to Peak Pressure Over Time')
        plt.tight_layout()
        plt.show()


    # endregion
    #-----------------------------------------------------------------------------------------------------------------------------
    #%% TRUE Plant Data Import  
    #region TRUE Plant
    if Load_TruePlant:
        reload(MSF)
        print("Loading MFCS data...")
        True_Plant_0 = MSF.load_reactor_data(MFCS_data_path)

        if True_Plant_0 is not None:
            print("=" * 50)
            True_Plant, True_Smooth = MSF.Surge_Flowrate(True_Plant_0, runStart, resam ='1.8h', event_rate_threshold=0.5)

            #Calculate flux from mL/min (Reminder: 0.13 m^2 filter area, converting mL to L and minutes to days)
            True_Smooth['Flux'] = [flow * 60 / 1000 / 0.13 for flow in True_Smooth["Flowrate_Surge_Cleaned"]]
            
            MSF.plot_one_series(True_Plant['elapsed_days'], True_Plant["FWEIGHT_A_Value_g"]/1000, 
                                name1="Surge Vessel (Scale A)", col = 'orange', title="True Plant Data: Surge Weight", figsize=size, 
                                xlim=None, ylabel="Weight (kg)")
            
            MSF.plot_one_series(True_Smooth['elapsed_days'], True_Smooth["Flowrate_Surge_Cleaned"], 
                                name1="Surge Vessel (Scale A)", col = 'orange', title="Permeate Flowrate via Surge Tank", figsize=size, 
                                xlim=None, ylabel="Flowrate (mL/min)")
        
    # endregion
    #-----------------------------------------------------------------------------------------------------------------------------
    # #%% DIGI Plant 
    #region DIGI Plant
    if Load_DigitalPlant:
        with MongoClient("mongodb://localhost:27017") as mongo_client:
            db = mongo_client["Reactor-Runs"]
            col = db["BR-20260126-L-CHO-Digital-Plant"]

            cursor = col.find(
            {'document_name': 'control_document'},
            {
                #Descriptors
                "_id": 0,
                # "plant_id": 1,
                # "document_description": 1,

                #Various Values
                # "var_names": 1,
                # "calibrations": 1,
                # "osmo_calibrations": 1,
                # "state_variables": 1,
                # "initial_process_inputs": 1,
                # "time_settings": 1,
                # "growth_rates": 1,
                # "q_growth_inhibitors": 1,
                # "r_growth_inhibitors": 1,
                # "lb_harvest_perfusion": 1,
                # "control_constraints": 1,
                # "inputs_extra": 1,
                # "exception_handling": 1,
                # "options": 1,
                # "extra_variables": 1,
                # "scaled_constraints": 1,

                #Controller specific
                # "controlled_variables": 1,
                # "manipulated_variables": 1,
                "online_measurements": 1,
                "online_measurements_raw": 1,
                # "offline_measurements": 1,

                #Timing 
                "timestamp": 1,
                "seconds_into_the_process": 1
                # "timestamp_actual": 1
                # "experiment_name": 1
            }).sort("timestamp", 1) #sorting in ascending order according to time

            Digi_docs = list(cursor)
            print("Documents loaded:", len(Digi_docs))

        Digi_df = pd.DataFrame(Digi_docs)
        Digi_sort = MSF.convert_mongo_timestamp(Digi_df, "timestamp")
        Digi_Plant = MSF.flat_dataframe(Digi_sort)
        Digi_Plant['elapsed_days'] = [t / 86400 for t in Digi_Plant['seconds_into_the_process']]

        # Total flows estimated via pump
        total_permeate_estimated = sum(Digi_Plant['harvest_flow_online_measurements'][i] for i in range(len(Digi_Plant['harvest_flow_online_measurements'])))*2/24 #Converting to L
        print("Produced", f"{total_permeate_estimated:.2f}", "L of permeate in total")

        ######################################################
        #permeate estimated in region
        perm_region_start = 0
        perm_region_end = 37
        permeate_estimated = sum(Digi_Plant['harvest_flow_online_measurements'][i] for i in range(len(Digi_Plant['harvest_flow_online_measurements'])) if Digi_Plant['elapsed_days'][i]>=perm_region_start and Digi_Plant['elapsed_days'][i]<=perm_region_end)*2/24
        average_flowrate = permeate_estimated/(perm_region_end-perm_region_start)/24/60*1000
        print("Produced", f"{permeate_estimated:.2f}", "L of permeate between day", perm_region_start, "and day", perm_region_end)
        print("Average flowrate was", f"{average_flowrate:.2f}", "mL/min between day", perm_region_start, "and day", perm_region_end)

        permFlow_mLmin = [flow / 1.44 for flow in Digi_Plant['harvest_flow_online_measurements']] #Converting to mL/min
        Digi_Plant['permeate_flow_mLmin'] = permFlow_mLmin
        #plotting flowrates as a check
        MSF.plot_one_series(Digi_Plant['elapsed_days'], Digi_Plant['permeate_flow_mLmin'], 
                            name1="A", col = 'coral', title="Permeate Flowrate via Pump", figsize=size, 
                            xlim=None, ylabel="Flowrate (mL/min)")
        
        #Calculate flux from mL/min (Reminder: 0.13 m^2 filter area, converting mL to L and minutes to days)
        Digi_Plant['Flux'] = [flow * 60 / 1000 / 0.13 for flow in Digi_Plant['harvest_flow_online_measurements']]
        
    # endregion
    #-----------------------------------------------------------------------------------------------------------------------------
#%% OTHER PLOTS

_FS = 18  # shared font size for Pendo subsection figures
if Other_Plots:
    

    #region OTHER Plotting
    Tempshift_down = pd.to_datetime("2026-02-20T18:00:00") #When was the temp shift from 36.8 to 34
    t_shift_down = (Tempshift_down - runStart).total_seconds() / (24 * 3600)  # Convert to days
    Tempshift_up = pd.to_datetime("2026-03-02T14:00:00") #When was the temp shift from 34 to 36.8
    t_shift_up = (Tempshift_up - runStart).total_seconds() / (24 * 3600)  # Convert to days
    AF_Bolus_Startdate = pd.to_datetime("2026-02-28T13:45:00") #When was Antifoam addition
    AF_Bolus_Start = (AF_Bolus_Startdate - runStart).total_seconds() / (24 * 3600)  # Convert to days
    AF_Bolus_Duration = 3.5 /24 #Duration of Antifoam bolus in days (3.5 hours)
    print("ATF Temp Shift Down:", f"{t_shift_down:.2f}", "days into run")
    print("ATF Temp Shift Up:", f"{t_shift_up:.2f}", "days into run")
    print("Antifoam Bolus:", f"{AF_Bolus_Start:.2f}", "days into run")

    #region P1
    ################## P1 ###################
    P1 = False
    if P1:
        #Plotting Pendo_P2
        fig, ax1 = plt.subplots(figsize=size)

        ax1.plot(hMean_Pendo_P1['elapsed_days'], hMean_Pendo_P1['p_max_mean'], label='Pressurize Step', color='#96CB29')
        ax1.plot(hMean_Pendo_P1['elapsed_days'], hMean_Pendo_P1['p_mid_mean'], label='Average', color='#007E00')
        ax1.plot(hMean_Pendo_P1['elapsed_days'], hMean_Pendo_P1['p_min_mean'], label='Exhaust Step', color='#3CB371')

        ax1.set_xlabel('Days Post Inoculation')
        ax1.set_ylabel('Pressure (mbar)')
        ax1.axvspan(xmin=10, xmax=14, color='orange', alpha = 0.3, label='Utility Issue')
        if Did_Swap:
            ax1.axvline(x=swap_date, color='black', linestyle='--', linewidth=1.5, label = 'ATF Swap')
        ax1.axvline(x=t_shift_down, color='blue', linestyle='-.', linewidth=1.5, label = 'Temp Shift to 33°C')
        ax1.axvline(x=t_shift_up, color='red', linestyle=':', linewidth=1.5, label = 'Temp Shift to 36.8°C')
        ax1.axvspan(xmin=AF_Bolus_Start, xmax=AF_Bolus_Start + AF_Bolus_Duration, color='gray', alpha=0.3, label='Antifoam Bolus')

        ax2 = ax1.twinx()
        ax2.spines['right'].set_color('#FF9933')  # Make the third y-axis visible
        ax2.tick_params(axis='y', colors='#FF9933')  # Set the tick color for the third y-axis
        ax2.set_ylabel(r'Flux (L m$^{-2}$ hr$^{-1}$)', color='#FF9933')
        ax2.plot(Digi_Plant['elapsed_days'], Digi_Plant['Flux'], label="Flux Via Pump Speed", color = '#FF9933', linestyle='--') #PUMP SPEED FLUX
        # ax2.plot(True_Smooth['elapsed_days'], True_Smooth['Flux'], label="Flux Via Surge Tank", color = 'orange', linestyle=':') #SURGE TANK FLUX
        # ax2.plot(Digi_Plant['elapsed_days'], Digi_Plant['harvest_flow_online_measurements'], label="Permeate Pump Flowrate", color = 'orange', linestyle='--') #PUMP SPEED FLUX


        ax3 = ax1.twinx()  # Create a third y-axis
        ax3.spines['right'].set_position(('outward', 60))  # Move the third y-axis outward
        ax3.spines['right'].set_color('#003300')  # Make the third y-axis visible
        ax3.tick_params(axis='y', colors='#003300')  # Set the tick color for the third y-axis
        ax3.set_ylabel(r'Cell Density (cells $\times 10^6$/mL)', color='#003300')
        ax3.plot(Digi_Plant['elapsed_days'], Digi_Plant['vcd_via_viamass_online_measurements'], label="VCD (Viamass)", color='#003300', linestyle='-.')

        lines_1, labels_1 = ax1.get_legend_handles_labels()
        lines_2, labels_2 = ax2.get_legend_handles_labels()
        lines_3, labels_3 = ax3.get_legend_handles_labels()
        ax1.legend(lines_1 + lines_2 + lines_3, labels_1 + labels_2 + labels_3, loc = 'upper left')
        # ax1.grid(True)
        plt.title('PendoTech Sensor P1 Pressure Over Time')
        plt.tight_layout()
        plt.show()
    #endregion
    #region P2
    ################## P2 ###################
    #Plotting Pendo_P2
    P2 = False
    if P2:
        fig, ax1 = plt.subplots(figsize=size)

        ax1.plot(hMean_Pendo_P2['elapsed_days'], hMean_Pendo_P2['p_max_mean'], label='Pressurize Step', color='#2594FF')
        ax1.plot(hMean_Pendo_P2['elapsed_days'], hMean_Pendo_P2['p_mid_mean'], label='Average', color='#00BCFF')
        ax1.plot(hMean_Pendo_P2['elapsed_days'], hMean_Pendo_P2['p_min_mean'], label='Exhaust Step', color='#2C59DE')

        ax1.set_xlabel('Days Post Inoculation')
        ax1.set_ylabel('Pressure (mbar)')
        ax1.axvspan(xmin=10, xmax=14, color='orange', alpha = 0.3, label='Utility Issue')
        if Did_Swap:
            ax1.axvline(x=swap_date, color='black', linestyle='--', linewidth=1.5, label = 'ATF Swap')
        ax1.axvline(x=t_shift_down, color='blue', linestyle='-.', linewidth=1.5, label = 'Temp Shift to 33°C')
        ax1.axvline(x=t_shift_up, color='red', linestyle=':', linewidth=1.5, label = 'Temp Shift to 36.8°C')
        ax1.axvspan(xmin=AF_Bolus_Start, xmax=AF_Bolus_Start + AF_Bolus_Duration, color='gray', alpha=0.3, label='Antifoam Bolus')

        ax2 = ax1.twinx()
        ax2.spines['right'].set_color('#FF9933')  # Make the third y-axis visible
        ax2.tick_params(axis='y', colors='#FF9933')  # Set the tick color for the third y-axis
        ax2.set_ylabel(r'Flux (L m$^{-2}$ hr$^{-1}$)', color='#FF9933')
        ax2.plot(Digi_Plant['elapsed_days'], Digi_Plant['Flux'], label="Flux Via Pump Speed", color = '#FF9933', linestyle='--') #PUMP SPEED FLUX
        # ax2.plot(True_Smooth['elapsed_days'], True_Smooth['Flux'], label="Flux Via Surge Tank", color = 'orange', linestyle=':') #SURGE TANK FLUX
        # ax2.plot(Digi_Plant['elapsed_days'], Digi_Plant['harvest_flow_online_measurements'], label="Permeate Pump Flowrate", color = 'orange', linestyle='--') #PUMP SPEED FLUX

        ax3 = ax1.twinx()  # Create a third y-axis
        ax3.spines['right'].set_position(('outward', 60))  # Move the third y-axis outward
        ax3.spines['right'].set_color('#003300')  # Make the third y-axis visible
        ax3.tick_params(axis='y', colors='#003300')  # Set the tick color for the third y-axis
        ax3.set_ylabel(r'Cell Density (cells $\times 10^6$/mL)', color='#003300')
        ax3.plot(Digi_Plant['elapsed_days'], Digi_Plant['vcd_via_viamass_online_measurements'], label="VCD (Viamass)", color='#003300', linestyle='-.')

        lines_1, labels_1 = ax1.get_legend_handles_labels()
        lines_2, labels_2 = ax2.get_legend_handles_labels()
        lines_3, labels_3 = ax3.get_legend_handles_labels()
        ax1.legend(lines_1 + lines_2 + lines_3, labels_1 + labels_2 + labels_3, loc = 'upper left')
        ax1.locator_params(axis='y', nbins=5)
        # ax1.grid(True)
        plt.title('PendoTech Sensor P3 Pressure Over Time')
        plt.tight_layout()
        plt.show()
    #endregion
    #region P3
    ################## P3 ###################
    P3 = False
    if P3:
        #Plotting Pendo_P3
        fig, ax1 = plt.subplots(figsize=(20,6))

        # ax1.plot(hMean_Pendo_P3['elapsed_days'], hMean_Pendo_P3['p_max_mean'], label='Pressurize Step', color='indianred')
        ax1.plot(hMean_Pendo_P3['elapsed_days'], hMean_Pendo_P3['p_mid_mean'], label='Average Permeate Pressure', color='#B01D1D')
        # ax1.plot(hMean_Pendo_P3['elapsed_days'], hMean_Pendo_P3['p_min_mean'], label='Exhaust Step', color='salmon')

        ax1.set_xlabel('Days Post Inoculation', fontsize=_FS-3)
        ax1.set_ylabel('Pressure (mbar)', fontsize=_FS-3)
        # ax1.axvspan(xmin=10, xmax=14, color='orange', alpha = 0.3, label='Utility Issue')
        if Did_Swap:
            ax1.axvline(x=swap_date, color='black', linestyle='--', linewidth=1.5, label = 'ATF Swap')
        ax1.axvline(x=t_shift_down, color='blue', linestyle='-.', linewidth=1.5, label = 'Temp Shift to 33°C')
        ax1.axvline(x=t_shift_up, color='red', linestyle=':', linewidth=1.5, label = 'Temp Shift to 36.8°C')
        ax1.axvspan(xmin=AF_Bolus_Start, xmax=AF_Bolus_Start + AF_Bolus_Duration, color='gray', alpha=0.3, label='Antifoam Bolus')

        ax2 = ax1.twinx()
        # ax2.spines['right'].set_color('darkorange')  # Make the third y-axis visible
        # ax2.tick_params(axis='y', colors='darkorange')  # Set the tick color for the third y-axis
        # ax2.set_ylabel(r'Flux (L m$^{-2}$ hr$^{-1}$)', color='orange')
        ax2.set_ylabel(r'Permeate Flow (mL/min)', fontsize=_FS-3)
        # ax2.plot(Digi_Plant['elapsed_days'], Digi_Plant['Flux'], label="Flux Via Pump Speed", color = 'orange', linestyle='--') #PUMP SPEED FLUX
        # ax2.plot(True_Smooth['elapsed_days'], True_Smooth['Flux'], label="Flux Via Surge Tank", color = 'orange', linestyle=':') #SURGE TANK FLUX
        ax2.plot(Digi_Plant['elapsed_days'], Digi_Plant['harvest_flow_online_measurements'], label="Permeate Pump Flowrate", color = '#D27D00', linestyle='--') #PUMP SPEED FLUX


        # ax3 = ax1.twinx()  # Create a third y-axis
        # ax3.spines['right'].set_position(('outward', 60))  # Move the third y-axis outward
        # ax3.spines['right'].set_color('darkgreen')  # Make the third y-axis visible
        # ax3.tick_params(axis='y', colors='darkgreen')  # Set the tick color for the third y-axis
        # ax3.set_ylabel(r'Cell Density (cells $\times 10^6$/mL)', color='darkgreen', fontsize=_FS-2)
        # ax3.plot(Digi_Plant['elapsed_days'], Digi_Plant['vcd_via_viamass_online_measurements'], label="VCD (Viamass)", color='darkgreen', linestyle='-.')

        lines_1, labels_1 = ax1.get_legend_handles_labels()
        lines_2, labels_2 = ax2.get_legend_handles_labels()
        # lines_3, labels_3 = ax3.get_legend_handles_labels()
        ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc = 'center left', fontsize=_FS-3)   
        ax1.margins(x=0)
        ax1.tick_params(labelsize=_FS-3)
        ax2.tick_params(labelsize=_FS-3)
        # ax3.tick_params(labelsize=_FS-2)
        # ax1.grid(True)
        # plt.title('PendoTech Sensor P3 Pressure Over Time')
        plt.tight_layout()
        plt.show()
        #endregion
        #region TMP

    ################## TMP ###################
    FSadjust_TMP = _FS-3

    TMP = True
    if TMP:
        plt.figure(figsize=size)
        # True_Plant['cumulative_permeate_L'] = True_Plant['Flowrate_Surge_Cleaned'].cumsum() * 2 / 60 / 24 #Converting mL/min to L/day

        # True_Plant.loc[True_Plant['elapsed_days'] < 3, 'cumulative_permeate_L'] = 0

        # plt.plot(True_Plant['elapsed_days'], True_Plant["cumulative_permeate_L"], 
        #                             label="Surge Vessel", color = 'grey')
        True_Smooth['cumulative_permeate_L'] = True_Smooth['Flowrate_Surge_Cleaned'].cumsum() * 2 / 60 / 24 #Converting mL/min to L/day
        True_Smooth.loc[True_Smooth['elapsed_days'] < 3, 'cumulative_permeate_L'] = 0
        plt.plot(True_Smooth['elapsed_days'], True_Smooth["cumulative_permeate_L"]*100,
                                    label="Surge Vessel", color = '#B01D1D')
        if Did_Swap:
            plt.axvline(x=swap_date, color='black', linestyle='--', linewidth=1.5, label = 'ATF Swap')
        Digi_Plant['cumulative_permeate_L'] = np.cumsum(Digi_Plant['harvest_flow_online_measurements']) * 2 / 24
        plt.plot(Digi_Plant['elapsed_days'], Digi_Plant['cumulative_permeate_L'],
                                    label="Permeate Pump Set Flowrate", color = '#2C59DE', linestyle='-')
        plt.xlabel('Days Post Inoculation', size=FSadjust_TMP)
        plt.ylabel('Estimated Cumulative Permeate Volume (L)', size=FSadjust_TMP) 
        
        plt.legend(loc='upper left', fontsize=FSadjust_TMP)
        plt.tick_params(labelsize=FSadjust_TMP)
        plt.margins(x=0)

        #Plotting Pendo_TMP
        fig, ax1 = plt.subplots(figsize=size)#(20,6))

        # ax1.plot(hMean_Pendo_P3['elapsed_days'], hMean_Pendo_P3['p_max_mean'], label='Pressurize Step', color='indianred')
        ax1.plot(hMean_Pendo_TMP['elapsed_days'], hMean_Pendo_TMP['p_mid_mean'], label='Average TMP', color='#78206E')
        # ax1.plot(hMean_Pendo_P3['elapsed_days'], hMean_Pendo_P3['p_min_mean'], label='Exhaust Step', color='salmon')

        ax1.set_xlabel('Days Post Inoculation', fontsize=FSadjust_TMP+2)
        ax1.set_ylabel('Pressure (mbar)', fontsize=FSadjust_TMP+2)
        # ax1.axvspan(xmin=10, xmax=14, color='orange', alpha = 0.3, label='Utility Issue')
        if Did_Swap:
            ax1.axvline(x=swap_date, color='black', linestyle='--', linewidth=1.5)
            plt.text(swap_date-0.5, -20, "ATF Swap", fontsize=FSadjust_TMP, color="black", rotation= 90, horizontalalignment="center", verticalalignment="bottom", fontstyle="italic")
        # ax1.axvline(x=t_shift_down, color='blue', linestyle='-.', linewidth=1.5, label = 'Temp Shift to 33°C')
        # ax1.axvline(x=t_shift_up, color='red', linestyle=':', linewidth=1.5, label = 'Temp Shift to 36.8°C')
        # ax1.axvspan(xmin=AF_Bolus_Start, xmax=AF_Bolus_Start + AF_Bolus_Duration, color='gray', alpha=0.3, label='Antifoam Bolus')

        ax2 = ax1.twinx()
        # ax2.spines['right'].set_color('darkorange')  # Make the third y-axis visible
        # ax2.tick_params(axis='y', colors='darkorange')  # Set the tick color for the third y-axis
        # ax2.set_ylabel(r'Flux (L m$^{-2}$ hr$^{-1}$)', color='orange')
        ax2.set_ylabel(r'Permeate Flow (mL/min)', fontsize=FSadjust_TMP+2)
        # ax2.plot(Digi_Plant['elapsed_days'], Digi_Plant['Flux'], label="Flux Via Pump Speed", color = 'orange', linestyle='--') #PUMP SPEED FLUX
        # ax2.plot(True_Smooth['elapsed_days'], True_Smooth['Flux'], label="Flux Via Surge Tank", color = 'orange', linestyle=':') #SURGE TANK FLUX
        ax2.plot(Digi_Plant['elapsed_days'], Digi_Plant['harvest_flow_online_measurements'], label="Permeate Pump Set Flowrate", color = '#2C59DE', linestyle='-') #PUMP SPEED FLUX


        # ax3 = ax1.twinx()  # Create a third y-axis
        # ax3.spines['right'].set_position(('outward', 60))  # Move the third y-axis outward
        # ax3.spines['right'].set_color('darkgreen')  # Make the third y-axis visible
        # ax3.tick_params(axis='y', colors='darkgreen')  # Set the tick color for the third y-axis
        # ax3.set_ylabel(r'Cell Density (cells $\times 10^6$/mL)', color='darkgreen', fontsize=_FS-4)
        # ax3.plot(Digi_Plant['elapsed_days'], Digi_Plant['vcd_via_viamass_online_measurements'], label="VCD (Viamass)", color='darkgreen', linestyle='-.')

        lines_1, labels_1 = ax1.get_legend_handles_labels()
        lines_2, labels_2 = ax2.get_legend_handles_labels()
        # lines_3, labels_3 = ax3.get_legend_handles_labels()
        ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc = 'upper left', fontsize=FSadjust_TMP+1)   
        ax1.margins(x=0)
        ax1.tick_params(labelsize=FSadjust_TMP+2)
        ax2.tick_params(labelsize=FSadjust_TMP+2)
        # ax3.tick_params(labelsize=_FS-4)
        # ax1.grid(True)
        # plt.title('PendoTech Sensor P3 Pressure Over Time')
        plt.tight_layout()
        plt.show()
    #endregion
    #region All Averages
    ################# All Averages #####################
    #%% All Averages
    All_Avg = False
    if All_Avg:
        fig, ax = plt.subplots(figsize=(10,8))

        ax.set_xlabel('Days Post Inoculation', fontsize=_FS-3)
        ax.set_ylabel('Pressure (mbar)', fontsize=_FS-3)

        ax.plot(hMean_Pendo_P1['elapsed_days'], hMean_Pendo_P1['p_mid_mean'], linestyle='-', color='#8BA988', label='P1 Average')
        ax.plot(hMean_Pendo_P2['elapsed_days'], hMean_Pendo_P2['p_mid_mean'], linestyle='-', color='#98B9EB', label='P2 Average')
        ax.plot(hMean_Pendo_P3['elapsed_days'], hMean_Pendo_P3['p_mid_mean'], linestyle='-', color='#F88C9D', label='P3 Average')

        if Did_Swap:
            ax.text(swap_date-0.6, 0.05, "ATF Swap", transform=ax.get_xaxis_transform(), fontsize=_FS-4,
                    color="black", rotation=90, horizontalalignment="center", verticalalignment="bottom", fontstyle="italic")
            ax.axvline(x=swap_date, color='black', linestyle='--', linewidth=1.5)

        ax.locator_params(axis='y', nbins=8)
        # ax.legend(loc='upper left', fontsize=_FS-4)
        ax.margins(x=0)
        ax.tick_params(labelsize=_FS-3)

        plt.xlim(left=0)
        plt.show()
    #endregion
    ############################################
    #region Peak-to-Peak
    #Peak to peaks
    P2P = False
    if P2P:
        fig, ax1 = plt.subplots(figsize=size)

        ax1.plot(hMean_Pendo_P3['elapsed_days'], Diff_Pendo_P1, label='P1', color='#96CB29')
        ax1.plot(hMean_Pendo_P3['elapsed_days'], Diff_Pendo_P2, label='P2', color='#002060')
        ax1.plot(hMean_Pendo_P3['elapsed_days'], Diff_Pendo_P3, label='P3', color='#B01D1D')

        ax1.set_xlabel('Days Post Inoculation')
        ax1.set_ylabel('Pressure (mbar)')
        ax1.axvspan(xmin=10, xmax=14, color='orange', alpha = 0.3, label='Utility Issue')
        if Did_Swap:
            ax1.axvline(x=swap_date, color='black', linestyle='--', linewidth=1.5, label = 'ATF Swap')
        ax1.axvline(x=t_shift_down, color='blue', linestyle='-.', linewidth=1.5, label = 'Temp Shift to 33°C')
        ax1.axvline(x=t_shift_up, color='red', linestyle=':', linewidth=1.5, label = 'Temp Shift to 36.8°C')
        ax1.axvspan(xmin=AF_Bolus_Start, xmax=AF_Bolus_Start + AF_Bolus_Duration, color='gray', alpha=0.3, label='Antifoam Bolus')

        lines_1, labels_1 = ax1.get_legend_handles_labels()
        ax1.legend(lines_1, labels_1, loc = 'upper left')
        # ax1.grid(True)
        plt.title('Peak-to-Peak Amplitudes of Cleaned PendoTech Data Over Time')
        plt.tight_layout()
        plt.show()
    #endregion
    #
    #region P - Raw Subsec W Labeled
    if P_Subsec:
        reload(MSF)
        day = 30

        #Building subsection
        t0 = Pendocell.index[0]
        start = t0 + pd.Timedelta(days=day)
        end = t0 + pd.Timedelta(days=day + 0.0005)
        subset_raw = Pendocell.loc[(Pendocell.index >= start) & (Pendocell.index <= end)].copy()
        subset_Bleached_P1 = hMean_Pendo_P1.loc[(hMean_Pendo_P1['elapsed_days'] >= day) & (hMean_Pendo_P1['elapsed_days'] <= day + 0.001)].copy()
        subset_Bleached_P2 = hMean_Pendo_P2.loc[(hMean_Pendo_P2['elapsed_days'] >= day) & (hMean_Pendo_P2['elapsed_days'] <= day + 0.001)].copy()
        subset_Bleached_P3 = hMean_Pendo_P3.loc[(hMean_Pendo_P3['elapsed_days'] >= day) & (hMean_Pendo_P3['elapsed_days'] <= day + 0.001)].copy()
        x_days = (subset_raw.index - t0) / pd.Timedelta(days=1) - day
        x_minutes = x_days * 24 * 60

        # #Individual P in minutes and PSI
        # MSF.plot_one_series(x_minutes, subset_raw['Pendo_P1']/68.948, name1="P1", col = 'darkgreen',
        #                 title="Real Process: P1 Pressure Profile", ylabel="Pressure (PSI)", xlabel="Time (min)",
        #                 figsize = size)
        # MSF.plot_one_series(x_minutes, subset_raw['Pendo_P2']/68.948, name1="P2", col = 'navy',
        #                 title="Real Process: P2 Pressure Profile", ylabel="Pressure (PSI)", xlabel="Time (min)",
        #                 figsize = size)
        # MSF.plot_one_series(x_minutes, subset_raw['Pendo_P3']/68.948, name1="P3", col = 'maroon',
        #                 title="Real Process: P3 Pressure Profile", ylabel="Pressure (PSI)", xlabel="Time (min)",
        #                 figsize = size)


        plt.figure(figsize=(8,10))

        # All key timepoints
        plt.ylabel('Pressure (mbar)', fontsize=_FS+1)
        plt.xlabel(f'Minutes Post Inoculation - Day {day}', fontsize=_FS+1)


        subset_Bleached_P1['x_minutes'] = (subset_Bleached_P1['elapsed_days']- day) * 24 * 60
        subset_Bleached_P2['x_minutes'] = (subset_Bleached_P2['elapsed_days'] - day) * 24 * 60
        subset_Bleached_P3['x_minutes'] = (subset_Bleached_P3['elapsed_days'] - day) * 24 * 60

        # P1
        plt.plot(x_minutes, subset_raw['Pendo_P1'], label='P1 - Raw', linestyle='--', color='#031E06')
        # axes[0].axhline(y=subset_Bleached_P1['p_max_mean'].iloc[0], color="#49644E", linestyle='--', label='P1 - Pressurize')
        plt.axhline(y=subset_Bleached_P1['p_mid_mean'].iloc[0], color="#8BA988", linestyle='-', label='P1 - Average')
        # axes[0].axhline(y=subset_Bleached_P1['p_min_mean'].iloc[0], color='#312E06', linestyle='-.', label='P1 - Exhaust')
        # axes[0].legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=_FS-2)

        # P2
        plt.plot(x_minutes, subset_raw['Pendo_P2'], label='P2 - Raw', linestyle='--', color="#001172")
        # axes[2].axhline(y=subset_Bleached_P2['p_max_mean'].iloc[0], color="#6396E2", linestyle='--', label='P2 - Pressurize')
        plt.axhline(y=subset_Bleached_P2['p_mid_mean'].iloc[0], color="#98B9EB", linestyle='-', label='P2 - Average')
        # axes[2].axhline(y=subset_Bleached_P2['p_min_mean'].iloc[0], color="#0B2C66", linestyle='-.', label='P2 - Exhaust')
        # axes[2].legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=_FS-2)
        # P3
        plt.plot(x_minutes, subset_raw['Pendo_P3'], label='P3 - Raw', linestyle='--', color="#8B0C42")
        # axes[1].axhline(y=subset_Bleached_P3['p_max_mean'].iloc[0], color="#DB629F", linestyle='--', label='P3 - Pressurize')
        plt.axhline(y=subset_Bleached_P3['p_mid_mean'].iloc[0], color="#F88C9D", linestyle='-', label='P3 - Average')
        # axes[1].axhline(y=subset_Bleached_P3['p_min_mean'].iloc[0], color="#963153", linestyle='-.', label='P3 - Exhaust')
        plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=_FS-2)
        plt.margins(x=0)
        plt.tick_params(labelsize=_FS+1)


        # --- Collect all handles/labels from all axes ---
        # handles2 = []
        # labels2 = []

        # for ax in axes:
        #     ax.margins(x=0)
        #     ax.tick_params(labelsize=_FS)
        #     h, l = ax.get_legend_handles_labels()
        #     handles2.extend(h)
        #     labels2.extend(l)


        # axes[0].locator_params(axis='y', nbins=7)
        # axes[1].locator_params(axis='y', nbins=8)
        # axes[2].locator_params(axis='y', nbins=6)

        # unique_handles = {}
        # for h, l in zip(handles2, labels2):
        #     unique_handles[l] = h

        # fig.legend(
        #     unique_handles.values(),
        #     unique_handles.keys(),
        #     loc='center left',
        #     bbox_to_anchor=(0.84, 0.5)
        # )

        # plt.tight_layout(rect=[0, 0, 0.85, 1])
        plt.show()




        fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
        plt.tick_params(labelsize=_FS)

        # All key timepoints
        plt.xlabel(f'Minutes Post Inoculation - Day {day}', fontsize=_FS)


        subset_Bleached_P1['x_minutes'] = (subset_Bleached_P1['elapsed_days']- day) * 24 * 60
        subset_Bleached_P2['x_minutes'] = (subset_Bleached_P2['elapsed_days'] - day) * 24 * 60
        subset_Bleached_P3['x_minutes'] = (subset_Bleached_P3['elapsed_days'] - day) * 24 * 60
        

        # P1
        axes[0].plot(x_minutes, subset_raw['Pendo_P1'], label='P1 - Raw', linestyle='-', color='#031E06')
        # axes[0].axhline(y=subset_Bleached_P1['p_max_mean'].iloc[0], color="#49644E", linestyle='--', label='P1 - Pressurize')
        axes[0].axhline(y=subset_Bleached_P1['p_mid_mean'].iloc[0], color="#8BA988", linestyle='-', label='P1 - Average')
        # axes[0].axhline(y=subset_Bleached_P1['p_min_mean'].iloc[0], color='#312E06', linestyle='-.', label='P1 - Exhaust')
        axes[0].legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=_FS-2)
        axes[0].set_ylabel('Pressure (mbar)', fontsize=_FS)

        # P2
        axes[2].plot(x_minutes, subset_raw['Pendo_P2'], label='P2 - Raw', linestyle='-', color="#020931")
        # axes[2].axhline(y=subset_Bleached_P2['p_max_mean'].iloc[0], color="#6396E2", linestyle='--', label='P2 - Pressurize')
        axes[2].axhline(y=subset_Bleached_P2['p_mid_mean'].iloc[0], color="#98B9EB", linestyle='-', label='P2 - Average')
        # axes[2].axhline(y=subset_Bleached_P2['p_min_mean'].iloc[0], color="#0B2C66", linestyle='-.', label='P2 - Exhaust')
        axes[2].legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=_FS-2)
        axes[2].set_ylabel('Pressure (mbar)', fontsize=_FS)

        # P3
        axes[1].plot(x_minutes, subset_raw['Pendo_P3'], label='P3 - Raw', linestyle='-', color="#41061F")
        # axes[1].axhline(y=subset_Bleached_P3['p_max_mean'].iloc[0], color="#DB629F", linestyle='--', label='P3 - Pressurize')
        axes[1].axhline(y=subset_Bleached_P3['p_mid_mean'].iloc[0], color="#F88C9D", linestyle='-', label='P3 - Average')
        # axes[1].axhline(y=subset_Bleached_P3['p_min_mean'].iloc[0], color="#963153", linestyle='-.', label='P3 - Exhaust')
        axes[1].legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=_FS-2)
        axes[1].set_ylabel('Pressure (mbar)', fontsize=_FS)

        # --- Collect all handles/labels from all axes ---
        handles2 = []
        labels2 = []

        for ax in axes:
            ax.margins(x=0)
            ax.tick_params(labelsize=_FS)
            h, l = ax.get_legend_handles_labels()
            handles2.extend(h)
            labels2.extend(l)


        axes[0].locator_params(axis='y', nbins=7)
        axes[1].locator_params(axis='y', nbins=8)
        axes[2].locator_params(axis='y', nbins=6)

        unique_handles = {}
        for h, l in zip(handles2, labels2):
            unique_handles[l] = h

        # fig.legend(
        #     unique_handles.values(),
        #     unique_handles.keys(),
        #     loc='center left',
        #     bbox_to_anchor=(0.84, 0.5)
        # )

        plt.tight_layout(rect=[0, 0, 0.85, 1])
        plt.show()

        ############################################

    #endregion
    #region Productivity vs cumulative permeate
    #%% Productivity vs cumulative permeate
    productivity_g_per_day = False
    if productivity_g_per_day:
        # Daily titer (g/L) -- PLACEHOLDER, increasing 0.1 g/L per day. Add more
        # values (or replace with real titer values) to cover the full run length.
        mAb_Conc = [0, 0, 0, 0, 0.216266667,
                    0.353866667, 0.5696, 0.661066667, 0.954666667, 1.301333333,
                    0.915, 1.088, 1.466666667, 1.565333333, 1.157333333,
                    1.154666667, 0.984, 0.901333333, 0.734133333, 0.630933333,
                    0.457066667, 0.848, 0.742933333, 0.749866667, 0.7192,
                    0.608533333, 0.513333333, 0.5976, 0.685866667, 0.677866667,
                    0.679466667, 0.6816, 0.616266667, 0.5328, 0.357866667,
                    0.287466667, 0.323466667, 0.232266667, 0.183733333] # g/L
        day_numbers = np.arange(1, len(mAb_Conc) + 1)

        # Integrate the cleaned surge flowrate (mL/min) into a permeate volume per
        # calendar day. Each Flowrate_Surge_Cleaned row spans one resampled bin, so
        # volume in that bin = flowrate * bin duration.
        bin_min = True_Smooth['PDatTime__'].diff().dt.total_seconds().median() / 60.0

        daily = True_Smooth.dropna(subset=['Flowrate_Surge_Cleaned']).copy()
        daily['Day'] = np.floor(daily['elapsed_days']).astype(int) + 1  # Day 1 = first 24h post-inoculation

        daily_volume_L = (daily.groupby('Day')['Flowrate_Surge_Cleaned'].sum() * bin_min / 1000.0)
        daily_volume_L = daily_volume_L.reindex(day_numbers, fill_value=0.0)

        cumulative_permeate_L = daily_volume_L.cumsum()
        productivity_g_per_day = daily_volume_L.values * np.array(mAb_Conc)  # g mAb harvested/day

        fig, ax1 = plt.subplots(figsize=size)



        ax2 = ax1.twinx()
        ax2.bar(day_numbers, productivity_g_per_day, color='#BF8BDB', alpha=0.6, label='Daily Productivity')
        ax2.set_ylabel('Productivity (g mAb / day)', fontsize=FSadjust_TMP+2)#, color='#BF8BDB')
        ax1.set_xlabel('Days Post Inoculation', fontsize=FSadjust_TMP+2)
        ax1.set_ylabel('Cumulative Volume (L)', fontsize=FSadjust_TMP+2)

        # ax2.tick_params(axis='y', labelcolor='#BF8BDB')

        ax1.plot(day_numbers, cumulative_permeate_L, color='#49644E', linestyle='-', label='Cumulative Permeate')
        ax1.set_xlabel('Days Post Inoculation', fontsize=FSadjust_TMP+2)
        ax1.set_ylabel('Cumulative Volume (L)', fontsize=FSadjust_TMP+2)#, color='#49644E')
        # ax1.tick_params(axis='y', labelcolor='#49644E')
        # ax1.grid(True)
        ax1.set_zorder(ax2.get_zorder() + 1)  # keep the line visible in front of the bars
        ax1.patch.set_visible(False)

        #ATF Swap - if applicable
        # ax1.axvline(x=swap_date, color='black', linestyle='--', linewidth=1.5)
        # ax1.text(swap_date-0.5, 0.05, "ATF Swap", transform=ax1.get_xaxis_transform(), fontsize=_FS-4,
        #          color="black", rotation=90, horizontalalignment="center", verticalalignment="bottom", fontstyle="italic")
        xticks = day_numbers[(day_numbers - 21) % 3 == 0]
        ax1.set_xticks(xticks)
        lines_1, labels_1 = ax1.get_legend_handles_labels()
        lines_2, labels_2 = ax2.get_legend_handles_labels()
        ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left', fontsize=_FS-3)
        ax1.margins(x=0)
        ax1.tick_params(labelsize=_FS-3)
        ax2.tick_params(labelsize=_FS-3)
        ax1.set_xlim(20.4, 38.6)
        # plt.title('Cumulative Permeate and Daily mAb Productivity')
        plt.tight_layout()
        plt.show()



    #endregion
# %%
export = False
if export:
#region Data Import & export
    #Importing data from MongoDB
    with MongoClient("mongodb://localhost:27017") as mongo_client:
        db = mongo_client.get_database("Reactor-Runs")
        col = db.get_collection("BR-20260126-L-CHO-Pendocell")
        cursor = col.find(
            {},
            {"_id": 0, "time": 1, 
            
            #PENDOTECH DATA
                "Pendo_P1": 1, 
                "Pendo_P2": 1, 
                "Pendo_P3": 1,
            
            #XCELL DATA
            #Various (Uncomment for import)
                "ATF-A-Flowmeter-Data-Quality-(0=Good_1=Sensor-Err_2=Data-Chk-Err_3=Both)": 1,
                "ATF-B-Flowmeter-Data-Quality-(0=Good_1=Sensor-Err_2=Data-Chk-Err_3=Both)": 1,

                "ATF-A-Pressure-Stroke-Time-(ms)": 1,
                # "ATF-A-Exhaust-Stroke-Time-(ms)": 1,
                "ATF-B-Pressure-Stroke-Time-(ms)": 1,
                # "ATF-B-Exhaust-Stroke-Time-(ms)": 1,

                "ATF-A-Flow-Process-Value": 1, 
                # "ATF-A-Flow-Average-Value": 1,
                "ATF-B-Flow-Process-Value": 1,
                # "ATF-B-Flow-Average-Value": 1,

            #ATF A Pressures
                # "ATF-A-Transmembrane-Pressure": 1,

                "ATF-A-P2-Process-Value": 1,
                "ATF-A-P2-Average-Pressure": 1,
                "ATF-A-P2-Average-Exhaust": 1,

                "ATF-A-P3-Process-Value": 1,
                "ATF-A-P3-Average-Pressure": 1,
                "ATF-A-P3-Average-Exhaust": 1,

            #ATF B Pressures
                # "ATF-B-Transmembrane-Pressure": 1,
                
                "ATF-B-P2-Process-Value": 1,
                "ATF-B-P2-Average-Pressure": 1,
                "ATF-B-P2-Average-Exhaust": 1,

                "ATF-B-P3-Process-Value": 1,
                "ATF-B-P3-Average-Pressure": 1,
                "ATF-B-P3-Average-Exhaust": 1,
            }
        ).sort("time", 1) #sorting in ascending order according to time

        # Convert cursor  to a list of documents and convert to utc 
        data = list(cursor)
        print("Documents loaded:", len(data))
        Pendocell = pd.DataFrame(data)
        Pendocell['time'] = pd.to_datetime(Pendocell['time']) - 5 * pd.Timedelta(hours=1) #Converting to datetime and adjusting for timezone (UTC-5)
        Pendocell = Pendocell.set_index('time')

    #Adding time elapsed and time in seconds
    # Pendocell['Time_s'] = (Pendocell.index - Pendocell.index[0]).total_seconds()
    Pendocell['Days_Post_Inoculation'] = (Pendocell.index - runStart).total_seconds() / (24 * 3600)
    t0 = Pendocell.index[0] 

    Pendocell = Pendocell.rename(columns={
            "ATF-A-Pressure-Stroke-Time-(ms)": "ATF-A-Stroke-Time",
            "ATF-B-Pressure-Stroke-Time-(ms)": "ATF-B-Stroke-Time",
        })

    #Saving Pendocell to json in the current folder
    Pendocell_json_path = os.path.join(os.getcwd(), "Pendocell_export.json")
    Pendocell.reset_index().to_json(Pendocell_json_path, orient="records", date_format="iso")
    print("Saved Pendocell data to:", Pendocell_json_path)

    #endregion
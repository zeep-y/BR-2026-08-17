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
P_Bleached_xlim = None #x-window (days) for the cleaned P1/P2/P3 plots, e.g. (5, 20) or (10, None); None = full run
P_eaks = True #Plot PendoTech peak differences?
P_TMP = True #Plot PendoTech TMP data?
X_Raw = True #Plot raw XCell data?
X_Clean = True #Plot XCell data?
P_XCell = False #Plot PendoTech and XCell data together?
P_XCell_Peaks = False #Plot PendoTech and XCell peak differences together?
#----
Load_TruePlant = False #Load in MFCS Data from csv
Load_DigitalPlant = False #Load in controller setpoints/data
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
DayQuery = 6.55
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
                        title="Raw PendoTech Data", figsize = size, swap = Did_Swap, days_since=swap_date, xlim=None, ylim=None)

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
                        col1 = '#49644E', col2 = '#312E06', col3 = '#8BA988', ls1 = '--', ls2 = ':', ls3 = '-',
                        title="Cleaned PendoTech P1 Data", 
                        figsize=size, swap = Did_Swap, days_since=swap_date, xlim=P_Bleached_xlim, ylim=None)

        ################## Pendo_P2 ###################
        #Bleached Pendo_P2 Plot
        MSF.plot_three_series(hMean_Pendo_P2['elapsed_days'], hMean_Pendo_P2['p_max_mean'], hMean_Pendo_P2['p_min_mean'],
                        hMean_Pendo_P2['p_mid_mean'],
                        name1="Pressurize Step", name2="Exhaust Step", name3="Average",
                        col1 = '#6396E2', col2 = '#0B2C66', col3 = '#98B9EB', ls1 = '--', ls2 = ':', ls3 = '-',
                        title="Cleaned PendoTech P2 Data",
                        figsize=size, swap = Did_Swap, days_since=swap_date, xlim=P_Bleached_xlim, ylim=None, nbins_y=5)

        ################## Pendo_P3 ###################
        #Bleached Pendo_P3 Plot
        MSF.plot_three_series(hMean_Pendo_P3['elapsed_days'], hMean_Pendo_P3['p_max_mean'], hMean_Pendo_P3['p_min_mean'], 
                        hMean_Pendo_P3['p_mid_mean'], 
                        name1="Pressurize Step", name2="Exhaust Step", name3="Average", 
                        col1 = '#DB629F', col2 = '#963153', col3 = '#F88C9D', ls1 = '--', ls2 = ':', ls3 = '-',
                        title="Cleaned PendoTech P3 Data", 
                        figsize=size, swap = Did_Swap, days_since=swap_date, xlim=(0,28.7), ylim=(-600,100))


        ################## ALL ###################
        #Bleached Pendo_P1, Pendo_P2, and Pendo_P3
        MSF.plot_three_series(hMean_Pendo_P2['elapsed_days'], hMean_Pendo_P1['p_mid_mean'], hMean_Pendo_P2['p_mid_mean'], 
                        hMean_Pendo_P3['p_mid_mean'], 
                        name1="P1 Average", name2="P2 Average", name3="P3 Average", 
                        col1 = '#8BA988', col2 = '#98B9EB', col3 = '#F88C9D',
                        title="Cleaned PendoTech Data Averages", 
                        figsize=size, swap = Did_Swap, days_since=swap_date, xlim=P_Bleached_xlim, ylim=None)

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
        axes[0].set_ylabel('Pressure (mbar)', fontsize=15)
        if Did_Swap:
            axes[0].text(swap_date-0.6, 0.4, "ATF Swap", transform=axes[0].get_xaxis_transform(), fontsize=15,
                        color="black", rotation=90, horizontalalignment="center", verticalalignment="bottom", fontstyle="italic")
        axes[1].set_ylabel('Pressure (mbar)', fontsize=15)
        axes[2].set_xlabel('Days Post Inoculation', fontsize=15)
        axes[2].set_ylabel('Pressure (mbar)', fontsize=15)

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
            ax.tick_params(labelsize=15)
            h, l = ax.get_legend_handles_labels()
            handles_all.extend(h)
            labels_all.extend(l)
        fig.legend(handles_all, labels_all, loc='center left', bbox_to_anchor=(0.84, 0.5), fontsize=14)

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
                        title="Raw XCell P2 Data", swap = Did_Swap, days_since=swap_date, xlim=None, ylim=None, figsize=size, nbins_y=5)

        ###############################################################################

        #Averaging Pendo_P3
        XPell_P3_AVG = (XPell['ATF-P3-Average-Exhaust'] + XPell['ATF-P3-Average-Pressure'])/2

        #Pre-Processed XCell P3 Plot
        MSF.plot_three_series(XPell_Elapsed, XPell['ATF-P3-Average-Pressure'], 
                        XPell['ATF-P3-Average-Exhaust'], XPell_P3_AVG,
                        name1="Pressurize Step", name2="Exhaust Step", name3="Average", 
                        col1 = 'indianred', col2 = 'salmon', col3 = 'red',
                        title="Raw XCell P3 Data", swap = Did_Swap, days_since=swap_date, xlim=None, ylim=None, figsize=size)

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
                        title="Cleaned XCell P2 Data", swap = Did_Swap, days_since=swap_date, xlim=None, ylim=None, figsize=size, nbins_y=5)

        #Pre-Processed XCell P3 Plot
        MSF.plot_three_series(XPell_Clean_Elapsed, XPell_Clean['ATF-P3-Average-Pressure'], 
                        XPell_Clean['ATF-P3-Average-Exhaust'], XPell_Clean_P3_AVG,
                        name1="Pressurize Step", name2="Exhaust Step", name3="Average", 
                        col1 = 'indianred', col2 = 'salmon', col3 = 'red',
                        title="Cleaned XCell P3 Data", swap = Did_Swap, days_since=swap_date, xlim=None, ylim=None, figsize=size)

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
    #%% PRESENTATION PLOTS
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

        _PFS = 18  # shared font size for ALL presentation figures - keep figures the same size so text matches on slides
        _PFIG = (10,8)  # shared figure size
        with plt.rc_context({'font.family': 'Poppins',
                     'figure.facecolor': 'none',     # area around the plots
                     'axes.facecolor': 'none',       # area inside each panel
                     'lines.linewidth': 2.25,        # slightly thicker lines for slides
                     'savefig.transparent': True}):

            #region Full Over Run
            ################## Full Over Run ###################
            Full_Run = True
            full_xlim = (0, 28.7) #x-window in days, e.g. (10, 30) to zoom
            if Full_Run:
                fig, axes = plt.subplots(3, 1, figsize=_PFIG, sharex=True)

                # Top (P1), Permeate (P3), Bottom (P2) panels: (axis, hourly means, pressurize/average/exhaust colors)
                _full = [(axes[0], hMean_Pendo_P1, ('#2E8B57', '#9CCC65', '#556B2F')),
                         (axes[1], hMean_Pendo_P3, ('#D81B60', '#F48FB1', '#8E24AA')),
                         (axes[2], hMean_Pendo_P2, ('#1E88E5', '#81D4FA', '#283593'))]
                for ax, hMean, (c_max, c_mid, c_min) in _full:
                    ax.plot(hMean['elapsed_days'], hMean['p_max_mean'], linestyle='--', color=c_max)
                    ax.plot(hMean['elapsed_days'], hMean['p_mid_mean'], linestyle='-', color=c_mid)
                    ax.plot(hMean['elapsed_days'], hMean['p_min_mean'], linestyle=':', color=c_min)
                    ax.set_ylabel('Pressure (mbar)', fontsize=_PFS)
                    ax.tick_params(labelsize=_PFS)
                    ax.margins(x=0)
                    if Did_Swap:
                        ax.axvline(x=swap_date, color='black', linestyle='--', linewidth=1.5)

                if Did_Swap:
                    axes[0].text(swap_date-0.6, 0.4, "ATF Swap", transform=axes[0].get_xaxis_transform(), fontsize=_PFS,
                                color="black", rotation=90, horizontalalignment="center", verticalalignment="bottom", fontstyle="italic")
                axes[2].set_xlabel('Days Post Inoculation', fontsize=_PFS)
                axes[2].set_xlim(*full_xlim)
                axes[1].set_ylim(bottom=-600)
                plt.tight_layout()
                plt.show()
            #endregion

            #region Oscillations
            ################## Oscillations ###################
            Osc_Plot = True
            #Dates to zoom in on - one figure each. Mix days into the run (e.g. 25, 12.5)
            #and timestamps in the same timezone as runStart (e.g. "2026-09-10T14:00:00")
            osc_dates = [5, 15, 25]
            osc_window = 0.0005 #Window length in days (0.0005 days = 0.72 min)
            for osc_date in (osc_dates if Osc_Plot else []):
                osc_day = osc_date if isinstance(osc_date, (int, float)) else MSF.days_or_iso_to_other(runStart, osc_date)
                start = runStart + pd.Timedelta(days=osc_day)
                end = runStart + pd.Timedelta(days=osc_day + osc_window)
                subset_raw = Pendocell.loc[(Pendocell.index >= start) & (Pendocell.index <= end)]
                if subset_raw.empty:
                    print(f"Oscillations: no data at day {osc_day:.2f} ({start}), skipping")
                    continue
                x_minutes = (subset_raw['elapsed_days'] - osc_day) * 24 * 60

                fig, axes = plt.subplots(3, 1, figsize=_PFIG, sharex=True)

                # (axis, name, raw column, hourly means, raw/pressurize/average/exhaust colors)
                _osc = [(axes[0], 'Top', 'Pendo_P1', hMean_Pendo_P1, ('#0B2E13', '#2E8B57', '#9CCC65', '#556B2F')),
                        (axes[1], 'Permeate', 'Pendo_P3', hMean_Pendo_P3, ('#4A0D2A', '#D81B60', '#F48FB1', '#8E24AA')),
                        (axes[2], 'Bottom', 'Pendo_P2', hMean_Pendo_P2, ('#0A1A4A', '#1E88E5', '#81D4FA', '#283593'))]
                for ax, name, col, hMean, (c_raw, c_max, c_mid, c_min) in _osc:
                    # Hourly-mean row closest to the window being shown
                    row = hMean.iloc[(hMean['elapsed_days'] - osc_day).abs().argmin()]

                    ax.plot(x_minutes, subset_raw[col], linestyle='-.', color=c_raw, label=f'{name} - Raw')
                    ax.axhline(y=row['p_max_mean'], linestyle='--', color=c_max, label=f'{name} - Pressurize')
                    ax.axhline(y=row['p_mid_mean'], linestyle='-', color=c_mid, label=f'{name} - Average')
                    ax.axhline(y=row['p_min_mean'], linestyle=':', color=c_min, label=f'{name} - Exhaust')
                    ax.set_ylabel('Pressure (mbar)', fontsize=_PFS)
                    ax.tick_params(labelsize=_PFS)
                    ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=_PFS-1)
                    ax.margins(x=0)

                axes[2].set_xlabel(f'Minutes Post Inoculation - Day {osc_day:g}', fontsize=_PFS)
                plt.tight_layout()
                plt.show()
            #endregion

    #endregion
    #-----------------------------------------------------------------------------------------------------------------------------
    #%% PRESENTATION PLOTS - INFERNO
    #region Presentation Plots - Inferno
    # Same figures as the Presentation Plots section above, recoloured with matplotlib's
    # inferno colormap. Each pressure gets its own band of inferno (Top purple, Permeate
    # red-magenta, Bottom orange); lines within a panel are close shades of that band,
    # and line style still marks the step.
    Pres_Plots_Inferno = True
    if Pres_Plots_Inferno:
        from matplotlib import font_manager
        import glob

        # Register Poppins from the system and per-user Windows font folders so matplotlib can find it
        _font_dirs = [os.path.join(os.environ.get('WINDIR', r'C:\Windows'), 'Fonts'),
                      os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Microsoft', 'Windows', 'Fonts')]
        for _d in _font_dirs:
            for _f in glob.glob(os.path.join(_d, 'Poppins-*.ttf')):
                font_manager.fontManager.addfont(_f)

        _PFS = 18  # shared font size for ALL presentation figures - keep figures the same size so text matches on slides
        _PFIG = (10,8)  # shared figure size

        # Inferno position (0 = black, 1 = pale yellow) at the centre of each pressure's band
        inf_base = {'Top': 0.25, 'Permeate': 0.52, 'Bottom': 0.78}
        inf_spread = 0.10  # how far the shades within one panel step apart

        def _inf_shades(base):
            """(pressurize, average, exhaust, raw) colours: close shades around one inferno position."""
            return tuple(plt.cm.inferno(base + k * inf_spread) for k in (1, 0, -1, -1.5))

        with plt.rc_context({'font.family': 'Poppins',
                     'figure.facecolor': 'none',     # area around the plots
                     'axes.facecolor': 'none',       # area inside each panel
                     'lines.linewidth': 2.25,        # slightly thicker lines for slides
                     'savefig.transparent': True}):

            #region Full Over Run - Inferno
            ################## Full Over Run ###################
            Full_Run_Inf = True
            full_xlim_inf = (0, 28.7) #x-window in days, e.g. (10, 30) to zoom
            if Full_Run_Inf:
                fig, axes = plt.subplots(3, 1, figsize=_PFIG, sharex=True)

                # Top (P1), Permeate (P3), Bottom (P2) panels
                for ax, name, hMean in zip(axes, ('Top', 'Permeate', 'Bottom'), (hMean_Pendo_P1, hMean_Pendo_P3, hMean_Pendo_P2)):
                    c_max, c_mid, c_min, _ = _inf_shades(inf_base[name])
                    ax.plot(hMean['elapsed_days'], hMean['p_max_mean'], linestyle='--', color=c_max)
                    ax.plot(hMean['elapsed_days'], hMean['p_mid_mean'], linestyle='-', color=c_mid)
                    ax.plot(hMean['elapsed_days'], hMean['p_min_mean'], linestyle=':', color=c_min)
                    ax.set_ylabel('Pressure (mbar)', fontsize=_PFS)
                    ax.tick_params(labelsize=_PFS)
                    ax.margins(x=0)
                    if Did_Swap:
                        ax.axvline(x=swap_date, color='black', linestyle='--', linewidth=1.5)

                if Did_Swap:
                    axes[0].text(swap_date-0.6, 0.4, "ATF Swap", transform=axes[0].get_xaxis_transform(), fontsize=_PFS,
                                color="black", rotation=90, horizontalalignment="center", verticalalignment="bottom", fontstyle="italic")
                axes[2].set_xlabel('Days Post Inoculation', fontsize=_PFS)
                axes[2].set_xlim(*full_xlim_inf)
                axes[1].set_ylim(bottom=-600)
                plt.tight_layout()
                plt.show()
            #endregion

            #region Oscillations - Inferno
            ################## Oscillations ###################
            Osc_Plot_Inf = True
            #Dates to zoom in on - one figure each. Mix days into the run (e.g. 25, 12.5)
            #and timestamps in the same timezone as runStart (e.g. "2026-09-10T14:00:00")
            osc_dates_inf = [5, 15, 25]
            osc_window_inf = 0.0005 #Window length in days (0.0005 days = 0.72 min)
            for osc_date in (osc_dates_inf if Osc_Plot_Inf else []):
                osc_day = osc_date if isinstance(osc_date, (int, float)) else MSF.days_or_iso_to_other(runStart, osc_date)
                start = runStart + pd.Timedelta(days=osc_day)
                end = runStart + pd.Timedelta(days=osc_day + osc_window_inf)
                subset_raw = Pendocell.loc[(Pendocell.index >= start) & (Pendocell.index <= end)]
                if subset_raw.empty:
                    print(f"Oscillations: no data at day {osc_day:.2f} ({start}), skipping")
                    continue
                x_minutes = (subset_raw['elapsed_days'] - osc_day) * 24 * 60

                fig, axes = plt.subplots(3, 1, figsize=_PFIG, sharex=True)

                # (axis, name, raw column, hourly means)
                _osc = [(axes[0], 'Top', 'Pendo_P1', hMean_Pendo_P1),
                        (axes[1], 'Permeate', 'Pendo_P3', hMean_Pendo_P3),
                        (axes[2], 'Bottom', 'Pendo_P2', hMean_Pendo_P2)]
                for ax, name, col, hMean in _osc:
                    # Hourly-mean row closest to the window being shown
                    row = hMean.iloc[(hMean['elapsed_days'] - osc_day).abs().argmin()]
                    c_max, c_mid, c_min, c_raw = _inf_shades(inf_base[name])

                    ax.plot(x_minutes, subset_raw[col], linestyle='-.', color=c_raw, label=f'{name} - Raw')
                    ax.axhline(y=row['p_max_mean'], linestyle='--', color=c_max, label=f'{name} - Pressurize')
                    ax.axhline(y=row['p_mid_mean'], linestyle='-', color=c_mid, label=f'{name} - Average')
                    ax.axhline(y=row['p_min_mean'], linestyle=':', color=c_min, label=f'{name} - Exhaust')
                    ax.set_ylabel('Pressure (mbar)', fontsize=_PFS)
                    ax.tick_params(labelsize=_PFS)
                    ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=_PFS-1)
                    ax.margins(x=0)

                axes[2].set_xlabel(f'Minutes Post Inoculation - Day {osc_day:g}', fontsize=_PFS)
                plt.tight_layout()
                plt.show()
            #endregion

    #endregion
    #-----------------------------------------------------------------------------------------------------------------------------

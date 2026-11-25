import matplotlib.pyplot as plt
import numpy as np
from pkl_lightcurve_functions import storePickleCurveData, storeObservedFluxData, swift_mapping
import pandas as pd

def multipleCountRatePlot(grb_data):
    """
    Plot the Swift/XRT count-rate light curves for multiple GRBs.
    """
    print(f"Creating count rate against rest frame time plot for {len(grb_data)} GRBs")
    fig, ax = plt.subplots(figsize=(10, 6))

    for burst in grb_data:
        
        GRB = burst["GRB"]
        z = burst["redshift"]
        steep_decay = burst["steep_decay"]

        if steep_decay:
            colour = "red"
        else:
            colour = "#020202"

        if z is None:
            print(f"Skipping GRB {GRB}: no redshift available.")
            continue

        for section in ["WTSLEW", "WT", "PC"]: # Plot the light curve data

            curve = burst["light_curves"].get(section)

            if curve is None: # Continue if there are no points in this section
                continue

            time = curve["Time"] / (1 + z)
            time_errpos = curve["TimePos"] / (1 + z)
            time_errneg = curve["TimeNeg"] / (1 + z)
            rate = curve["Rate"]
            rate_errpos = curve["RatePos"]
            rate_errneg = curve["RateNeg"]

            valid = (time > 0) & (rate > 0)

            if not np.any(valid):
                continue

            ax.errorbar(time[valid], rate[valid],
                        xerr=np.abs(np.vstack((time_errneg[valid], time_errpos[valid]))),
                        yerr=np.vstack((np.abs(rate_errneg[valid]), rate_errpos[valid])),
                        fmt='.', color=colour, markersize=3, capsize=0, alpha=0.2, label=f"{GRB} ({section})")

        upper = burst["upper_limits"].get("PC") # Plot upper limits if they are present

        if upper is not None:
            time = upper["Time"] / (1 + z)
            time_errpos = upper["TimePos"] / (1 + z)
            time_errneg = upper["TimeNeg"] / (1 + z)
            upper_rate = upper["UpperLimit"]

            valid = (time > 0) & (upper_rate > 0)

            ax.errorbar(time[valid], upper_rate[valid],
                        xerr=np.abs(np.vstack((time_errneg[valid],time_errpos[valid]))),
                        fmt="v", color='blue', markersize=4, capsize=0, alpha=0.2, label=f"{GRB} (PC upper limits)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Rest frame time (s)")
    ax.set_ylabel(r"Count rate (counts s$^{-1}$)")
    ax.set_title("Swift/XRT Count-rate Light Curves for 21 GRBs occuring in 2014")
    #plt.savefig(f"multi_lightcurve_plots/Count-rate Light Curves for {len(GRB_list)} GRBs")
    #ax.legend(fontsize=8)
    plt.tight_layout()
    plt.show()


def multipleFluxPlot(grb_data, inc_errors=False):

    fig, ax = plt.subplots(figsize=(12, 7))
    GRB_plot_count =0

    for grb in grb_data:
        for mode, df in grb["flux_curves"].items():
            valid = ((df["Time"] > 0) & (df["Flux"] > 0) & np.isfinite(df["Time"]) & np.isfinite(df["Flux"])) # Remove invalid values
            df = df[valid]
        
        if inc_errors and {"FluxPos", "FluxNeg"}.issubset(df.columns):
            ax.errorbar(df["Time"], df["Flux"],
                        xerr=np.abs(np.vstack((df["TimeNeg"], df["TimePos"]))),
                        yerr=np.abs(np.vstack((df["FluxNeg"], df["FluxPos"]))),
                        fmt='-', markersize=3, color="#020202", capsize=0, alpha=0.1, label=GRB)            
        else:
            ax.plot(df["Time"], df["Flux"], linestyle='-', linewidth=1, color="#020202", alpha=0.1, label=GRB)

        GRB_plot_count = GRB_plot_count + 1

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Observed Time (s)")
    ax.set_ylabel("X-ray Flux (erg cm$^{-2}$ s$^{-1}$)")
    ax.set_title("Swift/XRT GRB Observed Flux Light Curves")
    if inc_errors == True:
        plt.savefig(f"multi_lightcurve_plots/Flux LCs for {GRB_plot_count} GRBs (with errors).png", dpi=300, bbox_inches="tight")
    else:
        plt.savefig(f"multi_lightcurve_plots/Flux LCs for {GRB_plot_count} GRBs.png", dpi=300, bbox_inches="tight")
    plt.tight_layout()
    plt.show()

def multipleLuminosityPlot(grb_data, inc_errors=True):
    """
    Plot the Swift/XRT luminosity light curves for multiple GRBs with error bars included
    """
    print(f"Creating luminosity againt rest frame time plot")
    fig, ax = plt.subplots(figsize=(10, 6))
    GRB_plot_count = 0

    colours = {"yes": "#E63946", "no": "#202020", "unknown": "#457B9D"}
    labels = {"yes": "Steep Decay", "no": "No Steep Decay", "unknown": "Unknown"}
    labelled_categories = set()

    for burst in grb_data:
        
        GRB = burst["GRB"]
        z = burst["redshift"]
        steep_decay = burst["steep_decay"]

        if pd.isna(steep_decay):
            colour = colours["unknown"]
            labelled = labels["unknown"]
        elif steep_decay:
            colour = colours["yes"]
            labelled = labels["yes"]
        else:
            colour = colours["no"]
            labelled = labels["no"]

        if labelled in labelled_categories: # Only one legend label
            legend_label = "_nolegend_"
        else:
            legend_label = labelled
            labelled_categories.add(labelled)

        if z is None: # Skip for missing redshift
            #print(f"Skipping GRB {GRB}: no redshift available.")
            continue

        available_curves = [burst["luminosity"].get(section) for section in ["WTSLEW", "WT", "PC"] if burst["luminosity"].get(section) is not None] # Get the available curve sections

        if not available_curves: # Skip for missing data
            continue

        time_rest = np.concatenate([curve["TimeRest"] for curve in available_curves])
        luminosity = np.concatenate([curve["Luminosity"] for curve in available_curves])
        
        if inc_errors == True:
            time_errpos = np.concatenate([curve["TimeRestPos"] for curve in available_curves])
            time_errneg = np.concatenate([curve["TimeRestNeg"] for curve in available_curves])
            lum_errpos = np.concatenate([curve["LuminosityPos"] for curve in available_curves])
            lum_errneg = np.concatenate([curve["LuminosityNeg"] for curve in available_curves])

        order = np.argsort(time_rest) # Sort all values
        time_rest = time_rest[order]
        luminosity = luminosity[order]

        if inc_errors == True:
            time_errpos = time_errpos[order]
            time_errneg = time_errneg[order]
            lum_errpos = lum_errpos[order]
            lum_errneg = lum_errneg[order]

        valid = ((time_rest > 0) & (luminosity > 0) & np.isfinite(time_rest) & np.isfinite(luminosity)) # Check for invalid times and luminosities

        if inc_errors == True:
            ax.errorbar(time_rest[valid], luminosity[valid],
                        xerr=np.abs(np.vstack((time_errneg[valid], time_errpos[valid]))),
                        yerr=np.abs(np.vstack((lum_errneg[valid], lum_errpos[valid]))),
                        fmt='-', markersize=1, color=colour, capsize=0, alpha=0.2, label=legend_label)            
        else:
            ax.plot(time_rest[valid], luminosity[valid], linestyle='-', linewidth=1, color=colour, alpha=0.2, label=legend_label)

        GRB_plot_count = GRB_plot_count + 1

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Rest frame time (s)")
    ax.set_ylabel(r"Luminosity density (erg s$^{-1}$ Hz$^{-1}$)")
    ax.legend()
    ax.set_title(f"Swift/XRT Luminosity Light Curves for {GRB_plot_count} GRBs")
    plt.tight_layout()
    if inc_errors == True:
        plt.savefig(f"multi_lightcurve_plots/Luminosity LCs for {GRB_plot_count} GRBs (with errors).png", dpi=300, bbox_inches="tight")
    else:
        plt.savefig(f"multi_lightcurve_plots/Luminosity LCs for {GRB_plot_count} GRBs.png", dpi=300, bbox_inches="tight")
    plt.show()

def multipleLuminositySubPlot(grb_data, inc_errors=True):
    """
    Plot the Swift/XRT luminosity light curves for multiple GRBs with error bars included
    """
    print(f"Creating luminosity againt rest frame time plot")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), sharex=True, sharey=True)

    colours = {"yes": "#E63946", "no": "#202020", "unknown": "#457B9D"}
    GRB_counts = {"yes": 0, "no": 0, "unknown": 0}

    for burst in grb_data:

        GRB = burst["GRB"]
        z = burst["redshift"]
        steep_decay = burst["steep_decay"]

        if z is None: # Skip for missing redshift
            #print(f"Skipping GRB {GRB}: no redshift available.")
            continue

        if pd.isna(steep_decay):
            colour = colours["unknown"]
            ax = ax1
            category = "unknown"
        elif steep_decay:
            colour = colours["yes"]
            ax = ax1
            category = "yes"
        else:
            colour = colours["no"]
            ax = ax2
            category = "no"

        available_curves = [burst["luminosity"].get(section) for section in ["WTSLEW", "WT", "PC"] if burst["luminosity"].get(section) is not None] # Get the available curve sections

        if not available_curves: # Skip for missing data
            continue

        time_rest = np.concatenate([curve["TimeRest"] for curve in available_curves])
        luminosity = np.concatenate([curve["Luminosity"] for curve in available_curves])
        
        if inc_errors == True:
            time_errpos = np.concatenate([curve["TimeRestPos"] for curve in available_curves])
            time_errneg = np.concatenate([curve["TimeRestNeg"] for curve in available_curves])
            lum_errpos = np.concatenate([curve["LuminosityPos"] for curve in available_curves])
            lum_errneg = np.concatenate([curve["LuminosityNeg"] for curve in available_curves])

        order = np.argsort(time_rest) # Sort all values
        time_rest = time_rest[order]
        luminosity = luminosity[order]

        if inc_errors == True:
            time_errpos = time_errpos[order]
            time_errneg = time_errneg[order]
            lum_errpos = lum_errpos[order]
            lum_errneg = lum_errneg[order]

        valid = ((time_rest > 0) & (luminosity > 0) & np.isfinite(time_rest) & np.isfinite(luminosity)) # Check for invalid times and luminosities

        if inc_errors == True:
            ax.errorbar(time_rest[valid], luminosity[valid],
                        xerr=np.abs(np.vstack((time_errneg[valid], time_errpos[valid]))),
                        yerr=np.abs(np.vstack((lum_errneg[valid], lum_errpos[valid]))),
                        fmt='-', markersize=1, color=colour, capsize=0, alpha=0.4)            
        else:
            ax.plot(time_rest[valid], luminosity[valid], linestyle='-', linewidth=1, color=colour, alpha=0.4)

        GRB_counts[category] += 1

    for ax in [ax1, ax2]:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Rest frame time (s)")
        ax.grid(True, which="both", alpha=0.15)

    #ax.legend()

    ax1.set_ylabel(r"Luminosity density (erg s$^{-1}$ Hz$^{-1}$)")

    ax1.set_title(f"Steep decay ({GRB_counts['yes']} GRBs)")
    ax2.set_title(f"No steep decay ({GRB_counts['no']} GRBs)")

    fig.suptitle("Swift/XRT Luminosity Light Curves")
    plt.tight_layout()

    if inc_errors:
        plt.savefig("multi_lightcurve_plots/Luminosity LCs - Classification comparison (with errors).png", dpi=300, bbox_inches="tight")
    else:
        plt.savefig("multi_lightcurve_plots/Luminosity LCs - Classification comparison.png", dpi=300, bbox_inches="tight")

    plt.show()

grb_data = []  # Store the data for each GRB

for i in range(len(swift_mapping)):

    swiftID = swift_mapping.index[i]  # Get Swift ID from the selected row
    GRB = swift_mapping.iloc[i]["GRB"]  # Get GRB name

    print(f"Processing {GRB} ({swiftID}): {i+1}/{len(swift_mapping)}")

    #data = storeObservedFluxData(swiftID)
    data = storePickleCurveData(swiftID)

    if data is not None:
        grb_data.append(data)

print(f"\nSuccessfully loaded data for {len(grb_data)} GRBs. Constructing plot")

#multipleLuminosityPlot(grb_data, inc_errors=False)
multipleLuminositySubPlot(grb_data, inc_errors=False)
#multipleFluxPlot(grb_data, inc_errors=True)
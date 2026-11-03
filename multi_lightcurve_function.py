import matplotlib.pyplot as plt
import numpy as np
from lightcurve_functions import storeCurveData

def multipleCountRatePlot(grb_data):
    """
    Plot the Swift/XRT count-rate light curves for multiple GRBs.
    """
    print(f"Creating count rate against rest frame time plot for {len(grb_data)} GRBs")
    fig, ax = plt.subplots(figsize=(10, 6))

    colours = {"WTSLEW": "#5D5D5D", "WT": "#363636", "PC": "#1B1B1B", "upper_limit": "#000000"} # Different colours for different decay modes

    for burst in grb_data:
        
        GRB = burst["GRB"]
        z = burst["redshift"]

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
                        fmt='.', color=colours[section], markersize=3, capsize=0, alpha=0.2, label=f"{GRB} ({section})")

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


def multipleLuminosityPlot(grb_data):
    """
    Plot the Swift/XRT luminosity light curves for multiple GRBs.
    """
    print(f"Creating luminosity againt rest frame time plot for {len(grb_data)} GRBs")
    fig, ax = plt.subplots(figsize=(10, 6))

    colours = {"WT": "#363636", "PC": "#1B1B1B"} # Different colours for different detecting modes

    for burst in grb_data:
        
        GRB = burst["GRB"]
        z = burst["redshift"]

        if z is None:
            print(f"Skipping GRB {GRB}: no redshift available.")
            continue

        light_curve = ["WT", "PC"]

        for i, section in enumerate(light_curve):

            curve_section = burst["luminosity"][section]

            if curve_section is None:
                continue

            time = curve_section["Time"]
            luminosity = curve_section["Luminosity"]
            lum_errpos = curve_section["LuminosityPos"]
            lum_errneg = curve_section["LuminosityNeg"]

            valid = (time > 0)

            ax.errorbar(time[valid], luminosity,
                        xerr=np.abs(np.vstack((curve_section["TimeNeg"][valid], curve_section["TimePos"][valid]))),
                        yerr=np.vstack((lum_errneg[valid], lum_errpos[valid])),
                        fmt='.', color=colours[section], markersize=3, capsize=0, alpha=0.2, label=f"{GRB} ({section})")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Rest frame time (s)")
    ax.set_ylabel(r"Luminosity density (erg s$^{-1}$ Hz$^{-1}$)")
    ax.set_title(f"Swift/XRT Luminosity Light Curves for {len(grb_data)}GRBs")
    plt.tight_layout()
    plt.savefig(f"multi_lightcurve_plots/Luminosity Light Curves for {len(grb_data)}GRBs.png", dpi=300, bbox_inches="tight")
    plt.show()


GRB_list = ["140102A",
            "140114A",
            "140129B",
            "140206A",
            "140213A",
            "140226A",
            "140301A",
            "140304A",
            "140311A",
            "140318A",
            "140419A",
            "140423A",
            "140428A",
            "140430A",
            "140506A",
            "140508A",
            "140509A",
            "140512A",
            "140515A",
            "140518A",
            "140606B",] # GRBs that will be plotted

grb_data = [] # Start the list of GRB data empty

for GRB in GRB_list:
    data = storeCurveData(GRB)

    if data is not None:
        grb_data.append(data) # End up with a list of the dictionaries formed using storeCurveData

multipleLuminosityPlot(grb_data)

'''"140614A",
"140620A",
"140622A",
"140623A",
"140629A",
"140703A",
"140710A",
"140801A",
"140808A",
"140903A",
"140907A",
"140930B",
"141004A",
"141026A",
"141028A",
"141109A",
"141121A",
"141212A",
"141220A",
"141221A",
"141225A"'''
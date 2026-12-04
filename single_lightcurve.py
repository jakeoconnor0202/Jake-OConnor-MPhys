import matplotlib.pyplot as plt
import numpy as np
from pkl_lightcurve_functions import storePickleCurveData, countRatePlot, luminosityPlot, swift_mapping, fitCatalogueSection, fitPost200Decay, plotCatalogueDecay

swift_mapping = swift_mapping[(swift_mapping["Has_Pickle"]) & (swift_mapping["Has_Redshift_Entry"])].copy() # Only keep entries with pickle files and a redshift

print(f"{len(swift_mapping)} available GRBs")

#GRB_name = "140605A"
#swiftID = "00598284"

GRB_name = "171222A"
match = swift_mapping.loc[swift_mapping["GRB"].str.contains(GRB_name, na=False)]
swiftID = match.index[0]
#swiftID = "00799669"
mapping_row = swift_mapping.loc[swiftID]

print(f"{GRB_name} (ID: {swiftID})")

GRB_data = storePickleCurveData(swiftID)

if GRB_data is not None:

    print(f"GRB: {GRB_data['GRB']}")
    print(f"Swift ID: {GRB_data['swift_id']}")
    print(f"Redshift: {GRB_data['redshift']}")

    print("\nAvailable light curves:")

    for section, data in GRB_data["light_curves"].items():
        if data is None:
            print(f"{section}: Not available")
        else:
            print(f"{section}: {len(data['Time'])} measurements")

    #countRatePlot(swiftID, GRB_data) # Plot count rate curve first
    
    fig, ax = luminosityPlot(GRB_data["GRB"], GRB_data) # Call luminosity plot function (now returns values not create just yet)

    catalogue_fit = fitCatalogueSection(GRB_data, mapping_row)

    if catalogue_fit is not None: # Only works if a fitting is applied

        logL200, local_alpha, local_time_fit, local_lum_fit = catalogue_fit # Assign variables to the returned data

        L200 = 10**logL200 # Calculate L200 from the log

        print(f"Catalogue alpha: {local_alpha:.4f}")
        print(f"Luminosity at 200 s: {L200:.3e} erg /s")
        print(f"Log luminosity at 200 s: {logL200:.4f}")

        all_plot_times = []

        for section, curve in GRB_data["luminosity"].items(): # Loop through the light curve sections
            if curve is None:
                continue

            time = curve["TimeRest"]
            valid = (time > 0) & np.isfinite(time) # Apply validity mask
            all_plot_times.extend(time[valid])

        all_plot_times = np.asarray(all_plot_times)

        if len(all_plot_times):
            plotCatalogueDecay(ax, GRB_data, mapping_row, logL200, all_plot_times.min(), all_plot_times.max()) # Plot the catalogue model using the new normalisation

        ax.scatter(200, L200, color="red", marker="x", s=40, label=fr"$L_{{X,200s}}={L200:.4e}$") # Plot the L200 value calculated by integrating the power law for the relavent section   
        
    fit_startpoint = 200
    post_fit = fitPost200Decay(GRB_data, t_ref=200, fit_start=fit_startpoint, fit_sections=("WTSLEW", "PC"), exclude_ranges=GRB_data["exclude_ranges"]) # Fit all data after 200 s

    if post_fit is not None: # Only if fitting found will this run - if not luminosity curve is displayed as usual

        post_result, post_time_fit, post_lum_fit = post_fit 

        alpha = post_result.params["alpha"].value # Value for alpha
        alpha_error = post_result.params["alpha"].stderr

        all_plot_times = [] # Used to store plot times

        for section, curve in GRB_data["luminosity"].items():

            if curve is None:
                continue

            time = curve["TimeRest"]

            valid = ((time > 0) & np.isfinite(time)) # Filtering to remove invalid results

            all_plot_times.extend(time[valid])

        all_plot_times = np.asarray(all_plot_times)

        if len(all_plot_times) and all_plot_times.max() > fit_startpoint: # Draw the post-200 s fit to the final plotted point

            post_time_line = np.logspace(np.log10(fit_startpoint), np.log10(all_plot_times.max()), 300) 
            post_log_time = np.log10(post_time_line / 200) # Convert time to logspace
            post_log_lum = post_result.eval(log_time=post_log_time)
            post_lum_line = 10**post_log_lum # Convert luminosity to logspace

            ax.plot(post_time_line, post_lum_line, color="blue", linewidth=2, zorder=7, label=f"Post-200 s fit ($\\alpha={alpha:.2f}$)") # Plotting the post 200s alpha fit
            ax.scatter(post_time_fit, post_lum_fit, color="black", alpha=0.8, marker=".", zorder=5) # Labelling of points used in fitting

        print(f"\nPost-200 s decay index: {alpha:.4f} ± {alpha_error:.4f}")
        print(f"Luminosity at 200s: {L200:.3e}")# ± {L200_error:.3e} erg/s")
        print(f"Log Luminosity at 200s: {logL200:.3e}")# ± {logL200_error:.3e}")

    ax.legend()
    fig.tight_layout()
    plt.show()
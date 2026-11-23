import matplotlib.pyplot as plt
import numpy as np
from pkl_lightcurve_functions import storePickleCurveData, countRatePlot, luminosityPlot, swift_mapping, fitLocalDecay, fitPost200Decay

swift_mapping = swift_mapping[(swift_mapping["Has_Pickle"]) & (swift_mapping["Has_Redshift_Entry"])].copy() # Only keep entries with pickle files and a redshift

print(f"{len(swift_mapping)} available GRBs")

#row_number = 910
#swiftID = swift_mapping.index[row_number]
#GRB_name = swift_mapping.iloc[row_number]["GRB"]

GRB_name = "140605A"
swiftID = "00598284"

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

    local_fit = fitLocalDecay(GRB_data, t_break=200, time_range=1.25, exclude_ranges=GRB_data["exclude_ranges"])

    if local_fit is not None: # Only proceed if a fitting is completed

        local_result, local_time_fit, local_lum_fit = local_fit
        local_alpha = local_result.params["alpha"].value # Local alpha value
        logL200 = local_result.params["logL200"].value # Extract luminosity at 200 seconds from local fit
        logL200_error = local_result.params["logL200"].stderr

        L200 = 10**logL200 # Convert from log luminosity to linear luminosity
        L200_error = L200 * np.log(10) * logL200_error # Propagate uncertainty into linear luminosity

        local_time_line = np.logspace(np.log10(local_time_fit.min()), np.log10(local_time_fit.max()), 100) # Generate a line across the local fitting region
        local_log_time = np.log10(local_time_line / 200)
        local_log_lum = local_result.eval(log_time=local_log_time)
        local_lum_line = 10**local_log_lum

        ax.plot(local_time_line, local_lum_line, color="orange", linestyle="-", linewidth=2, zorder=6, label=fr"Local fit ($\alpha={local_alpha:.2f}$)") # Plot the local time 
        ax.scatter(local_time_fit, local_lum_fit, color="orange", alpha=0.2, marker=".", zorder=5, label="Local fit measurements")
        ax.scatter(200, L200, color="red", marker="x", s=40, zorder=8, label=fr"$L_{{X,200s}}={L200:.4e} \ \mathrm{{erg\,s^{{-1}}\,Hz^{{-1}}}}$")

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
            ax.scatter(post_time_fit, post_lum_fit, color="blue", alpha=0.2, marker=".", zorder=5, label="Post-200 s fit measurements") # Labelling of points used in fitting

        print(f"\nPost-200 s decay index: {alpha:.4f} ± {alpha_error:.4f}")
        print(f"Luminosity at 200s: {L200:.3e} ± {L200_error:.3e} erg/s")
        print(f"Log Luminosity at 200s: {logL200:.3e} ± {logL200_error:.3e} erg/s")

    ax.legend()
    fig.tight_layout()
    plt.show()
import numpy as np
import pandas as pd
from pkl_lightcurve_functions import (swift_mapping, storePickleCurveData, fitPost200Decay, fitCatalogueSection)

results = []

steep_end_times = pd.to_numeric(swift_mapping["Steep_Decay_End_Time"], errors="coerce") # Convert steep decay end times to numeric values from the mapping table

no_steep = swift_mapping["steep_decay"] == False # Include GRBs with no steep decay
early_steep = ((swift_mapping["steep_decay"] == True) & (steep_end_times <= 200)) # Include GRBs with steep decay ending <= 200 seconds

eligible_grbs = swift_mapping[no_steep | early_steep].copy() # Combine the two groups into one

print(f"Attempting Fitting {len(eligible_grbs)} GRBs")
progress = 0

for swiftID, row in eligible_grbs.iterrows(): # Loop for each GRB
    progress += 1 # Update progress tracker

    GRB = row["GRB"]

    print(f"\nProcessing {GRB} ({swiftID}), {progress}/{len(eligible_grbs)}")

    data = storePickleCurveData(swiftID) # Load the GRB data

    if data is None:
        print(f"Skipping {GRB}: Failed to load data")
        continue

    redshift = pd.to_numeric(data.get("redshift"), errors="coerce")

    exclude_ranges = data["exclude_ranges"]

    alpha, alpha_error, catalogue_alpha, catalogue_alpha_error, logL200, logL200_error, L200, L200_error = np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan # Initialise as nan

    post200_success = False # Track if fitting succeeded for post 200s
    catalogue_success = False # Track if fitting succeeded for L200

    # Post 200s fitting

    post_fit = fitPost200Decay(data, fit_start=200, exclude_ranges=exclude_ranges)

    if post_fit is not None:
        post_result, post_time_fit, post_lum_fit, t_ref = post_fit

        alpha = post_result.params["alpha"].value
        alpha_error = post_result.params["alpha"].stderr

        if alpha_error is None:
            alpha_error = np.nan

        post200_success = True

    else:
        print(f"{GRB}: Post-200s fit failed")

    # L200 fitting

    catalogue_fit = fitCatalogueSection(data, row)

    if catalogue_fit is not None:
        (logL200, logL200_error, catalogue_alpha, catalogue_alpha_error, fitting_times, fitting_luminosities) = catalogue_fit

        L200 = 10**logL200

        if logL200_error is not None and np.isfinite(logL200_error):
            L200_error = np.log(10) * L200 * logL200_error

        catalogue_success = True

    else:
        print(f"{GRB}: Catalogue fitting failed")

    if not post200_success and not catalogue_success: # If both fits failed, skip
        print(f"Skipping {GRB}: Both fitting methods failed")
        continue

    results.append({"GRB": GRB,
                    "Swift_ID": swiftID,
                    "redshift": redshift,
                    "alpha": alpha, # from fitting
                    "alpha_error": alpha_error,
                    "catalogue_alpha": catalogue_alpha, # break time list
                    "catalogue_alpha_error": catalogue_alpha_error,
                    "L200": L200,
                    "L200_error": L200_error,
                    "logL200": logL200,
                    "logL200_error": logL200_error,
                    "post200_fit_success": post200_success,
                    "catalogue_fit_success": catalogue_success})


results_df = pd.DataFrame(results)

print(results_df)
print(f"\nTotal GRBs saved: {len(results_df)}")
print(f"Successful post-200s fits: {results_df['post200_fit_success'].sum()}")
print(f"Successful catalogue fits: {results_df['catalogue_fit_success'].sum()}")

results_df.to_csv("results/alpha_luminosity_results.csv", index=False)

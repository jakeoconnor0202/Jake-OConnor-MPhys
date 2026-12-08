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

    exclude_ranges = data["exclude_ranges"] # Get the flare exclusion intervals

    post_fit = fitPost200Decay(data, fit_start=200, exclude_ranges=exclude_ranges) # Fit the decay after 200 seconds

    if post_fit is None:
        print(f"Skipping {GRB}: post-200s fit failed")
        continue

    post_result, post_time_fit, post_lum_fit, t_ref = post_fit

    catalogue_fit = fitCatalogueSection(data, row)

    if catalogue_fit is None:
        print(f"Skipping {GRB}: catalogue fitting failed")
        continue

    logL200, logL200_error, catalogue_alpha, catalogue_alpha_error, fitting_times, fitting_luminosities = catalogue_fit

    alpha = post_result.params["alpha"].value
    alpha_error = post_result.params["alpha"].stderr

    L200 = 10**logL200 # Convert log luminosity back into luminosity

    if logL200_error is not None: # Convert uncertainty in log luminosity if it exists
        L200_error = np.log(10) * L200 * logL200_error
    else:
        L200_error = np.nan

    results.append({"GRB": GRB,
                    "Swift_ID": swiftID,
                    "alpha": alpha, # from post200
                    "alpha_error": alpha_error, 
                    "catalogue_alpha": catalogue_alpha, # from L200 error propagation
                    "catalogue_alpha_error": catalogue_alpha_error,
                    "L200": L200,
                    "L200_error": L200_error,
                    "logL200": logL200,
                    "logL200_error": logL200_error})

results_df = pd.DataFrame(results) # Construct the results table
print(results_df)
results_df.to_csv("results/alpha_luminosity_results.csv", index=False)
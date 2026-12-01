import numpy as np
import pandas as pd
from pkl_lightcurve_functions import (swift_mapping, storePickleCurveData, fitPost200Decay, fitLocalDecay)

results = []

no_steep_decay = swift_mapping[swift_mapping["steep_decay"].isin([True, False])]
print(f"Attempting Fitting {len(no_steep_decay)} GRBs")
progress = 0

for swiftID, row in no_steep_decay.iterrows(): # Loop for each GRB with no steep decay
    progress += 1 # Update progress tracker

    GRB = row["GRB"]

    print(f"\nProcessing {GRB} ({swiftID}), {progress}/{len(no_steep_decay)}")

    data = storePickleCurveData(swiftID) # Load the GRB data

    if data is None:
        print(f"Skipping {GRB}: Failed to load data")
        continue

    exclude_ranges = data["exclude_ranges"] # Get the flare exclusion intervals

    post_fit = fitPost200Decay(data, t_ref=200, fit_start=200, exclude_ranges=exclude_ranges) # Fit the decay after 200 seconds

    if post_fit is None:
        print(f"Skipping {GRB}: post-200s fit failed")
        continue

    post_result = post_fit[0]

    local_fit = fitLocalDecay(data, t_break=200, time_range=1.25, exclude_ranges=exclude_ranges) # Fit locally around 200 seconds to estimate L_X,200 (+-250 seconds atm)

    if local_fit is None:
        print(f"Skipping {GRB}: local fit failed")
        continue

    local_result = local_fit[0]

    alpha = post_result.params["alpha"].value # Store alpha and error
    alpha_error = post_result.params["alpha"].stderr
    logL200 = local_result.params["logL200"].value # Store logL200 and error
    logL200_error = local_result.params["logL200"].stderr

    L200 = 10**logL200 # Convert log luminosity back into luminosity

    if logL200_error is not None: # Convert uncertainty in log luminosity if it exists
        L200_error = np.log(10) * L200 * logL200_error
    else:
        L200_error = np.nan

    results.append({"GRB": GRB,
                    "Swift_ID": swiftID,
                    "alpha": alpha,
                    "alpha_error": alpha_error,
                    "L200": L200,
                    "L200_error": L200_error,
                    "logL200": logL200,
                    "logL200_error": logL200_error})

results_df = pd.DataFrame(results) # Construct the results table
print(results_df)
results_df.to_csv("results/alpha_luminosity_results.csv", index=False)
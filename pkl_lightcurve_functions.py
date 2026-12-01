import swifttools.ukssdc.data.GRB as udg
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from astropy.cosmology import FlatLambdaCDM
import dill
from pathlib import Path
from lmfit import Model
import json

def loadPickleLightCurveData(swift_id):
    '''Load the saved light-curve data for a GRB using its Swift id
    
    Parameters
    ----------
    swift_id : str
        The swift identifier of the GRB to be loaded'''
    
    swift_id = str(swift_id).zfill(8) # Ensure the id is 8 digits
    file_path = pickle_folder / f"{swift_id}.pkl"

    if not file_path.exists(): # Fails if the id is unknown
        print(f"No pickle file found for Swift ID {swift_id}.") 
        return None

    with open(file_path, "rb") as f: # Load pickle data
        return dill.load(f)

def LoadBurstAnalyserData(swift_ID):
    '''Load the burst analyser data for a chosen GRB

    Parameters
    ----------
    swift_id : str
        The swift identifier of the GRB to be loaded'''
    
    return udg.getBurstAnalyser(targetID=swift_ID, # Use swift id
                                returnData=True, # Return retrieved info
                                saveData=False) # Don't save the data to a file

def loadSpectrumData(swift_ID):
    '''Load the spectral fit data for a chosen GRB

    Parameters
    ----------
    swift_id : str
        The swift identifier of the GRB to be loaded'''
    
    swift_ID = str(swift_ID).zfill(8) # Ensure consistent ID format

    return udg.getSpectra(targetID=swift_ID, # Use swift id
                          returnData=True, # Return info
                          saveData=False,
                          saveImages=False)

def countRatePlot(swift_ID, lc_data):
    '''Plots all available sections of the count rate against time to create a light curve for a chosen GRB
    
    Parameters
    ----------
    swift_id : str
        The swift identifier of the GRB to be loaded
    lc_data : dict
        Dictionary containing light curve plot points '''
    
    plt.figure(figsize=(10, 6))
    
    light_curve = ["WTSLEW", "WT", "PC"]

    colours = ["#BCDADA", "#498DC4", "#3B27AB", "#000067"]
    colour = -1

    upper_section = lc_data["upper_limits"]["PC"]

    if upper_section is not None:
        upper_time = upper_section["Time"]
        upper_time_errpos = upper_section["TimePos"]
        upper_time_errneg = upper_section["TimeNeg"]
        upper_rate = upper_section["UpperLimit"]

    for section in light_curve: # First plot is for the full band light curve
        colour = colour + 1
        curve_section = lc_data["light_curves"][section]

        if curve_section is None:
            continue

        count_time = curve_section["Time"] # Assign variables for time and the positive and negative errors
        count_time_errpos = curve_section["TimePos"]
        count_time_errneg = curve_section["TimeNeg"]

        rate = curve_section["Rate"] # Assign variables for count rate, and the positive and negative errors
        rate_errpos = curve_section["RatePos"]
        rate_errneg = curve_section["RateNeg"]

        valid = (count_time > 0) & (rate > 0)

        plt.errorbar(count_time[valid], rate[valid], # Plot the light curve sections with error bars
                    xerr=np.abs(np.vstack((count_time_errneg[valid], count_time_errpos[valid]))),
                    yerr=np.vstack((np.abs(rate_errneg[valid]), rate_errpos[valid])),
                    fmt="o", color=colours[colour], markersize=3, capsize=0, label=section)

    if upper_section is not None:
        plt.errorbar(upper_time, upper_rate,
                    xerr=np.abs(np.vstack((upper_time_errneg, upper_time_errpos))),
                    fmt="v", color=colours[-1], markersize=4,
                    capsize=0, label="PC Upper Limits")

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Time since BAT trigger (s)")
    plt.ylabel(r"Count Rate (counts s$^{-1}$)")
    plt.title(f"{swift_ID} Swift/XRT Count Rate Light Curve")
    plt.legend()
    plt.grid(True, which="both", alpha=0.2)
    plt.tight_layout()
    #plt.savefig(f"lightcurve_plots/{GRB} Swift-XRT Count Rate Light Curve.png", dpi=300, bbox_inches="tight")
    plt.show()

def getRedshift(GRB_ID):
    '''Retrieve the redshift of a chosen GRB from the redshift catalogue
    
    Parameters
    ----------
    GRB_id : str
        The name of the GRB'''

    match = redshift_data[redshift_data["GRB"].str.upper().str.strip() == GRB_ID.upper()]

    if match.empty: # If no redshift is available, no redshift is returned
        return None

    z = pd.to_numeric(match.iloc[0]["Redshift"], errors="coerce")

    if pd.isna(z): # If the name is na or N/A, no redshift is returned
        return None

    return z

def extractCurveSection(data, columns):
    '''Extract selected columns from the lightcurve data'''

    if data is None:
        return None

    return {column: data[column].to_numpy() for column in columns}

def storePickleCurveData(swift_ID):
    '''Store the available light-curve data from a pickle file.
    Parameters
    ----------
    swift_id : str
        The swift identifier of the GRB to be loaded'''

    swift_ID = str(swift_ID).zfill(8)

    if swift_ID not in swift_mapping.index: # Find the GRB in the mapping table
        print(f"no valid mapping available for {swift_ID}")
        return None

    GRB_ID = swift_mapping.loc[swift_ID, "GRB_ID"]
    GRB = f"GRB {GRB_ID}"

    lc_data = loadPickleLightCurveData(swift_ID) # Load data 

    if lc_data is None: # If data fails to load
        return None

    z = getRedshift(GRB_ID) # Retrieve redshift
    spectrum_parameters = getSpectrumParameters(swift_ID, GRB_ID) # Retrieve the spectrum parameters

    stored_data = {"GRB": GRB,     # Create dictionary
                   "swift_id": str(swift_ID).zfill(8), # Ensure 8 digit format
                   "redshift": z,
                   "steep_decay": swift_mapping.loc[swift_ID, "steep_decay"],
                   "steep_decay_end_time": swift_mapping.loc[swift_ID, "Steep_Decay_End_Time"],
                   "spectrum_parameters": spectrum_parameters,
                   "light_curves": {},
                   "upper_limits": {},
                   "flux_data": {},
                   "luminosity": {}}

    light_curve_sections = {"WTSLEW": "WTSLEW_incbad", # Create dictionary for the light curve sections
                            "WT": "WT_incbad",
                            "PC": "PC_incbad"}

    columns = ["Time", "TimePos", "TimeNeg", "Rate", "RatePos", "RateNeg"] # Columns that are needed from the pickle file

    for name, section in light_curve_sections.items():
        stored_data["light_curves"][name] = extractCurveSection(lc_data.get(section), columns) # Get the column data

    stored_data["upper_limits"]["PC"] = extractCurveSection(lc_data.get("PCUL_incbad"), ["Time", "TimePos", "TimeNeg", "UpperLimit"])

    if z is None or spectrum_parameters is None: # Data is useless without the redshift
        stored_data["luminosity"] = {"WTSLEW": None, 
                                     "WT": None, 
                                     "PC": None}

    else: # Can proceed if the redshift exists
        ecf = spectrum_parameters["ECF"] # Assign variable for the ECF
        gamma = spectrum_parameters["Gamma"] # Assign variable for gamma

        for section in ["WTSLEW", "WT", "PC"]:
            curve = stored_data["light_curves"][section] # Get each section for the GRB

            if curve is None: # Skip missing sections
                stored_data["luminosity"][section] = None
                continue

            stored_data["luminosity"][section] = (countRateLuminosityConversion(z, # Run conversion for luminosity
                                                                                gamma, 
                                                                                ecf,
                                                                                curve["Time"],
                                                                                curve["TimePos"],
                                                                                curve["TimeNeg"],
                                                                                curve["Rate"],
                                                                                curve["RatePos"],
                                                                                curve["RateNeg"]))

    stored_data = addFlareRanges(stored_data, swift_ID)

    return stored_data

def countRateLuminosityConversion(z, gamma, ecf, obs_time, obs_time_errpos, obs_time_errneg, rate, rate_errpos, rate_errneg):
    '''Convert count rate into rest frame luminosity density using fixed ECF and a fixed photon index
    
    Parameters
    ----------
    z : float
        Redshift of the GRB
    gamma : float
        Photon index
    ecf: float
        The conversion factor
    obs_time: list
        Observed times of measurements
    obs_time_errpos : list
        Positive errors of the time measurements
    obs_time_errneg : list
        Negative errors of the time measurements
    rate: list
        Recorded count rates of the GRB
    rate_errpos : list
        Positive errors of the rate measurements
    rate_errneg : list
        Negative errors of the rate measurements  
    '''

    if z is None:
        raise ValueError("No redshift available; luminosity conversion cannot be performed")

    d_L = FlatLambdaCDM(H0=70, Om0=0.3).luminosity_distance(z).to("cm").value # Luminosity distance calculation using 70 kms^-1 Mpc^-1 Hubble constant (CITE), and the matter density parameter 0.3

    E1 = 0.3 # Lower energy limit (keV) of the band
    E2 = 10.0 # Upper energy limit (keV)
    E_nu = 1.0 # Reference energy

    flux = rate * ecf # Convert count rate to the observed flux
    flux_errpos = rate_errpos * ecf 
    flux_errneg = np.abs(rate_errneg) * ecf

    p = 2 - gamma
    if np.isclose(p, 0, atol=1e-8): # Edge case for p being close to 0
        conversion = 4.13e-18 / np.log(E2 / E1)
    else:
        conversion = (4.13e-18 * E_nu**(1 - gamma) * p / (E2**p - E1**p))

    flux_density = flux * conversion # Flux density
    flux_density_errpos = flux_errpos * conversion
    flux_density_errneg = flux_errneg * conversion

    beta = gamma - 1
    K = 4 * np.pi * d_L**2 * (1 + z)**(beta - 1) # Calculate the k correction

    luminosity = flux_density * K # Calculate luminosity using the flux density and k correction given the fixed gamma
    lum_errpos = flux_density_errpos * K
    lum_errneg = flux_density_errneg * K

    time_rest = obs_time / (1 + z) # Convert observed time to restframe time
    time_rest_errpos = obs_time_errpos / (1 + z)
    time_rest_errneg = obs_time_errneg / (1 + z)

    return {"TimeRest": time_rest,
            "TimeRestPos": time_rest_errpos,
            "TimeRestNeg": time_rest_errneg,
            "Luminosity": luminosity,
            "LuminosityPos": lum_errpos,
            "LuminosityNeg": lum_errneg}

def luminosityPlot(GRB, stored_data):
    '''Plots the luminosity data against rest frame time for a chosen GRB
    
    Parameters
    ----------
    GRB : str
        The GRB used in the plot
    stored_data: dict
        Dictionary containing all the GRB info'''

    z = stored_data["redshift"] # Check if redshift is available, if not, no conversion will have occured

    if z is None:
        raise ValueError(f"No redshift available for {GRB}, so luminosity plot cannot be produced.")

    fig, ax = plt.subplots(figsize=(10, 6))

    light_curve = ["WTSLEW", "WT", "PC"]
    #colours = ["#BCDADA", "#498DC4", "#3B27AB"]
    # add to ax.errorbar if needed : color=colours[i],

    for i, section in enumerate(light_curve):

        curve_section = stored_data["luminosity"][section]

        if curve_section is None:
            continue

        time_rest = curve_section["TimeRest"]
        luminosity = curve_section["Luminosity"]
        lum_errpos = curve_section["LuminosityPos"]
        lum_errneg = curve_section["LuminosityNeg"]

        valid = (time_rest > 0) & (luminosity > 0)

        ax.errorbar(time_rest[valid], luminosity[valid],
                     xerr=np.abs(np.vstack((curve_section["TimeRestNeg"][valid], curve_section["TimeRestPos"][valid]))),
                     yerr=np.vstack((lum_errneg[valid], lum_errpos[valid])),
                     fmt="o", alpha=0.8, color='gray', markersize=3, capsize=0)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Rest frame time (s)")
    ax.set_ylabel(r"Luminosity (erg s$^{-1}$ Hz$^{-1}$)")
    ax.set_title(f"{GRB} Swift/XRT Luminosity Light Curve")
    ax.legend()
    ax.grid(True, which="both", alpha=0.2)
    #ax.set_ylim(1e22, 1e35)

    fig.tight_layout()

    return fig, ax

def getSpectrumParameters(swift_ID, GRB_ID):
    '''Retrieve the ECF and time averaged PC photon index for a chosen GRB
    
    Parameters
    ----------
    swift_ID : str
        The swift identifier of the GRB to be loaded
    GRB_ID : str
        The name of the GRB'''

    match = ecf_data[ecf_data["GRB"] == GRB_ID] # Find the ECF

    if match.empty: # If no ECF is in the file
        print(f"Ignoring {GRB_ID} as there is no ECF available.")
        return None

    ecf = float(match.iloc[0]["ECF"]) # Assign a variable to the ECF

    try:
        spectrum_data = loadSpectrumData(swift_ID) # Retrieve spectrum data using Swift ID
    except RuntimeError as e: # If no spectrum data is retrieved, the loop does not crash now
        print(f"Skipping {GRB_ID} ({swift_ID})")
        return None 

    try:
        pc_fit = spectrum_data["interval0"]["PC"]["PowerLaw"] # Interval0 is the standard time averaged spectrum

        gamma = pc_fit["Gamma"]
        gamma_errpos = pc_fit["GammaPos"]
        gamma_errneg = pc_fit["GammaNeg"]

    except KeyError: # If no time averaged spectrum is available, nothing is returned
        print(f"Skipping {GRB_ID}: no time-averaged PC spectrum available.")
        return None

    return {"ECF": ecf,
            "Gamma": gamma,
            "GammaPos": gamma_errpos,
            "GammaNeg": gamma_errneg}

def storeObservedFluxData(swift_ID):
    """Extract observed flux light curves from pickle file.
       GRBs with or without flux uncertainties are included, and without flux measurements are excluded
       
    Parameters
    ----------
    swift_id : str
        The swift identifier of the GRB to be loaded'''"""

    lc_data = loadPickleLightCurveData(swift_ID)

    if lc_data is None: # End if no empty data
        return None

    flux_curves = {} # Will store the curves

    for mode in ["WTSLEW_incbad", "WT_incbad", "PC_incbad"]: # Check each observing modes to see if they are available
        if mode not in lc_data:
            continue

        df = lc_data[mode]

        if not {"Time", "Flux"}.issubset(df.columns): # Check that the needed columns are available first
            continue

        columns = [col for col in ["Time", "TimePos", "TimeNeg", "Flux", "FluxPos", "FluxNeg"] if col in df.columns] # Keep existing columns

        flux_curves[mode] = df[columns].copy()

    if not flux_curves:
        return None

    return {
        "Swift_ID": str(swift_ID).zfill(8),
        "flux_curves": flux_curves
    }

def powerLaw(log_time, logL200, alpha):
    """Power law expressed in log10 space."""
    return logL200 - alpha * log_time

def prepare_fitting(GRB_data, fit_start, fit_sections, exclude_ranges=None):
    """Prepare luminosities and times for lmfit modelling

    Parameters
    ----------
    GRB_data : dict
        Dictionary containing GRB info
    fit_start : float
        Time the fitting will start
    fit_sections : tuple
        Light curve sections included
    exclude_ranges : dict
        Time intervals that can be ignored"""
    
    if exclude_ranges is None:
        exclude_ranges = {}

    times = []
    luminosities = []
    luminosity_errors = []

    for section in fit_sections: # Collect data from requested lightcurve sections

        curve = GRB_data["luminosity"].get(section)

        if curve is None: # Ignore empty sections
            continue

        time = curve["TimeRest"]
        lum = curve["Luminosity"]
        lum_errpos = curve["LuminosityPos"]
        lum_errneg = curve["LuminosityNeg"]

        valid = ((time >= fit_start) & (time > 0) & (lum > 0) & np.isfinite(time) & np.isfinite(lum) & np.isfinite(lum_errpos) & np.isfinite(lum_errneg)) # Filter used as before

        for lower, upper in exclude_ranges.get(section, []): # Exclude any manually identified flare intervals
            valid &= ~((time >= lower) & (time <= upper))

        times.extend(time[valid])
        luminosities.extend(lum[valid])

        luminosity_errors.extend(0.5 * (np.abs(lum_errpos[valid]) + np.abs(lum_errneg[valid]))) # Approximate asymmetric uncertainties as symmetric

    times = np.asarray(times)
    luminosities = np.asarray(luminosities)
    luminosity_errors = np.asarray(luminosity_errors)

    if len(times) < 3: # Check that enough measurements are available
        print("Not enough valid points for fitting.")
        return None
    
    order = np.argsort(times)

    times = times[order]
    luminosities = luminosities[order]
    luminosity_errors = luminosity_errors[order]

    return times, luminosities, luminosity_errors

def fitLocalDecay(GRB_data, t_break=200, time_range=0.10, fit_sections=("WTSLEW", "WT", "PC"), exclude_ranges=None):
    """Fit a power law to the n_points closest to t_break and within a chosen interval (if a steep decay is present for example)

    Parameters
    ----------
    stored_data : dict
        Dictionary containing GRB info
    t_break : float
        Reference rest frame time
    n_points : int
        Number of neighbouring measurements used in the fitting
    fit_sections : tuple
        Light curve sections included
    exclude_ranges : dict
        Time intervals that can be ignored"""
    
    fitting_data = prepare_fitting(GRB_data, fit_start=0, fit_sections=fit_sections, exclude_ranges=exclude_ranges)
    if fitting_data is None:
        return None

    times, luminosities, luminosity_errors = fitting_data

    time_min = t_break * (1 - time_range)
    time_max = t_break * (1 + time_range)

    steep_end_time = GRB_data.get("steep_decay_end_time", np.nan) # Get the steep decay end time

    if pd.notna(steep_end_time): # If an end time exists, it is used as the lower fitting boundary
        time_min = max(time_min, steep_end_time)

    selected_indices = np.where((times >= time_min) & (times <= time_max))[0] # Select the measurements in the interval

    time_fit = times[selected_indices]
    lum_fit = luminosities[selected_indices]
    lum_err_fit = luminosity_errors[selected_indices]

    before_break = np.sum(time_fit < t_break) # Check there are enough points to perform a fit before and after 200s
    after_break = np.sum(time_fit >= t_break)

    if len(time_fit) < 3 or before_break < 1 or after_break < 1:
        print(f"Skipping {GRB_data['GRB']}: insufficient points")
        return None

    log_time = np.log10(time_fit / t_break) # Convert time into log space
    log_lum = np.log10(lum_fit) # Same for the luminosity (loglog plot)
    sigma_log_lum = lum_err_fit / (lum_fit * np.log(10)) # Convert luminosity uncertainties into log uncertainties

    valid_errors = (np.isfinite(sigma_log_lum) & (sigma_log_lum > 0)) # Check for valid (non-zero/non-negative uncertainties)

    if not np.all(valid_errors):
        weights = None
    else:
        weights = 1 / sigma_log_lum # Apply error weighting

    model = Model(powerLaw) # Create the lmfit model
    params = model.make_params(logL200=np.median(log_lum), alpha=1.0) # Specify the parameters
    result = model.fit(log_lum, params, log_time=log_time, weights=weights) # Create fitting

    if not result.success: # Fail for bad fittings using lmfit's sucess arg
        print(f"Skipping {GRB_data['GRB']}: fitting unsuccessful")
        return None

    alpha = result.params["alpha"].value # Find the alpha
    alpha_error = result.params["alpha"].stderr # And its error

    print(f"Reference time: {t_break} s, number of fitted points: {len(time_fit)}, decay index: {alpha:.4f}")
    if alpha_error is not None:
        print(f"Uncertainty: {alpha_error:.4f}") 

    print(result.fit_report())

    return result, time_fit, lum_fit

def fitPost200Decay(GRB_data, t_ref=200, fit_start=200, fit_sections=("WTSLEW", "WT", "PC"), exclude_ranges=None):
    """Fit a power law to all valid luminosity measurements after fit_start (defaults to 200s) in the rest frame.

    Parameters
    ----------
    GRB_data : dict
        Contains the GRB information
    t_ref : float
        Reference time which normalises the power law (default is 200s)
    fit_start : float
        Earliest rest frame time included, normally 200 seconds, but can be later if a steep decay segment extends too much
    fit_sections : tuple
        Lightcurve sections included
    exclude_ranges : dict
        Time intervals that are excluded, in rest-frame seconds for each section if needed 
    """

    fitting_data = prepare_fitting(GRB_data, fit_start=fit_start, fit_sections=fit_sections, exclude_ranges=exclude_ranges)
    
    if fitting_data is None:
        return None

    times, luminosities, luminosity_errors = fitting_data

    time_fit = times
    lum_fit = luminosities
    lum_err_fit = luminosity_errors

    log_time = np.log10(time_fit / t_ref) # Convert to log space
    log_lum = np.log10(lum_fit)
    sigma_log_lum = (lum_err_fit / (lum_fit * np.log(10))) # Convert luminosity uncertainties into log uncertainties

    valid_errors = (np.isfinite(sigma_log_lum) & (sigma_log_lum > 0))

    if np.all(valid_errors): # Apply error weighting where possible
        weights = 1 / sigma_log_lum
    else:
        weights = None

    model = Model(powerLaw) # Create and fit the power-law model

    params = model.make_params(logL200=np.median(log_lum), alpha=1.0)

    result = model.fit(log_lum, params, log_time=log_time, weights=weights)
    
    if not result.success:
        print(f"Skipping {GRB_data['GRB']}: fitting unsuccessful")
        return None

    alpha = result.params["alpha"].value
    alpha_error = result.params["alpha"].stderr

    print(f"Post-{fit_start} s fit: {len(time_fit)} measurements, Decay index: {alpha:.4f}")

    if alpha_error is not None:
        print(f"Uncertainty: {alpha_error:.4f}")

    print(result.fit_report())

    return result, time_fit, lum_fit

def addFlareRanges(GRB_data, swiftID):
    """Retrieve obs frame flare intervals and convert them to rest frame times.

    Parameters
    ----------
    GRB_data : dict
        Contains the GRB information
    swiftID : str
        Swift identifier for the GRB"""
    
    mapping_id = str(swiftID).zfill(8)
    mapping_row = swift_mapping.loc[mapping_id]

    flare_ranges_obs = json.loads(mapping_row["Flare_Ranges_Obs"]) # Retrieve observed frame flare intervals from the mapping file

    z = GRB_data["redshift"] # Convert observed frame intervals into rest frame intervals

    if z is None:
        flare_ranges_rest = []    
    else:
        flare_ranges_rest = [[start / (1 + z), end / (1 + z)] for start, end in flare_ranges_obs] # Rest frame conversion
    
    GRB_data["exclude_ranges"] = {section: flare_ranges_rest for section in GRB_data["luminosity"]} # Store the intervals for each luminosity light-curve section

    return GRB_data

pickle_folder = Path("pickle_files")
mapping_table = Path("datasets/swift_grb_mappings.csv")

swift_mapping = pd.read_csv(mapping_table, dtype={"Swift_ID": str}) # Load the mapping table
standard_name = swift_mapping["GRB"].str.fullmatch(r"GRB\s+\d{6}[A-Z]?", case=False, na=False) # Only keep standard GRB names
swift_mapping = swift_mapping[standard_name].copy()
swift_mapping["GRB_ID"] = (swift_mapping["GRB"].str.extract(r"(\d{6}[A-Z]?)", expand=False).str.upper()) # Extract GRB name
swift_mapping = swift_mapping.set_index("Swift_ID") # Use swift ID as the lookup index

redshift_data = pd.read_csv("datasets/redshifts.txt")
redshift_data["GRB"] = redshift_data["GRB"].str.strip().str.upper() # Consistent formatting for redshifts

ecf_data = pd.read_csv("datasets/ECF_values_sprs.csv", dtype={"GRB": str})
ecf_data["GRB"] = (ecf_data["GRB"].str.strip().str.upper().str.replace("GRB", "", regex=False)) # Ensure consistent formatting

print(f"{len(swift_mapping)} available GRBs")

under_200 = swift_mapping["Steep_Decay_End_Time"] < 200

print(f"Steep decay ending before200 s: {under_200.sum()}")

import swifttools.ukssdc.data.GRB as udg
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from astropy.cosmology import FlatLambdaCDM

def loadLightCurveData(GRB, include_bad='yes'):
    '''Load a the light curve data for a chosen GRB'''
    return udg.getLightCurves(GRBName=GRB,
                              saveData=False, # Does not download the data itself just loads it
                              returnData=True, # Return measurements in Python
                              incbad=include_bad, # Include the data with unreliable centroids
                              silent=False) # Show progress messages

def LoadBurstAnalyserData(GRB):
    '''Load the burst analyser data for a chosen GRB'''
    return udg.getBurstAnalyser(GRBName=GRB,
                                returnData=True, # Return retrieved info
                                saveData=False) # Don't save the data to a file

def loadSpectrumData(GRB):
    '''Load the spectral fit data for a chosen GRB'''
    return udg.getSpectra(GRBName=GRB,
                          returnData=True, # Return info
                          saveData=False,
                          saveImages=False)


def countRatePlot(GRB, lc_data):
    '''Plots all available sections of the count rate against time to create a light curve for a chosen GRB'''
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
    plt.title(f"{GRB} Swift/XRT Count Rate Light Curve")
    plt.legend()
    plt.grid(True, which="both", alpha=0.2)
    plt.tight_layout()
    #plt.savefig(f"lightcurve_plots/{GRB} Swift-XRT Count Rate Light Curve.png", dpi=300, bbox_inches="tight")
    plt.show()

def getRedshift(GRB):
    '''Retrieve the redshift of a chosen GRB from the redshift catalogue'''

    GRB = GRB.upper().replace("GRB", "").strip() # Remove 'GRB' prefix and any spaces from the GRB name

    match = redshift_data[redshift_data["GRB"].astype(str).str.upper() == GRB] # Find the matching GRB

    if match.empty: # If no redshift is available, no redshift is returned
        return None

    z = pd.to_numeric(match.iloc[0]["Redshift"], errors="coerce")

    if pd.isna(z): # If the name is na or N/A, no redshift is returned
        return None

    return z

def storeCurveData(GRB):
    '''Stores the available light-curve data for a chosen GRB'''

    lc_data = loadLightCurveData(GRB)
    burst_data = LoadBurstAnalyserData(GRB)
    z = getRedshift(GRB)
    spectrum_parameters = getSpectrumParameters(GRB)

    if "XRT" not in burst_data: # Temporary -- if no XRT data, the light curve data is not stored
        print(f"{GRB} has no XRT data available.")
        return None

    # Create dictionary for this GRB
    stored_data = {"GRB": GRB,
                   "redshift": z,
                   "spectrum_parameters": spectrum_parameters,
                   "light_curves": {},
                   "upper_limits": {},
                   "flux_data": {},
                   "luminosity": {}}

    light_curve = {"WTSLEW": "WTSLEW_incbad", # Sections of the light curve needed
                   "WT": "WT_incbad",     
                   "PC": "PC_incbad"}

    for name, section in light_curve.items():
        if section not in lc_data["Datasets"]:
            stored_data["light_curves"][name] = None # For missing sections
            continue
        curve_section = lc_data[section]
        stored_data["light_curves"][name] = {"Time": curve_section["Time"].to_numpy(), # Store the plot points and their errors           
                                             "TimePos": curve_section["TimePos"].to_numpy(),
                                             "TimeNeg": curve_section["TimeNeg"].to_numpy(),
                                             "Rate": curve_section["Rate"].to_numpy(),
                                             "RatePos": curve_section["RatePos"].to_numpy(),
                                             "RateNeg": curve_section["RateNeg"].to_numpy()}

    section = "PCUL_incbad" 
    if section not in lc_data["Datasets"]: # If no upper limits are available, they can be ignored
        stored_data["upper_limits"]["PC"] = None
    else:
        upper_section = lc_data[section]
        stored_data["upper_limits"]["PC"] = {"Time": upper_section["Time"].to_numpy(),
                                             "TimePos": upper_section["TimePos"].to_numpy(),
                                             "TimeNeg": upper_section["TimeNeg"].to_numpy(),
                                             "UpperLimit": upper_section["UpperLimit"].to_numpy()}
        
    for name in ["WT", "PC"]: # Store the Burst analyser data
        section = f"XRTBand_{name}_incbad"

        if section not in burst_data["XRT"]["Datasets"]: # Ignore if nothing to store
            stored_data["flux_data"][name] = None
            continue

        data = burst_data["XRT"][section]
        flux_data = {"Time": data["Time"].to_numpy(),
                     "TimePos": data["TimePos"].to_numpy(),
                     "TimeNeg": data["TimeNeg"].to_numpy(),
                    "Flux": data["Flux"].to_numpy(),
                    "FluxPos": data["FluxPosWithECFErr"].to_numpy(),
                    "FluxNeg": data["FluxNegWithECFErr"].to_numpy(),
                    "Gamma": data["Gamma"].to_numpy(),
                    "GammaPos": data["GammaPos"].to_numpy(),
                    "GammaNeg": data["GammaNeg"].to_numpy(),
                    "ECF": data["ECF"].to_numpy()}

        stored_data["flux_data"][name] = flux_data

    if z is None or spectrum_parameters is None: # If no z, gamma or ECf, then the luminosity conversion is not performed
        stored_data["luminosity"] = {"WTSLEW": None,
                                     "WT": None,
                                     "PC": None}

    else: # Calculate luminosity using the fixed ECF and photon index
        ecf = spectrum_parameters["ECF"]
        gamma = spectrum_parameters["Gamma"]

        for section in ["WTSLEW", "WT", "PC"]:
            curve = stored_data["light_curves"][section]

            if curve is None: # Ignore for missing sections
                stored_data["luminosity"][section] = None
                continue

            stored_data["luminosity"][section] = countRateLuminosityConversion(z, gamma, ecf, # Run the count rate conversion function if all conditions are met
                                                                               curve["Time"],
                                                                               curve["TimePos"],
                                                                               curve["TimeNeg"],
                                                                               curve["Rate"],
                                                                               curve["RatePos"],
                                                                               curve["RateNeg"])
            
    return stored_data

def countRateLuminosityConversion(z, gamma, ecf, obs_time, obs_time_errpos, obs_time_errneg, rate, rate_errpos, rate_errneg):
    '''Convert count rate into rest frame luminosity density using fixed ECF and a fixed photon index'''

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
    '''Plots the luminosity data against rest frame time for a chosen GRB'''

    z = stored_data["redshift"] # Check if redshift is available, if not, no conversion will have occured

    if z is None:
        raise ValueError(f"No redshift available for {GRB}, so luminosity plot cannot be produced.")

    plt.figure(figsize=(10, 6))

    light_curve = ["WT", "PC"]
    colours = ["#498DC4", "#3B27AB"]

    for i, section in enumerate(light_curve):

        curve_section = stored_data["luminosity"][section]

        if curve_section is None:
            continue

        time_rest = curve_section["TimeRest"]
        luminosity = curve_section["Luminosity"]
        lum_errpos = curve_section["LuminosityPos"]
        lum_errneg = curve_section["LuminosityNeg"]

        valid = (time_rest > 0) & (luminosity > 0)

        plt.errorbar(time_rest[valid], luminosity[valid],
                     xerr=np.abs(np.vstack((curve_section["TimeRestNeg"][valid], curve_section["TimeRestPos"][valid]))),
                     yerr=np.vstack((lum_errneg[valid], lum_errpos[valid])),
                     fmt="o", color=colours[i], markersize=3,
                     capsize=0, label=section)

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Rest frame time (s)")
    plt.ylabel(r"Luminosity density (erg s$^{-1}$ Hz$^{-1}$)")
    plt.title(f"{GRB} Swift/XRT Luminosity Light Curve")
    plt.legend()
    plt.grid(True, which="both", alpha=0.2)
    plt.tight_layout()
    #plt.savefig(f"luminosity_plots/{GRB} Swift XRT Luminosity Light Curve.png", dpi=300, bbox_inches="tight")
    plt.show()

def getSpectrumParameters(GRB):
    '''Retrieve the ECF and time averaged PC photon index for a chosen GRB'''

    GRB_ID = GRB.upper().replace("GRB", "").strip() # Make sure the GRB name is the same format as the redshift data load

    match = ecf_data[ecf_data["GRB"] == GRB_ID] # Find the ECF

    if match.empty: # If no ECF is in the file
        print(f"Ignoring {GRB} as there is no ECF available.")
        return None

    ecf = float(match.iloc[0]["ECF"]) # Assign a variable to the ECF
    spectrum_data = loadSpectrumData(GRB) # Find time-averaged spectrum using swifttools data load function

    try:
        pc_fit = spectrum_data["interval0"]["PC"]["PowerLaw"] # Interval0 is the standard time averaged spectrum

        gamma = pc_fit["Gamma"]
        gamma_errpos = pc_fit["GammaPos"]
        gamma_errneg = pc_fit["GammaNeg"]

    except KeyError: # If no time averaged spectrum is available, nothing is returned
        print(f"Skipping {GRB}: no time-averaged PC spectrum available.")
        return None

    return {"ECF": ecf,
            "Gamma": gamma,
            "GammaPos": gamma_errpos,
            "GammaNeg": gamma_errneg}


redshift_data = pd.read_csv("datasets/redshifts.txt")
ecf_data = pd.read_csv("datasets/ECF_values_sprs.csv", dtype={"GRB": str})
ecf_data["GRB"] = (ecf_data["GRB"].str.strip().str.upper().str.replace("GRB", "", regex=False)) # Ensure consistent formatting
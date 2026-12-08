# Jake-OConnor-MPhys
MPhys Project 26/27, investigating the intrinsic correlation of Gamma Ray Burst light curves

# Last Updated : 04/12/2026

## Python Files
### pkl_lightcurve_functions.py
- Imports
  - swifttools.ukssdc.data.GRB : swifttools API used to get GRB data from the site
  - numpy
  - matplotlib.pyplot
  - pandas
  - FlatLambdaCDM (astropy.cosmology) : for the Hubble constant for luminosity distance used in the luminosity conversion
  - dill : extract pickle file data
  - Path (pathlib) : easier file path loading for data
  - Model (lmfit) : used in fittings as it incorporates error weighting
  - json : for data extraction from strings in .csv files
  - re : ensure formatting of data from the mapping is consistent
  - ast : converts code to a tree of objects
- Contains the functions 
  - loadPickleLightCurveData()
      - Loads the light curve data from the pickle file for a chosen GRB using its Swift ID
      - Returns the data stored in the pickle file
  - loadBurstAnalyser()
      - Load and return burst analyser data for a chosen GRB using swifttools API
  - loadSpectrumData()
      - Load and return spectrum data for a chosen GRB using swifttools API
  - countRatePlot()
      - Creates a plot for the count rate of a chosen GRB using the light curve data
  - getRedshift()
      - Retrieve the redshift for a GRB so it can be uss
      - If no redshift is found, nothing is returned
  - extractCurveSection()
      - Extract chosen columns for light curve sections
  - storePickleCurveData()
      - Creates a dictionary of all the data for a GRB, including all parameters, columns used in plots and variables in calculations, or data exclusions
      - This is returned so that all info for a GRB is stored in one place
  - countRateLuminosityConversion()
      - For GRBs with a known conversion factor, photon index and redshift, this calculates the k-correction needed to convert count rate to luminosity for a GRB
      - Returns the rest frame times and luminosities with their errors so they can be plotted
  - luminosityPlot()
      - Create the luminosity plot for a chosen GRB
  - getSpectrumParameters()
      - Uses tables in the datasets/ folder to get the ECF and photon index for a GRB if it exists
  - storeObservedFluxData()
      - Extracts the flux light curves from the GRBs pickle file so it can be plotted
  - powerLaw()
      - Returns the logL at a chosen time using the logarithmic power law
  - prepareFitting()
      - Prepare the times and luminosities so a fitting can be applied using lmfit
  - fitCatalogueSection()
      - Find logL200 using the section of the local fitting it falls in from the broken power law (which uses the decay indexes and break times from the GRB catalogue)
      - Calculates logL200 from the data in the segment that passes through 200s and calculates an average for it
      - This calculated average is used as the normalisation of the fitting from the broken power law
  - plotCatalogueDecay()
      - Plot the broken power law once it has been normalised
      - Also returns a calculated logL200 from the fitting now it has been normalised (if normalisation is not set to 200s already)
  - fitPost200Decay()
      - Fit a power law using lmfit for all valid data to find the decay index for the rest of the light curve past 200s
      - Valid data includes any data that is not part of a steep decay or a flare interval, past 200s
  - addFlareRanges()
      - Adds the flare ranges to the dictionary containing GRB data in rest frame time, by converting it from its observed frame using redshift
- At the bottom of the file, the datasets used in some of the functions are also loaded (such as the ECF (conversion factor) and redshift tables)
- Also loads the mapping file as swift_mapping
- These functions are called in different python files, but kept in the same file for organisation 
### single_lightcurve.py
- Imports
    - numpy
    - matplotlib.pyplot
    - storePickleCurveData, countRatePlot, luminosityPlot, swift_mapping, fitCatalogueSection, fitPost200Decay, plotCatalogueDecay (pkl_lightcurve_functions)
- Using the chosen fitting function (luminosity, count rate, flux), a plot is made here for a GRBs light curve
    - If luminosity is chosen, the fitting for logL200 and alpha200 is attempted
### pkl_multi_lightcurve_functions.py
- Imports
    - numpy
    - matplotlib.pyplot
    - pandas
    - storePickleCurveData, storeObservedFluxData, swift_mapping (pkl_lightcurve_functions)
- Contains the functions
    - multipleCountRatePlot()
        - The count rate light curve is plotted on a figure for a chosen amount of GRBs
    - multipleFluxPlot()
        - The flux light curve is plotted on a figure for a chosen amount of GRBs
    - multipleLuminosityPlot()
        - The luminosity light curve is plotted on a figure for a chosen amount of GRBs, provided the data is sufficient for the conversion to be performed
    - multipleLuminositySubPlot()
        - Identical to the multiple luminosity plot, except that GRBs with a steep decay are plotted on one side and without are plotted on the other
- All these functions are called after a loop that goes through all GRBs in the mapping and loads their data to be stored in a list that is looped through in the functions
    - If luminosity is chosen, any GRB without sufficient data used for the redshift conversion and k-correction is skipped, so less GRBs will be plotted on the same graph
### create_mapping.py
- Imports
  - html : Used for strings that are in html format in the GRB catalogue
  - swifttools.ukssdc.query : Used to check for matches for the names of the GRBs from their pickle file names which use the Swift ID
  - pandas
  - re
  - json
  - Path (pathlib)
- Contains the functions
  - fixCatalogueNumber()
    - For a chosen value in the GRB catalogue (html), formatting corrections are applied to ensure consistency
  - normaliseGRBName()
    - Convert the chosen value to a common format for other datasets
  - parseFlareTimes()
    - Convert the flare intervals from Flare_times_sprs_2.csv into a consistent list format
  -  createSwiftGRBMapping()
    - Use the swifttools query function to catalogue all the GRBs with a pickle file into one exported .csv file, that can be loaded easily
    - Then once they have been matched, add columns (if applicable) for each GRB for:
        - redshifts
        - flare intervals
        - if they have steep decays
        - steep decay end times
        - break times and their decay indexes for each interval
      - Some information is also printed for counts of certain parts (such as how many GRBs were sucessfully mapped, how many have redshift etc.)
- The purpose of this file is to create a .csv file that contains all the data used in other functions in one place as they are originally spread across various files with different file types 
### create_alpha_L_table.py
- Imports
  - numpy
  - pandas
  - swift_mapping, storePickleCurveData, fitPost200Decay, fitCatalogueSection (pkl_lightcurve_functions)
- This is just a script that tries to apply a fitting for the GRBs contained in the catalogue with a steep decay that ends before 200s or no steep decay
- If a fitting is sucessful for the decay index past 200s and the catalogue decay index sections are sucessfully normalised, logL200 and alpha200 are added to a table
- Once complete, the table is exported as alpha_luminosity_results.csv with errors so they can be plotted
### alpha_L_plot.py
- Imports
  - matplotlib.pyplot
  - numpy
  - pandas
  - Path (pathlib)
  - odrpack : Used for ODR fitting of the data, as it incorporates error weighting
  - spearmanr (scipy.stats) : Used to perform a Spearman's rank test to see the correlation
- Contains the functions
  - linearFitting.py
    - Creates an unweighted (no error incorporation) fitting of the data
    - This was just used to compare to the ODR fitting to the linear to see how the errors influenced the result
  - linearModel()
    - Defines a linear model for ODR to use
  - ODRFitting()
    - Creates a fitting using the ODR module
    - This also creates 2 lines running parallel which represent the 2 sigma RMS deviations from the fitting line
  - bootstrapODR()
    - Perform bootstrapping on the data for a chosen amount of times
    - This then gives the 95% confidence interval, plotted as a shaded region with the ODR fitting
  - spearmanTest()
    - Perform a Spearman's rank test on a chosen set of data to get its correlation and significance
- This code loads the data from alpha_luminosity_results.csv and then plots it using the fitting functions and statistical tests
## Other Folders
**Note** : my .gitignore excludes .png and .pkl files from imports, so some of these may be empty (labelled [hidden] if so)
### datasets/
- Stores all the tables containing useful data
- Contains:
    - ECF_values_sprs.csv : Table of ECFs (error conversion factor) for certain GRBs
    - end_times_of_steep_decays.pkl [hidden] : Contains the end times of steep decays for GRBs that have them as a pickle file
    - Flare_times_sprs_2.csv : Table of the flare intervals for GRBs
    - GRB_catalogue.txt : A html format table downloaded from the swift.ac.uk site which contains information for all GRBs detected by Swift
    - redshifts.txt : Table of redshifts for GRBs where it is known
    - steep_decays.csv : Simple boolean table stating if GRBs have a steep decay (Y/N)
    - swift_grb_mappings.csv : My mapping file that contains all useful information extracted from the above datasets, stored in one place
### lightcurve_plots/
- Contains figures of light curves of a single GRB
### multi_lightcurve_plots/
- Contains figures where multiple light curves have been plotted together
### non_pkl_code/
- Old code from when I was loading light curve data directly from each site, rather than having all light curve data stored as .pkl
### notebooks/
- Old jupyter notebooks from the start of the project, when I was first familiarising myself with swifftools API
- This code has since been converted to python scripts
### other_plots/
- Contains figures that aren't light curves (currently the decay index against luminosity drafts)
### pickle_files/ [hidden]
- All 1924 .pkl files for every GRBs (from Daniel Booth)
### results/
- Outputs from scripts that create tables of results
- Currently only contains the alpha_luminosity_results.csv

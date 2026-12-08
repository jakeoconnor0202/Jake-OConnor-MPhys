import numpy as np
import html
import swifttools.ukssdc.query as uq
import pandas as pd
import re
import json
from pathlib import Path # Used for assigning variables to specific file paths

pickle_folder = Path("pickle_files")
redshift_file = Path("datasets/redshifts.txt")
flare_file = Path("datasets/Flare_times_sprs_2.csv")
output_file = Path("datasets/swift_grb_mappings.csv")
steep_file = Path("datasets/steep_decays.csv")
steep_end_file = Path("datasets/end_times_of_steep_decays.pkl")
catalogue_file = Path("datasets/GRB_catalogue.txt")

def fixCatalogueNumber(value):
    '''Apply corrections to a chosen value in the GRB catalogue'''
    if pd.isna(value):
        return float("nan")

    value = html.unescape(str(value)).strip()

    if value.upper() in {"", "N/A", "NA", "TBD"}:
        return float("nan")

    match = re.fullmatch(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*[×x]\s*10\s*<sup>\s*([+-]?\d+)\s*</sup>", value) # did not write this myself 

    if match:
        number, exponent = match.groups()
        return float(number) * 10**int(exponent)

    return pd.to_numeric(value, errors="coerce")

def normaliseGRBName(name):
    '''Convert catalogue and redshift names to a common form'''

    if pd.isna(name): # Ignore for na
        return None

    name = str(name).strip().upper()
    match = re.search(r'(\d{6}[A-Z]?)', name) # Extract the GRB designation, ignoring prefixes and descriptions
    
    if match:
        return match.group(1)

    return None

def parseFlareTimes(value):
    """Convert flare intervals from csv into times"""

    if pd.isna(value) or str(value).strip().lower() in {"", "nan"}: # Ignore rows with na (no flare)
        return []

    intervals = []

    for interval in str(value).split(","): # Works for if there are multiple intervals using comma separator

        match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*", interval) # I did not do this myself icl

        if match is None: # If text is uninterprettable
            raise ValueError(f"Could not interpret flare interval: {interval}")

        start, end = map(float, match.groups())

        if end < start: # If range is formatted wrong
            raise ValueError(f"Flare interval ends before it starts: {interval}")

        intervals.append([start, end])

    return intervals

def fixCatalogueError(value):
    '''Convert asymmetric catalogue errors into a representative symmetric error'''

    if pd.isna(value):
        return float("nan")

    value = html.unescape(str(value)).strip() # Fix formatting to be consistent

    if value.upper() in {"", "N/A", "NA", "TBD"}:
        return float("nan")

    parts = [part.strip() for part in value.split(",") if part.strip()] # Split the positive and negative errors
   
    errors = [fixCatalogueNumber(part) for part in parts] # Convert each side into a number
    errors = [abs(float(error)) for error in errors if pd.notna(error)] # Keep valid numerical errors and use their absolute magnitudes

    if len(errors) == 0:
        return float("nan")

    return np.mean(errors) # Average the two sides to obtain the representative symmetric error

def createSwiftGRBMapping():
    '''Use swifttools query function to catalogue all GRBs'''

    # Query swifttools

    q = uq.GRBQuery(cat="UK_XRT", silent=False) # retrieve all available Swift GRB catalogue entries, silent=False will show the outputs
    q.maxRows = 2000  # Set before submitting
    q.addCol("*") # Add column
    q.submit() # Submit query

    catalogue = q.results.copy() # Store results of the quer

    # Create mapping table

    mapping = catalogue[["name", "targetID"]].copy() # Create a mapping table
    mapping.columns = ["GRB", "Swift_ID"] # Add columns
    
    mapping["Swift_ID"] = pd.to_numeric(mapping["Swift_ID"], errors="coerce") # Remove missing IDs
    mapping = mapping.dropna(subset=["Swift_ID"])
    mapping = mapping[mapping["Swift_ID"] > 0]

    mapping["Swift_ID"] = (mapping["Swift_ID"].astype(int).astype(str).str.zfill(8)) # Fix formatting for target IDs
    mapping = mapping.drop_duplicates(subset="Swift_ID") # 

    mapping["GRB_Key"] = mapping["GRB"].apply(normaliseGRBName)

    # Add redshifts

    redshifts = pd.read_csv(redshift_file)
    redshift_names = set(redshifts["GRB"].apply(normaliseGRBName).dropna())

    mapping["Has_Redshift_Entry"] = mapping["GRB_Key"].isin(redshift_names)

    # Pickle IDs

    pickle_ids = {file.stem.zfill(8) for file in pickle_folder.glob("*.pkl")} # Find all pickle IDs
    print(len(pickle_ids))

    pickle_mapping = pd.DataFrame({"Swift_ID": sorted(pickle_ids)}) # Create a table creating every pickle ID

    pickle_mapping = pickle_mapping.merge(mapping[["GRB", "Swift_ID", "Has_Redshift_Entry"]], on="Swift_ID", how="left") # Match catalogue names to the pickle IDs
    pickle_mapping["Has_Pickle"] = True # Set true for all values as it is always true

    redshift_mapping = mapping[mapping["Has_Redshift_Entry"]].copy() # Add catalogue GRBs with redshift entries but no pickle folder
    redshift_mapping = redshift_mapping[~redshift_mapping["Swift_ID"].isin(pickle_ids)] # Exclude if already in
    redshift_mapping["Has_Pickle"] = False # Set false in this case

    mapping = pd.concat([pickle_mapping, redshift_mapping[["GRB", "Swift_ID", "Has_Redshift_Entry", "Has_Pickle"]]], ignore_index=True)

    mapping["GRB_Key"] = mapping["GRB"].apply(normaliseGRBName) # Add normalised GRB names again for matching the flare table

    # Flare times

    flare_table = pd.read_csv(flare_file, dtype="string") # Read flare table
    flare_table.columns = flare_table.columns.str.strip()

    flare_table["GRB_Key"] = flare_table["GRB"].apply(normaliseGRBName) # Normalise GRB names in flare table (just in case)
    flare_table["Flare_Ranges_Obs"] = flare_table["Flare times"].apply(parseFlareTimes) # Convert flare times into a list of intervals

    flare_ranges_by_grb = (flare_table.dropna(subset=["GRB_Key"]).groupby("GRB_Key")["Flare_Ranges_Obs"].agg(lambda groups: [interval for group in groups for interval in group])) # Create a dictionary that matches GRB names to flare intervals

    mapping["Flare_Ranges_Obs"] = mapping["GRB_Key"].map(flare_ranges_by_grb) # Match flare intervals to the mapping
    mapping["Flare_Ranges_Obs"] = mapping["Flare_Ranges_Obs"].apply(lambda ranges: ranges if isinstance(ranges, list) else []) # Replace missing flare entries with empty lists
    mapping["Flare_Ranges_Obs"] = mapping["Flare_Ranges_Obs"].apply(json.dumps)  # Convert lists into JSON strings for CSV storage

    # Steep decays

    steep_table = pd.read_csv(steep_file, dtype="string") # Read the steep decay file
    steep_table.columns = steep_table.columns.str.strip()

    steep_table["GRB_Key"] = steep_table["GRB"].apply(normaliseGRBName) # Normalise the name of the GRB

    steep_table["steep_decay"] = (steep_table["steep"].str.strip().str.upper().map({"Y": True, "N": False})) # Convert Y and N to true and False
    
    steep_decay_by_grb = steep_table.set_index("GRB_Key")["steep_decay"] # Create a dictionary matching GRB names to steep decay

    mapping["steep_decay"] = mapping["GRB_Key"].map(steep_decay_by_grb) # Match the steep decay to the table
    mapping["steep_decay"] = mapping["steep_decay"].astype("boolean") # Assume any GRBs with no match do not have a steep decay

    # Steep decay end times

    steep_end_times = pd.read_pickle(steep_end_file)

    mapping["Steep_Decay_End_Time"] = mapping["GRB_Key"].map(steep_end_times)

    # GRB catalogue light curve parameters

    xrt_catalogue = pd.read_csv(catalogue_file, sep="|", dtype="string")
    xrt_catalogue.columns = xrt_catalogue.columns.str.strip()
    print("\nCatalogue columns:")
    print(xrt_catalogue.columns.tolist())

    xrt_catalogue["GRB_Key"] = (xrt_catalogue["GRB"].apply(normaliseGRBName))

    alpha_list = [f"alpha_{i}" for i in range(1, 7)] # Get the alpha coloumns for all breaks
    alpha_errors_list = [f"D_alpha_{i}" for i in range(1, 7)] # Get error in alpha columns too
    break_list = [f"break_{i}" for i in range(1, 6)] # Get the break times
    break_errors_list = [f"D_break_{i}" for i in range(1, 6)] # Break time errors

    for column_list in [alpha_list, break_list]: # Convert alpha values and break times
        for column in column_list:
            xrt_catalogue[column] = xrt_catalogue[column].map(fixCatalogueNumber)

    for column_list in [alpha_errors_list, break_errors_list]: # Convert alpha and break uncertainties
        for column in column_list:
            xrt_catalogue[column] = xrt_catalogue[column].map(fixCatalogueError) # Use error function

    catalogue_lookup = (xrt_catalogue.dropna(subset=["GRB_Key"]).drop_duplicates(subset="GRB_Key").set_index("GRB_Key"))

    catalogue_lookup["alpha_list"] = catalogue_lookup[alpha_list].values.tolist()
    catalogue_lookup["alpha_errors_list"] = catalogue_lookup[alpha_errors_list].values.tolist()
    catalogue_lookup["break_list"] = catalogue_lookup[break_list].values.tolist()
    catalogue_lookup["break_errors_list"] = catalogue_lookup[break_errors_list].values.tolist()

    for column in ["alpha_list", "alpha_errors_list", "break_list", "break_errors_list"]:
        mapping[column] = mapping["GRB_Key"].map(catalogue_lookup[column])

    # Final corrections

    mapping["Has_Redshift_Entry"] = (mapping["Has_Redshift_Entry"].fillna(False).astype(bool)) # Fill na with false
    mapping["Has_Pickle"] = mapping["Has_Pickle"].fillna(False).astype(bool)
    mapping["Pickle_Status"] = mapping["Has_Pickle"].map({True: "Yes", False: "No"})

    mapping = mapping.sort_values("Swift_ID") # Sort based on ID
    mapping = mapping[["GRB", "Swift_ID", "Has_Redshift_Entry", "Has_Pickle", "Pickle_Status", "Flare_Ranges_Obs", "steep_decay", "Steep_Decay_End_Time", "alpha_list", "alpha_errors_list", "break_list", "break_errors_list"]]
    
    mapping.to_csv(output_file, index=False) # Output as a CSV

    unmatched = mapping[mapping["GRB"].isna() & mapping["Has_Pickle"]] # Ids with no catalogue match

    print(f"{len(mapping)} mappings")
    print(f"With pickle: {mapping['Has_Pickle'].sum()}")
    print(f"Without pickle: {(~mapping['Has_Pickle']).sum()}")
    print(f"With redshift: {mapping['Has_Redshift_Entry'].sum()}")
    print(f"Pickle IDs without a catalogue match: {len(unmatched)}")
    print(f"With flare intervals: {(mapping['Flare_Ranges_Obs'] != '[]').sum()}")
    print(f"With steep decay: {mapping['steep_decay'].sum()}")

    return mapping

swift_mapping = createSwiftGRBMapping()

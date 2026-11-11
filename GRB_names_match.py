
import swifttools.ukssdc.query as uq
import pandas as pd
import re
from pathlib import Path # Used for assigning variables to specific file paths

pickle_folder = Path("pickle_files")
redshift_file = Path("datasets/redshifts.txt")
output_file = Path("datasets/swift_grb_mappings.csv")


def normaliseGRBName(name):
    '''Convert catalogue and redshift names to a common form'''

    if pd.isna(name): # Ignore for na
        return None

    name = str(name).strip().upper()
    match = re.search(r'(\d{6}[A-Z]?)', name) # Extract the GRB designation, ignoring prefixes and descriptions
    
    if match:
        return match.group(1)

    return None

def createSwiftGRBMapping():
    '''Use swifttools query function to catalogue all GRBs and '''

    q = uq.GRBQuery(cat="UK_XRT", silent=False) # retrieve all available Swift GRB catalogue entries, silent=False will show the outputs
    q.maxRows = 2000  # Set before submitting
    q.addCol("*") # Add column
    q.submit() # Submit query

    catalogue = q.results.copy() # Store results of the quer

    mapping = catalogue[["name", "targetID"]].copy() # Create a mapping table
    mapping.columns = ["GRB", "Swift_ID"] # Add columns
    
    mapping["Swift_ID"] = pd.to_numeric(mapping["Swift_ID"], errors="coerce") # Remove missing IDs
    mapping = mapping.dropna(subset=["Swift_ID"])
    mapping = mapping[mapping["Swift_ID"] > 0]

    mapping["Swift_ID"] = (mapping["Swift_ID"].astype(int).astype(str).str.zfill(8)) # Fix formatting for target IDs
    mapping = mapping.drop_duplicates(subset="Swift_ID") # 

    mapping["GRB_Key"] = mapping["GRB"].apply(normaliseGRBName)

    redshifts = pd.read_csv(redshift_file)
    redshift_names = set(redshifts["GRB"].apply(normaliseGRBName).dropna())

    mapping["Has_Redshift_Entry"] = mapping["GRB_Key"].isin(redshift_names)

    pickle_ids = {file.stem.zfill(8) for file in pickle_folder.glob("*.pkl")} # Find all pickle IDs
    print(len(pickle_ids))

    pickle_mapping = pd.DataFrame({"Swift_ID": sorted(pickle_ids)}) # Create a table creating every pickle ID

    pickle_mapping = pickle_mapping.merge(mapping[["GRB", "Swift_ID", "Has_Redshift_Entry"]], on="Swift_ID", how="left") # Match catalogue names to the pickle IDs
    pickle_mapping["Has_Pickle"] = True # Set true for all values as it is always true

    redshift_mapping = mapping[mapping["Has_Redshift_Entry"]].copy() # Add catalogue GRBs with redshift entries but no pickle folder
    redshift_mapping = redshift_mapping[~redshift_mapping["Swift_ID"].isin(pickle_ids)] # Exclude if already in
    redshift_mapping["Has_Pickle"] = False # Set false in this case

    mapping = pd.concat([pickle_mapping, redshift_mapping[["GRB", "Swift_ID", "Has_Redshift_Entry", "Has_Pickle"]]],ignore_index=True) # Combine both 

    mapping["Has_Redshift_Entry"] = (mapping["Has_Redshift_Entry"].fillna(False).astype(bool)) # Fill na with false
    mapping["Has_Pickle"] = mapping["Has_Pickle"].fillna(False).astype(bool)
    mapping["Pickle_Status"] = mapping["Has_Pickle"].map({True: "Yes", False: "No"})

    mapping = mapping.sort_values("Swift_ID") # Sort based on ID
    mapping = mapping[["GRB", "Swift_ID", "Has_Redshift_Entry", "Has_Pickle", "Pickle_Status"]]

    mapping.to_csv(output_file, index=False) # Output as a CSV

    unmatched = mapping[mapping["GRB"].isna() & mapping["Has_Pickle"]] # Ids with no catalogue match

    print(f"{len(mapping)} mappings")
    print(f"With pickle: {mapping['Has_Pickle'].sum()}")
    print(f"Without pickle: {(~mapping['Has_Pickle']).sum()}")
    print(f"With redshift: {mapping['Has_Redshift_Entry'].sum()}")
    print(f"Pickle IDs without a catalogue match: {len(unmatched)}")

    return mapping

swift_mapping = createSwiftGRBMapping()

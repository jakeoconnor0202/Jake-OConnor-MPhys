import pandas as pd
import numpy as np

catalogue = pd.read_csv("datasets/GRB_catalogue.txt", sep="|", skiprows=1, skipfooter=1, engine="python") # Load catalogue

catalogue.columns = catalogue.columns.str.strip() # Remove spaces around column names
for column in catalogue.select_dtypes(include="object").columns:
    catalogue[column] = catalogue[column].str.strip() # Removes space around text

catalogue = catalogue.drop(columns=["Flux_11", "Flux_24"])
catalogue = catalogue.replace(r"&times;10<sup>", "e", regex=True)
catalogue = catalogue.replace(r"</sup>", "", regex=True)
catalogue = catalogue.replace("N/A", np.nan) # Replace N/A with np.nan

catalogue = catalogue[catalogue["GRB"].str.startswith("GRB ", na=False)].copy() # Only allow GRBs (not SGR or other weird ones)
catalogue["GRB_ID"] = (catalogue["GRB"].str.replace("GRB ", "", regex=False).str.strip().str.upper()) # Same format for both tables for GRB name

print("GRBs in catalogue:", len(catalogue))

redshift_data = pd.read_csv("datasets/redshifts.txt") # Load redshift table

redshift_data.columns = redshift_data.columns.str.strip()
redshift_data = redshift_data.rename(columns={"Redshift": "Redshift_1"}) # Ensure their aren't two columns with the same name
                                     
redshift_data["GRB_ID"] = (redshift_data["GRB"].astype(str).str.strip().str.upper())

catalogue["GRB_ID"] = (catalogue["GRB"].str.replace("GRB ", "", regex=False).str.strip()) # Change GRB name column so it is consistent with the redshift table (ready to be combined)
redshift_data["GRB_ID"] = redshift_data["GRB"]


merged_data = catalogue.merge(redshift_data[["GRB_ID", "Redshift_1"]], # combine the 2 tables 
                              on="GRB_ID", 
                              how="left", # keep any GRB regardless of if it is in the redshift table (so newer GRBs arent lost)
                              indicator=True) # Add a column that says if a match was found


matched_grbs = merged_data[merged_data["_merge"] == "both"].copy() # GRBs in both tables
unmatched_grbs = merged_data[merged_data["_merge"] == "left_only"].copy() # GRBs in the catalogue but not the redshift table

print("GRBs with matching redshift:", len(matched_grbs))
print("GRBs without matching redshift:", len(unmatched_grbs))

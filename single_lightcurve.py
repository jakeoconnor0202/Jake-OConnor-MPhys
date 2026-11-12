import matplotlib.pyplot as plt
import numpy as np
from pkl_lightcurve_functions import storePickleCurveData, countRatePlot, luminosityPlot, swift_mapping

swift_mapping = swift_mapping[(swift_mapping["Has_Pickle"]) & (swift_mapping["Has_Redshift_Entry"])].copy() # Only keep entries with pickle files and a redshift

print(f"{len(swift_mapping)} available GRBs")

row_number = 104
swiftID = swift_mapping.index[row_number]
GRB_name = swift_mapping.iloc[row_number]["GRB"]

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

    countRatePlot(swiftID, GRB_data)
    luminosityPlot(GRB_data["GRB"], GRB_data)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

results_table = Path("datasets/swift_grb_mappings.csv")

results = pd.read_csv(results_table , dtype={"Swift_ID": str}) # Load the results
results["GRB_ID"] = (results["GRB"].str.extract(r"(\d{6}[A-Z]?)", expand=False).str.upper()) # Extract GRB name

results = results.set_index("Swift_ID") # Use swift ID as the lookup index

alpha = results["alpha"] # Store alpha and error
alpha_error = results["alpha_error"]
logL200 = results["logL200"] # Store logL200 and error
logL200_error = results["logL200_error"]
L200 = results["logL200_error"]# Store logL200 and error
L200_error = results["logL200_error"]

print(f"{len(results)} to plot")

fig, ax = plt.subplots(figsize=(10, 6))

for swiftID, result in results.iterrows():

    ax.errorbar(result["logL200"], result["alpha"],
                    xerr=np.abs(result["logL200_error"]),
                    yerr=np.abs(result["alpha_error"]),
                    fmt="o", alpha=1, color='black', markersize=3, capsize=0)

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(r"$\log_{10}(L_{\mathrm{X,200}})$ (erg s$^{-1}$)")
ax.set_ylabel(r"$\alpha_{\mathrm{X,>200s}}$")
ax.set_title("GRB X-ray luminosity decay correlation")
ax.grid(True, alpha=0.2)
ax.legend()
ax.grid(True, which="both", alpha=0.2)

plt.savefig("multi_lightcurve_plots/Luminosity LCs - Classification comparison.png", dpi=300, bbox_inches="tight")
plt.show()

fig.tight_layout()

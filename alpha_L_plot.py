import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path


results_table = Path("results/alpha_luminosity_results.csv")

results = pd.read_csv(results_table , dtype={"Swift_ID": str}) # Load the results
results["GRB_ID"] = (results["GRB"].str.extract(r"(\d{6}[A-Z]?)", expand=False).str.upper()) # Extract GRB name

results = results.set_index("Swift_ID") # Use swift ID as the lookup index

alpha = results["alpha"] # Store alpha and error
alpha_error = results["alpha_error"]
logL200 = results["logL200"] # Store logL200 and error
logL200_error = results["logL200_error"]
L200 = results["logL200_error"]# Store logL200 and error
L200_error = results["logL200_error"]

fig, ax = plt.subplots(figsize=(10, 6))

for swiftID, result in results.iterrows():

    ax.errorbar(result["logL200"], result["alpha"],
                    xerr=np.abs(result["logL200_error"]),
                    yerr=np.abs(result["alpha_error"]),
                    fmt="o", alpha=1, color='black', markersize=3, capsize=0)

x = results["logL200"].to_numpy()
y = results["alpha"].to_numpy()

slope, intercept = np.polyfit(x, y, 1) # Linear regression using numpy polyfit

y_fit = slope * x + intercept # Calculate the predicted values
residuals = y - y_fit # Find residuals

rms = np.sqrt(np.mean(residuals**2)) # Calculate RMS deviation around the regression (one sigma)

x_line = np.linspace(x.min(), x.max(), 200) # Generate equidistsnt points for the regression line to be drawn onto a plot 
y_line = slope * x_line + intercept

ax.plot(x_line, y_line, color="gray", linewidth=1.5, label="Linear regression") # Plot best fit line
ax.plot(x_line, y_line + 2*rms, color="gray", linestyle="--", linewidth=1, label=r"$\pm 2\sigma$ RMS") # Plot the parallel 2 sigma RMS upper bound
ax.plot(x_line, y_line - 2*rms, color="gray", linestyle="--", linewidth=1) # Plot the lower bound

ax.legend()

print(f"{len(x)} GRBs Plotted")
print(f"y = {slope:.4f} x + {intercept:.4f}")
print(f"2 sigma RMS scatter: {2*rms:.4f}")

ax.set_xlabel(r"$\log_{10}(L_{\mathrm{X,200}})$ (erg s$^{-1}$)")
ax.set_ylabel(r"$\alpha_{\mathrm{X,>200s}}$")
ax.set_title(f"GRB X-ray luminosity decay correlation for {len(results)} non-steep decay GRBs")
ax.grid(True, which="both", alpha=0.2)

plt.savefig("other_plots/non-steep-decay alpha luminosity linear regression.png", dpi=300, bbox_inches="tight")
plt.show()

fig.tight_layout()

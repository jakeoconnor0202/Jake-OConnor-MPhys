import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
import odrpack
from scipy.stats import spearmanr

include_redshift = False

results_table = Path("results/alpha_luminosity_results.csv")

results = pd.read_csv(results_table, dtype={"Swift_ID": str})
results["GRB_ID"] = (results["GRB"].str.extract(r"(\d{6}[A-Z]?)", expand=False).str.upper())
results = results.set_index("Swift_ID")

numeric_columns = ["alpha", "alpha_error", "logL200", "logL200_error", "redshift"]

for column in numeric_columns:
    results[column] = pd.to_numeric(results[column], errors="coerce")

valid_fits = (np.isfinite(results["alpha"]) & np.isfinite(results["logL200"])) # Select only rows with both fittings

plot_results = results.loc[valid_fits].copy()

print(f"\nTotal GRBs: {len(results)}")
print(f"GRBs with both fits available: {len(plot_results)}")

valid_odr = (np.isfinite(plot_results["logL200_error"]) & np.isfinite(plot_results["alpha_error"]) & (plot_results["logL200_error"] > 0) & (plot_results["alpha_error"] > 0)) # only valid uncertainties used in ODR
odr_results = plot_results.loc[valid_odr].copy()

print(f"GRBs available for ODR fitting: {len(odr_results)}")

fig, ax = plt.subplots(figsize=(10, 6))

for swiftID, result in plot_results.iterrows(): # Plot error bars first, behind the coloured points
    xerr = (abs(result["logL200_error"]) if np.isfinite(result["logL200_error"]) else None)
    yerr = (abs(result["alpha_error"]) if np.isfinite(result["alpha_error"]) else None)
    
    ax.errorbar(result["logL200"], result["alpha"], xerr=xerr, yerr=yerr, fmt="none", ecolor="gray", alpha=0.8, capsize=0, zorder=1)

known_redshift = np.isfinite(plot_results["redshift"]) # Get redshift

if include_redshift == True:
    if known_redshift.any(): 
        z_values = plot_results.loc[known_redshift, "redshift"]
        z_min = z_values.min()
        z_max = z_values.max()

        scatter = ax.scatter(plot_results.loc[known_redshift, "logL200"], # Create colour plot for redshifts of the GRBs
                            plot_results.loc[known_redshift, "alpha"],
                            c=z_values, cmap="RdYlGn", vmin=z_min, vmax=z_max, s=22, edgecolors="black", linewidths=0.3, zorder=3)

        fig.colorbar(scatter, ax=ax, label="Redshift") # Label colour bar

def linearFitting():
    '''Create an unweighted fitting'''

    fit_type = 'linear regression'
    x = plot_results["logL200"].to_numpy()
    y = plot_results["alpha"].to_numpy()

    slope, intercept = np.polyfit(x, y, 1) # Linear regression using numpy polyfit

    y_fit = slope * x + intercept # Calculate the predicted values
    residuals = y - y_fit # Find residuals

    rms = np.sqrt(np.mean(residuals**2)) # Calculate RMS deviation around the regression (one sigma)

    x_line = np.linspace(x.min(), x.max(), 200) # Generate equidistsnt points for the regression line to be drawn onto a plot 
    y_line = slope * x_line + intercept

    ax.plot(x_line, y_line, color="gray", linewidth=1.5, label="Linear regression") # Plot best fit line
    ax.plot(x_line, y_line + 2*rms, color="gray", linestyle="--", linewidth=1, label=r"$Linear \pm 2\sigma$ RMS") # Plot the parallel 2 sigma RMS upper bound
    ax.plot(x_line, y_line - 2*rms, color="gray", linestyle="--", linewidth=1) # Plot the lower bound

    ax.legend()

    print(f"{len(x)} GRBs Plotted")
    print(f"y = {slope:.4f} x + {intercept:.4f}")
    print(f"2 sigma RMS scatter: {2*rms:.4f}")

    return fit_type

def linearModel(x, beta):
    '''Define linear model for odr'''
    return beta[0] * x + beta[1]
    
def ODRFitting():
    '''Create a fitting using the ODR module'''

    fit_type = "ODR"

    x = odr_results["logL200"].to_numpy()
    y = odr_results["alpha"].to_numpy()

    xerr = odr_results["logL200_error"].to_numpy()
    yerr = odr_results["alpha_error"].to_numpy()

    odr_result = odrpack.odr_fit(linearModel, x, y, beta0=np.array([0.1, -2.0]), weight_x=1 / xerr**2, weight_y=1 / yerr**2) # Perform the ODR fitting using 0.1 and -2 as the initial estimates (based off previous fitting)
    
    slope, intercept = odr_result.beta # Get values
    slope_error, intercept_error = odr_result.sd_beta # Get errors

    print(f"alpha = ({slope:.4f} ± {slope_error:.4f}) logL + ({intercept:.4f} ± {intercept_error:.4f})")

    x_line = np.linspace(x.min(), x.max(), 200) # Generate regression line
    y_line = linearModel(x_line, odr_result.beta)

    y_fit = linearModel(x, odr_result.beta) # Calculate residuals and RMS scatter
    residuals = y - y_fit
    
    rms = np.sqrt(np.mean(residuals**2))

    ax.plot(x_line, y_line, color="red", linewidth=1.5, label=f"alpha = ({slope:.4f} ± {slope_error:.4f}) logL + ({intercept:.4f} ± {intercept_error:.4f})") # Plot regression line
    ax.plot(x_line, y_line + 2*rms, color="red", linestyle="--", linewidth=1, label=r"$ODR \pm 2\sigma$ RMS") # Plot the RMS deviations
    ax.plot(x_line, y_line - 2*rms, color="red", linestyle="--", linewidth=1)

    print(f"{len(x)} GRBs fitted")
    print(f"2 sigma RMS scatter: {2*rms:.4f}")

    return fit_type

def bootstrapODR(n_bootstrap=10000):
    '''Bootstrap the ODR regression to estimate slope uncertainty'''

    x = odr_results["logL200"].to_numpy()
    y = odr_results["alpha"].to_numpy()
    xerr = np.abs(odr_results["logL200_error"].to_numpy())
    yerr = np.abs(odr_results["alpha_error"].to_numpy())

    rng = np.random.default_rng(67) # Pick random using seed

    slopes = [] # Store the slopes from the iterations of bootstrapping
    intercepts = [] # Find intercepts 

    for i in range(n_bootstrap): # Bootstrap iterations loop

        indices = rng.integers(0, len(x), size=len(x)) # Randomly select GRBs, allowing repeats

        x_sample = x[indices]
        y_sample = y[indices]
        xerr_sample = xerr[indices]
        yerr_sample = yerr[indices]

        try:
            bootstrap_result = odrpack.odr_fit(linearModel, x_sample, y_sample,  beta0=np.array([0.1, -2.0]), weight_x=1 / xerr_sample**2, weight_y=1 / yerr_sample**2)

            if bootstrap_result.success:
                slopes.append(bootstrap_result.beta[0])
                intercepts.append(bootstrap_result.beta[1])

        except Exception:
            continue

    slopes = np.array(slopes)
    intercepts = np.array(intercepts)

    slope_lower, slope_upper = np.percentile(slopes, [2.5, 97.5]) # Calculate 95% confidence intervals
    intercept_lower, intercept_upper = np.percentile(intercepts, [2.5, 97.5])

    print(f"\nBootstrap results ({len(slopes)} successful fits)")
    print(f"Slope 95% CI: {slope_lower:.4f} to {slope_upper:.4f}")
    print(f"Intercept 95% CI: {intercept_lower:.4f} to {intercept_upper:.4f}")

    x_line = np.linspace(x.min(), x.max(), 200) # Generate bootstrap regression lines

    bootstrap_lines = np.array([slope * x_line + intercept for slope, intercept in zip(slopes, intercepts)])

    lower_line = np.percentile(bootstrap_lines, 2.5, axis=0)
    upper_line = np.percentile(bootstrap_lines, 97.5, axis=0)

    ax.fill_between(x_line, lower_line, upper_line, color="red", alpha=0.15, label="Bootstrap 95% confidence interval") # Plot confidence interval

    return slopes, intercepts

def spearmanTest(x, y):
    '''Perform a spearman test on the plot data'''

    rho, p_value = spearmanr(x, y) # Perform Spearman's rank correlation

    return f"Spearmans rank correlation: {rho:.4f}, P value: {p_value:.4e}"

#fit_type = linearFitting()
fit_type = ODRFitting()
slopes, intercepts = bootstrapODR()

x = plot_results["logL200"] # Select the logL200 as x
y = plot_results["alpha"] # Select the decay index as y

print(spearmanTest(x, y))

ax.set_xlabel(r"$\log_{10}(L_{\mathrm{X,200}})$ (erg s$^{-1}$)")
ax.set_ylabel(r"$\alpha_{\mathrm{X,>200s}}$")
ax.set_title(f"GRB X-ray luminosity decay correlation for {len(plot_results)} GRBs")
ax.grid(True, which="both", alpha=0.2)

ax.legend()
fig.tight_layout()

plt.savefig(f"other_plots/non-steep-decay alpha luminosity with both fittings with redshifts.png", dpi=300, bbox_inches="tight")
plt.show()

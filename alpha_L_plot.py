import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
import odrpack
from scipy.stats import spearmanr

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

def linear_fitting():
    '''Create an unweighted fitting'''

    fit_type = 'linear regression'
    x = results["logL200"].to_numpy()
    y = results["alpha"].to_numpy()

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

def linear_model(x, beta):
    '''Define linear model for odr'''
    return beta[0] * x + beta[1]
    
def ODR_fitting():
    '''Create a fitting using the ODR module'''

    fit_type = "ODR"

    x = results["logL200"].to_numpy()
    y = results["alpha"].to_numpy()

    xerr = results["logL200_error"].to_numpy()
    yerr = results["alpha_error"].to_numpy()

    odr_result = odrpack.odr_fit(linear_model, x, y, beta0=np.array([0.1, -2.0]), weight_x=1 / xerr**2, weight_y=1 / yerr**2) # Perform the ODR fitting using 0.1 and -2 as the initial estimates (based off previous fitting)
    slope, intercept = odr_result.beta # Get values
    slope_error, intercept_error = odr_result.sd_beta # Get errors

    print(f"alpha = ({slope:.4f} ± {slope_error:.4f}) logL + ({intercept:.4f} ± {intercept_error:.4f})")

    x_line = np.linspace(x.min(), x.max(), 200) # Generate regression line
    y_line = linear_model(x_line, odr_result.beta)

    y_fit = linear_model(x, odr_result.beta) # Calculate residuals and RMS scatter
    residuals = y - y_fit
    
    rms = np.sqrt(np.mean(residuals**2))

    ax.plot(x_line, y_line, color="red", linewidth=1.5, label=f"alpha = ({slope:.4f} ± {slope_error:.4f}) logL + ({intercept:.4f} ± {intercept_error:.4f})") # Plot regression line
    ax.plot(x_line, y_line + 2*rms, color="red", linestyle="--", linewidth=1, label=r"$ODR \pm 2\sigma$ RMS") # Plot the RMS deviations
    ax.plot(x_line, y_line - 2*rms, color="red", linestyle="--", linewidth=1)

    print(f"{len(x)} GRBs fitted")
    print(f"2 sigma RMS scatter: {2*rms:.4f}")

    return fit_type

def bootstrap_ODR(n_bootstrap=10000):
    '''Bootstrap the ODR regression to estimate slope uncertainty'''

    x = results["logL200"].to_numpy()
    y = results["alpha"].to_numpy()
    xerr = np.abs(results["logL200_error"].to_numpy())
    yerr = np.abs(results["alpha_error"].to_numpy())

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
            bootstrap_result = odrpack.odr_fit(linear_model, x_sample, y_sample,  beta0=np.array([0.1, -2.0]), weight_x=1 / xerr_sample**2, weight_y=1 / yerr_sample**2)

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

def spearman_test(x, y):
    '''Perform a spearman test on the plot data'''

    rho, p_value = spearmanr(x, y) # Perform Spearman's rank correlation

    return f"Spearmans rank correlation: {rho:.4f}, P value: {p_value:.4e}"

#fit_type = linear_fitting()
fit_type = ODR_fitting()
slopes, intercepts = bootstrap_ODR()

x = results["logL200"] # Select the logL200 as x
y = results["alpha"] # Select the decay index as y

print(spearman_test(x, y))


ax.set_xlabel(r"$\log_{10}(L_{\mathrm{X,200}})$ (erg s$^{-1}$)")
ax.set_ylabel(r"$\alpha_{\mathrm{X,>200s}}$")
ax.set_title(f"GRB X-ray luminosity decay correlation for {len(results)} non-steep decay GRBs")
ax.grid(True, which="both", alpha=0.2)

ax.legend()
fig.tight_layout()


plt.savefig(f"other_plots/non-steep-decay alpha luminosity with both fittings.png", dpi=300, bbox_inches="tight")
plt.show()

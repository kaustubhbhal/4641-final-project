import matplotlib.pyplot as plt
import numpy as np

def plot_results(yreal, ypred, save_name="linear_results.png"):
    # calculate errors from predicted vs train
    errors = yreal - ypred
    # get the min and max for linear line
    min_val = min(yreal.min(), ypred.min())
    max_val = max(yreal.max(), ypred.max())

    figure, (axis1, axis2) = plt.subplots(figsize=(14, 6), ncols=2)

    # alpha makes the dots more transparent for ease of viewing
    axis1.scatter(ypred, yreal, alpha=0.5)
    # set up the axes with the linear line
    axis1.plot([min_val, max_val], [min_val, max_val], color="purple", linestyle="--", linewidth=2)
    axis1.set(
        title="Predicted vs. Actual DFW %",
        xlabel="Predicted DFW %",
        ylabel="Actual DFW %"
    )
    axis1.grid(True, linestyle=":", alpha=0.5)

    axis2.hist(errors, bins=50, alpha=0.5)
    axis2.axvline(0, color="purple", linestyle="--", linewidth=2)
    axis2.set(
        title="Distribution of Errors",
        xlabel="Error (Actual - Predicted)",
        ylabel="Frequency"
    )

    figure.savefig(save_name)
    plt.show()
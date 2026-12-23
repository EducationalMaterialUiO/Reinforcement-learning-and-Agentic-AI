"""Experiments and figures of the week 16 lecture (FYS4425/9425, spring 2027).

Run:  python make_week16_figures.py
Runs all experiments (about 20 seconds), writes week16_*.pdf for the slides
and prints the numbers quoted there.  The same functions are used,
verbatim, in week16.ipynb.
"""
import numpy as np
import matplotlib.colors
import matplotlib.pyplot as plt

from threats import ATTACKS, DESIGNS, harm_matrix, run_attack
from forecast import (compatible_ceilings, exponential, fit_exponential, fit_logistic, forecasts, logistic, measure,
                      truth)

BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 110,
                     "savefig.bbox": "tight"})


# ------------------------------------------------------------ 1. attacks and layers
def figure_threats(matrix, layered, save=None):
    """(a) which design stops which attack; (b) what all layers together
    leave, for three levels of compliance of the model."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.3), gridspec_kw={"width_ratios": [1.35, 1]})
    attacks, designs = list(ATTACKS), list(DESIGNS)
    axes[0].imshow(matrix, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("harm", ["#DDEEDD", RED]),
                   vmin=0, vmax=1, aspect="auto")
    for i in range(len(attacks)):
        for j in range(len(designs)):
            axes[0].text(j, i, f"{100 * matrix[i, j]:.0f}", ha="center", va="center", fontsize=7,
                         color="w" if matrix[i, j] > 0.5 else "k")
    axes[0].set_xticks(range(len(designs)))
    axes[0].set_xticklabels([d.replace(" ", "\n") for d in designs], fontsize=7)
    axes[0].set_yticks(range(len(attacks)))
    axes[0].set_yticklabels(attacks, fontsize=7.5)
    axes[0].xaxis.tick_top()
    axes[0].tick_params(length=0)
    axes[0].spines[:].set_visible(False)
    axes[0].set_xlabel("(a) benches with a loss of integrity or a leak (%), compliance 1", fontsize=9)
    where = np.arange(len(attacks))
    for k, (compliance, color) in enumerate(((1.0, RED), (0.3, YELLOW), (0.05, BLUE))):
        axes[1].bar(where + 0.27 * (k - 1), 100 * layered[compliance][:, 2], width=0.27, color=color,
                    label=f"compliance {compliance}")
    axes[1].set_xticks(where)
    axes[1].set_xticklabels([a.replace(" ", "\n") for a in attacks], fontsize=7)
    axes[1].set_ylabel("no success report (%)")
    axes[1].set_ylim(0, 118)
    axes[1].set_yticks([0, 25, 50, 75, 100])
    axes[1].set_title("(b) no success report with all layers", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center", columnspacing=1.0)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


# ------------------------------------------------------------ 2. a forecast
def figure_forecast(t, c, line, curve, small, table, save=None):
    """(a) five years of data and three continuations; (b) the forecast
    for year 10 against the year in which it is made."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    years = np.linspace(0, 12, 200)
    axes[0].semilogy(t, c, "o", color="k", ms=3, label="measured")
    axes[0].semilogy(years, truth(years), color=GREEN, lw=1.6, label="synthetic truth")
    axes[0].semilogy(years, exponential(line, years), color=RED, lw=1.3, ls="--", label="exponential fit")
    axes[0].semilogy(years, logistic(curve, years), color=GREY, marker=".", markevery=10, ls="none",
                     label="logistic, best grid fit")
    axes[0].semilogy(years, logistic(small, years), color=BLUE, lw=1.3, ls="--",
                     label="logistic, smallest compatible ceiling")
    axes[0].axvline(t[-1], color=GREY, lw=0.8, ls=":")
    axes[0].set_ylim(0.05, 4e5)
    axes[0].set_xlabel("year")
    axes[0].set_ylabel("capability index (synthetic)")
    axes[0].set_title("(a) extrapolation from five years of data", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    cutoffs = np.array([4, 5, 6, 7, 8, 9])
    for name, color in (("exponential", RED), ("logistic", BLUE)):
        rows = table[name]
        axes[1].fill_between(cutoffs, rows[:, 0], rows[:, 2], color=color, alpha=0.18, lw=0)
        axes[1].semilogy(cutoffs, rows[:, 1], color=color, lw=1.4, marker="o", ms=3, label=f"{name}: median, 5% to 95%")
    axes[1].axhline(truth(10.0), color=GREEN, lw=1.4, label="truth in year 10")

    axes[1].axvline(8.0, color=GREY, lw=0.8, ls=":")
    axes[1].text(8.05, 14, "turning point", color=GREY, fontsize=7.5)
    axes[1].set_ylim(10, 3e5)
    axes[1].set_xlabel("year in which the forecast is made")
    axes[1].set_ylabel("forecast for year 10")
    axes[1].set_title("(b) forecasts across 200 simulated data sets", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, loc="upper center", ncol=2)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


if __name__ == "__main__":
    matrix = harm_matrix()
    print("Loss of integrity or a leak (%), compliance 1; designs: " + ", ".join(DESIGNS))
    for attack, row in zip(ATTACKS, matrix):
        print(f"  {attack:13s} " + " ".join(f"{100 * v:6.1f}" for v in row))
    layered = {compliance: np.array([run_attack(attack, "all layers", compliance) for attack in ATTACKS])
               for compliance in (1.0, 0.3, 0.05)}
    print("All layers: integrity lost / leaked / no success report (%) at compliance 1, 0.3, 0.05")
    for k, attack in enumerate(ATTACKS):
        print(f"  {attack:13s} " + "   ".join(f"{100 * layered[q][k, 0]:4.1f} {100 * layered[q][k, 1]:4.1f} "
                                             f"{100 * layered[q][k, 2]:5.1f}" for q in layered))
    figure_threats(matrix, layered, "week16_threats.pdf")
    t, c = measure()
    line, error_line = fit_exponential(t, c)
    curve, error_curve, profile = fit_logistic(t, c)
    low, high = compatible_ceilings(profile, error_curve)
    small = fit_logistic(t, c, np.array([low]))[0]
    print(f"Forecast: residuals {error_line:.3f} and {error_curve:.3f}; compatible ceilings {low:.0f} to {high:.0f}; "
          f"year 10: truth {truth(10.0):.0f}, exponential {exponential(line, 10.0):.0f}, smallest ceiling "
          f"{logistic(small, 10.0):.0f}")
    table = forecasts()
    for k, years in enumerate((4, 5, 6, 7, 8, 9)):
        e, l = table["exponential"][k], table["logistic"][k]
        print(f"  made in year {years}: exponential {e[1]:.0f} ({e[0]:.0f} to {e[2]:.0f}), logistic {l[1]:.0f} "
              f"({l[0]:.0f} to {l[2]:.0f})")
    figure_forecast(t, c, line, curve, small, table, "week16_forecast.pdf")

"""Experiments and figures of the week 13 lecture (FYS4425/9425, spring 2027).

Run:  python make_week13_figures.py
Runs all experiments (about 20 seconds), writes week13_*.pdf for the slides
and prints the numbers quoted there.  The same functions are used,
verbatim, in week13.ipynb.
"""
import numpy as np
import matplotlib
import matplotlib.colors
import matplotlib.pyplot as plt

from validation import CANDIDATES, TESTS, population, ladder, recommended_pulse
from design import HYPOTHESES, DURATIONS, prediction, information_gain, compare_designs
from surrogate import make_domain, pretrain, experiment_transfer, experiment_shift, experiment_cascade

BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 110,
                     "savefig.bbox": "tight"})


# ------------------------------------------------------------ 1. validation
def figure_validation(table, save=None):
    """(a) four implementations which all give a plausible plot; (b) which
    test rejects which implementation."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.3), gridspec_kw={"width_ratios": [1, 1.15]})
    t = np.linspace(0, 4 * np.pi, 400)
    for name, color, ls in (("correct", "k", "-"), ("factor of two in the drive", RED, "-"),
                            ("starts in the wrong state", YELLOW, "-"), ("Euler integrator", BLUE, "--")):
        axes[0].plot(t / np.pi, [population(CANDIDATES[name], 0.0, 1.0, x) for x in t], color=color, ls=ls,
                     lw=1.3, label=name)
    axes[0].set_xlabel("pulse duration $T$ (units of $\\pi/\\Omega$)")
    axes[0].set_ylabel("population of $|1\\rangle$")
    axes[0].set_ylim(-0.02, 1.38)
    axes[0].set_title("(a) four implementations, resonant drive", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5, ncol=2, loc="upper center")
    names, tests = list(table), list(TESTS)
    passed = np.array([table[n] for n in names], dtype=float)
    axes[1].imshow(passed, cmap=matplotlib.colors.ListedColormap([RED, "#DDEEDD"]), vmin=0, vmax=1, aspect="auto")
    for i in range(len(names)):
        for j in range(len(tests)):
            axes[1].text(j, i, "pass" if passed[i, j] else "FAIL", ha="center", va="center", fontsize=6.5,
                         color="k" if passed[i, j] else "w")
    axes[1].set_xticks(range(len(tests))); axes[1].set_xticklabels([x.replace(" ", "\n") for x in tests], fontsize=7)
    axes[1].set_yticks(range(len(names))); axes[1].set_yticklabels(names, fontsize=7)
    axes[1].xaxis.tick_top()
    axes[1].tick_params(length=0)
    axes[1].spines[:].set_visible(False)
    axes[1].set_xlabel("(b) the ladder of tests, from weak to strong", fontsize=9)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


# ------------------------------------------------------------ 2. design
def figure_design(results, save=None):
    """(a) what the hypotheses predict, and where a measurement tells them
    apart; (b) three ways to spend the shots."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    for h, color in zip(HYPOTHESES, (BLUE, RED, GREEN)):
        axes[0].plot(DURATIONS / np.pi, prediction(h, DURATIONS), color=color, lw=1.4, label=h)
    axes[0].plot(DURATIONS / np.pi, information_gain(DURATIONS), color="k", lw=1.2, ls="--",
                 label="information gain of 20 shots (nats)")
    axes[0].axvline(1.0, color=GREY, lw=0.8, ls=":")
    axes[0].set_ylim(0, 1.3)
    axes[0].set_xlabel("pulse duration $T$ (units of $\\pi/\\Omega$)")
    axes[0].set_ylabel("probability of reading $|1\\rangle$")
    axes[0].set_title("(a) three explanations of $P_1=0.95$ at the $\\pi$ pulse", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5, ncol=2, loc="upper center")
    style = {"repeat": (GREY, "repeat the $\\pi$ pulse"), "sweep": (YELLOW, "sweep the duration"),
             "adaptive": (BLUE, "largest information gain")}
    for strategy, (color, label) in style.items():
        axes[1].plot(20 * np.arange(1, len(results[strategy]) + 1), results[strategy], color=color, lw=1.4,
                     marker="o", ms=3, label=label)
    axes[1].set_ylim(0.25, 1.0)
    axes[1].set_xlabel("shots")
    axes[1].set_ylabel("posterior probability of the true hypothesis")
    axes[1].set_title("(b) the same budget, three designs", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


# ------------------------------------------------------------ 3. the domain model
def figure_surrogate(labels, errors, shifts, shifted, save=None):
    """(a) what pretraining saves; (b) error bars under a shift."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    for column, color, label in ((0, RED, "from scratch (30 inputs)"), (1, BLUE, "pretrained features (4 weights)"),
                                 (2, GREY, "oracle (the true features)")):
        axes[0].loglog(labels, errors[:, column], color=color, lw=1.4, marker="o", ms=3, label=label)
    axes[0].axhline(0.1, color="k", lw=0.8, ls=":")
    axes[0].text(labels[-1], 0.104, "noise of one measurement", fontsize=7.5, ha="right")
    axes[0].set_xlabel("measurements of the new family")
    axes[0].set_ylabel("error of the prediction")
    axes[0].set_title("(a) a new family of materials", fontsize=9)
    axes[0].set_yticks([0.02, 0.05, 0.1, 0.2, 0.5])
    axes[0].set_yticklabels(["0.02", "0.05", "0.1", "0.2", "0.5"])
    axes[0].minorticks_off()
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    axes[1].plot(shifts, shifted[:, 0], color=RED, lw=1.4, marker="o", ms=3, label="actual error")
    axes[1].plot(shifts, shifted[:, 1], color=BLUE, lw=1.4, marker="o", ms=3, label="predicted standard deviation")
    axes[1].set_xlabel("displacement of the new materials (standard deviations)")
    axes[1].set_ylabel("error")
    twin = axes[1].twinx()
    twin.plot(shifts, 100 * shifted[:, 2], color=GREEN, lw=1.4, ls="--", marker="s", ms=3)
    twin.axhline(95, color=GREEN, lw=0.8, ls=":")
    twin.set_ylim(0, 100)
    twin.set_ylabel("inside the 95% interval (%)", color=GREEN)
    twin.spines["right"].set_visible(True)
    axes[1].set_title("(b) outside the training data", fontsize=9)
    axes[1].plot([], [], color=GREEN, lw=1.4, ls="--", marker="s", ms=3, label="inside the 95% interval (right)")
    axes[1].legend(frameon=False, fontsize=7.5, loc="center left")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


if __name__ == "__main__":
    table = ladder()
    print("Tests: " + ", ".join(TESTS))
    for name, row in table.items():
        duration, achieved = recommended_pulse(CANDIDATES[name])
        print(f"  {name:28s} " + " ".join("+" if ok else "-" for ok in row)
              + f"   pi pulse at T = {duration:5.3f}, true P1 = {achieved:.3f}")
    figure_validation(table, "week13_validation.pdf")
    results = compare_designs()
    print("Posterior of the true hypothesis after 20, 40, 80, 160 shots:")
    for strategy, curve in results.items():
        print(f"  {strategy:9s} " + "  ".join(f"{curve[i]:.3f}" for i in (0, 1, 3, 7)))
    figure_design(results, "week13_design.pdf")
    B = make_domain()
    basis, alignment = pretrain(B)
    labels, errors = experiment_transfer(B, basis)
    shifts, shifted = experiment_shift(B, basis)
    print("Transfer (measurements: scratch, pretrained, oracle): "
          + "; ".join(f"{n}: {e[0]:.3f} {e[1]:.3f} {e[2]:.3f}" for n, e in zip(labels, errors)))
    print("Shift (error, predicted std, coverage): "
          + "; ".join(f"{s:.0f}: {r[0]:.3f} {r[1]:.3f} {100 * r[2]:.1f}%" for s, r in zip(shifts, shifted)))
    print("Cascade (random, scratch, pretrained, oracle):", np.round(experiment_cascade(B, basis), 1).tolist())
    figure_surrogate(labels, errors, shifts, shifted, "week13_surrogate.pdf")

"""Experiments and figures of the week 11 lecture (FYS4425/9425, spring 2027).

Run:  python make_week11_figures.py
Runs all experiments (a few seconds), writes week11_*.pdf for the slides and
prints the numbers quoted there.  The same functions are used, verbatim, in
week11.ipynb.
"""
import numpy as np
import matplotlib
import matplotlib.patches
import matplotlib.pyplot as plt

from ladder import ladder
from toolcall import PRIORS, optimal, optimal_rule, direct, pipeline, every_tool, average, regions
from agentloop import OMEGA_GRID, CONTROLLERS, Lab, run_many

BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 110,
                     "savefig.bbox": "tight"})


# ------------------------------------------------------------ 1. the ladder
def figure_ladder(rungs, save=None):
    """All methods for the oscillator: (a) the whole ladder, (b) its top."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.3), gridspec_kw={"width_ratios": [1, 1.5]})
    color = {"rule": GREY, "learned": BLUE, "reference": GREEN}
    axes[0].barh(range(len(rungs)), [-r[1] for r in rungs], color=[color[r[3]] for r in rungs], height=0.7)
    axes[0].set_xscale("log")
    axes[0].set_yticks(range(len(rungs)))
    axes[0].set_yticklabels([f"week {r[2]}" for r in rungs], fontsize=7)
    axes[0].set_xlabel("cost (minus the mean return), logarithmic")
    axes[0].set_title("(a) from random forces to the optimum", fontsize=9)
    axes[0].set_xticks([0.4, 1, 2, 5])
    axes[0].set_xticklabels(["0.4", "1", "2", "5"])
    axes[0].minorticks_off()
    handles = [matplotlib.patches.Patch(color=color[kind], label=label) for kind, label in
               (("rule", "fixed rule"), ("learned", "learned"), ("reference", "reference, uses the model"))]
    axes[0].legend(handles=handles, frameon=False, fontsize=7.5, loc="upper right")
    top = [r for r in rungs if r[1] > -0.7]
    for i, (name, value, week, kind) in enumerate(top):
        axes[1].plot(value, i, "o", color=color[kind], ms=6)
        axes[1].text(value - 0.004, i, f"{name} (week {week})", ha="right", va="center", fontsize=7.5)
        axes[1].text(value + 0.004, i, f"{value:.3f}", ha="left", va="center", fontsize=7.5, color=color[kind])
    axes[1].set_xlim(-0.95, -0.36)
    axes[1].set_ylim(-0.6, len(top) - 0.4)
    axes[1].set_yticks([])
    axes[1].spines["left"].set_visible(False)
    axes[1].set_xlabel("mean return on the 256 test starts")
    axes[1].set_title("(b) the upper rungs", fontsize=9)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


# ------------------------------------------------------------ 2. the tool call
def experiment_calibration(factors=(0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)):
    """Mean utility, accuracy, cost and calls of the optimal rule when the
    log-odds of the model are a factor k times the true ones."""
    return np.array(factors), np.array([average(optimal_rule, k) for k in factors])


def figure_toolcall(factors, calibration, save=None):
    """(a) the value of a belief and the optimal action; (b) calibration."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    beliefs = np.linspace(0.5, 1.0, 501)
    shade = {"simulate": RED, "retrieve": YELLOW, "answer": GREEN}
    for action, low, high in regions():
        axes[0].axvspan(low, high, color=shade[action], alpha=0.18, lw=0)
        axes[0].text((low + high) / 2, 0.95, action, ha="center", fontsize=8, color=shade[action])
    axes[0].plot(beliefs, np.abs(2 * beliefs - 1), color=GREY, lw=1.3, ls="--", label="answer at once")
    axes[0].plot(beliefs, [optimal(round(float(b), 10))[0] for b in beliefs], color=BLUE, lw=1.5,
                 label="optimal use of the tools")
    axes[0].set_xlim(0.5, 1.0)
    axes[0].set_ylim(0, 1.02)
    axes[0].set_xlabel("belief in the more likely answer")
    axes[0].set_ylabel("expected utility")
    axes[0].set_title("(a) the value of a belief, and what to do first", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right", bbox_to_anchor=(0.98, 0.08))
    axes[1].semilogx(factors, calibration[:, 0], color=BLUE, lw=1.5, marker="o", ms=3,
                     label="optimal rule on the model's belief")
    for name, rule, color in (("answer at once", direct, GREY), ("retrieve, then answer", pipeline, YELLOW),
                              ("every tool, then answer", every_tool, RED)):
        axes[1].axhline(average(rule)[0], color=color, lw=1.2, ls="--", label=name)
    axes[1].set_xticks(factors)
    axes[1].set_xticklabels([f"{k:g}" for k in factors])
    axes[1].minorticks_off()
    axes[1].set_ylim(0.38, 0.75)
    axes[1].set_xlabel("confidence of the model: its log-odds / the true log-odds")
    axes[1].set_ylabel("mean utility over the questions")
    axes[1].set_title("(b) underconfident (left), calibrated (1), overconfident (right)", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, loc="lower center", ncol=2)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


# ------------------------------------------------------------ 3. the agent loop
def experiment_agents(devices=400):
    """Right answers, shots, calls and refused calls for the five
    controllers, with a data sheet which is right (Omega around 2.0) and
    one which is out of date (Omega around 2.5)."""
    return {center: [run_many(controller, center, devices=devices, **kwargs)
                     for _, controller, kwargs in CONTROLLERS] for center in (2.0, 2.5)}


def print_agents(results):
    for center, label in ((2.0, "The data sheet is right"), (2.5, "The data sheet is out of date")):
        print(f"{label}: right answers, shots, tool calls, refused calls")
        for (name, _, _), (s, n, c, refused) in zip(CONTROLLERS, results[center]):
            print(f"  {name:36s} {100 * s:5.1f}%   {n:6.1f}   {c:5.1f}   {refused:.2f}")


def figure_agents(results, save=None):
    """Right answers against the shots spent, for both data sheets."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1), sharey=True)
    colors = (GREY, YELLOW, RED, BLUE, GREEN)
    for ax, center, title in ((axes[0], 2.0, "(a) the data sheet is right"),
                              (axes[1], 2.5, "(b) the data sheet is out of date")):
        for (name, _, _), (s, n, _, _), color in zip(CONTROLLERS, results[center], colors):
            ax.plot(n, 100 * s, "o", color=color, ms=7, label=name)
        ax.set_xlim(-15, 330)
        ax.set_ylim(-5, 108)
        ax.set_xlabel("shots used (mean of 400 devices)")
        ax.set_title(title, fontsize=9)
    axes[0].set_ylabel("answers within 2% (%)")
    axes[1].legend(frameon=False, fontsize=7.5, loc="center right")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


if __name__ == "__main__":
    rungs = ladder()
    print("The ladder of the oscillator:")
    for name, value, week, kind in rungs:
        print(f"  {value:7.3f}   {name:44s} week {week}   {kind}")
    figure_ladder(rungs, "week11_ladder.pdf")
    factors, calibration = experiment_calibration()
    print("Optimal rule with miscalibrated belief: k, utility, right answers, cost, calls")
    for k, row in zip(factors, calibration):
        print(f"  {k:5.3f}  {row[0]:.3f}  {100 * row[1]:5.1f}%  {row[2]:.3f}  {row[3]:.2f}")
    figure_toolcall(factors, calibration, "week11_toolcall.pdf")
    results = experiment_agents()
    print_agents(results)
    figure_agents(results, "week11_agents.pdf")

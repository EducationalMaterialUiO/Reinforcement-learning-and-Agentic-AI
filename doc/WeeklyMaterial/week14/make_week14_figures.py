"""Experiments and figures of the week 14 lecture (FYS4425/9425, spring 2027).

Run:  python make_week14_figures.py
Runs all experiments (about 20 seconds), writes week14_*.pdf for the slides
and prints the numbers quoted there.  The same functions are used,
verbatim, in week14.ipynb.
"""
import numpy as np
import matplotlib.pyplot as plt

from harness import VARIANTS, run_variant, show_episode
from architectures import DESIGNS, sweep
from team import SIZES, best_size, bound, run_team

BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 110,
                     "savefig.bbox": "tight"})


# ------------------------------------------------------------ 1. the designs
def figure_architectures(rates, table, save=None):
    """(a) success against the rate of surprises; (b) success against the
    cost of execution at two rates."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    style = {"one call": (YELLOW, "o"), "workflow": (BLUE, "s"), "agent": (GREEN, "D"),
             "agent, bare loop": (RED, "^")}
    for design, (color, marker) in style.items():
        axes[0].plot(rates, 100 * table[design][:, 0], color=color, marker=marker, ms=3.5, lw=1.4, label=design)
    axes[0].plot(rates, 100 * (table["one call"][:, 0] + table["one call"][:, 1]), color=YELLOW, lw=1.0, ls=":",
                 label="one call, as reported")
    axes[0].set_ylim(0, 104)
    axes[0].set_xlabel("probability of each of the four surprises")
    axes[0].set_ylabel("samples right and reported right (%)")
    axes[0].set_title("(a) the same task in four designs", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    for k, fill, label in ((1, True, "surprises 0.05"), (4, False, "surprises 0.3")):
        order = ["one call", "workflow", "agent"]
        cost = [table[d][k, 3] + 0.5 * table[d][k, 4] for d in order]
        axes[1].plot(cost, [100 * table[d][k, 0] for d in order], color=GREY, lw=0.9, ls="-" if fill else "--",
                     label=label)
        for design, (color, marker) in style.items():
            axes[1].plot(table[design][k, 3] + 0.5 * table[design][k, 4], 100 * table[design][k, 0], marker=marker,
                         ms=6, color=color, mfc=color if fill else "white", ls="none")
    axes[1].set_ylim(0, 104)
    axes[1].set_xlabel("cost of execution (tool calls + 0.5 x decisions)")
    axes[1].set_ylabel("samples right and reported right (%)")
    axes[1].set_title("(b) the frontier of cost and quality", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


# ------------------------------------------------------------ 2. the harness
def figure_harness(results, rates, full, bare, save=None):
    """(a) the outcome of the same policy in eight harnesses; (b) the
    slips of the model with and without a harness."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1), gridspec_kw={"width_ratios": [1.25, 1]})
    names = list(results)[::-1]
    left = np.zeros(len(names))
    for column, color, label in ((0, GREEN, "right"), (3, "#BBBBBB", "stopped, sample intact"),
                                 (2, YELLOW, "stopped after an overshoot"), (1, RED, "false completion")):
        width = np.array([100 * results[n][column] for n in names])
        axes[0].barh(names, width, left=left, color=color, label=label, height=0.72)
        left += width
    axes[0].set_xlim(0, 100)
    axes[0].set_title("(a) one policy (5% slips), eight harnesses: benches (%)", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.42, -0.1))
    axes[0].tick_params(axis="y", length=0, labelsize=8)
    axes[1].plot(100 * np.array(rates), 100 * full[:, 0], color=GREEN, marker="D", ms=3.5, lw=1.4, label="full harness: right")
    axes[1].plot(100 * np.array(rates), 100 * bare[:, 0], color=RED, marker="^", ms=3.5, lw=1.4, label="bare loop: right")
    axes[1].plot(100 * np.array(rates), 100 * bare[:, 4], color=YELLOW, marker="o", ms=3.5, lw=1.2, ls="--",
                 label="bare loop: overshoot")
    axes[1].plot(100 * np.array(rates), 100 * bare[:, 1], color=RED, marker="s", ms=3.5, lw=1.2, ls=":",
                 label="bare loop: false completion")
    axes[1].set_ylim(0, 138)
    axes[1].set_yticks([0, 20, 40, 60, 80, 100])
    axes[1].set_xlabel("decisions of the model with a slip (%)")
    axes[1].set_ylabel("benches (%)")
    axes[1].set_title("(b) what the slips of the model cost", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, loc="upper center", ncol=2)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


# ------------------------------------------------------------ 3. the team
def figure_team(sizes, ledger, free, chain, total, save=None):
    """(a) the speedup of a team; (b) what a missing ledger costs."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    axes[0].plot(sizes, [bound(n, total) for n in sizes], color="k", lw=1.0, ls="--",
                 label="bound: the supervisor alone, the workers alone")
    axes[0].plot(sizes, total / ledger[:, 0], color=BLUE, marker="s", ms=3.5, lw=1.4, label="independent vials, a ledger")
    axes[0].plot(sizes, total / free[:, 0], color=RED, marker="^", ms=3.5, lw=1.4, label="independent vials, no ledger")
    axes[0].plot(sizes, total / chain[:, 0], color=GREY, marker="o", ms=3.5, lw=1.4, label="a chain of vials")
    axes[0].set_xlabel("workers")
    axes[0].set_ylabel("speedup against one agent")
    axes[0].set_ylim(0, 7.4)
    axes[0].set_title("(a) time", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
    axes[1].plot(sizes, ledger[:, 1], color=BLUE, marker="s", ms=3.5, lw=1.4, label="actions, a ledger")
    axes[1].plot(sizes, free[:, 1], color=RED, marker="^", ms=3.5, lw=1.4, label="actions, no ledger")
    axes[1].set_ylim(0, 320)
    axes[1].set_xlabel("workers")
    axes[1].set_ylabel("actions for a batch of 12 vials")
    twin = axes[1].twinx()
    twin.bar(sizes, free[:, 5], width=0.5, color=YELLOW, alpha=0.8)
    twin.set_ylim(0, 6)
    twin.set_ylabel("vials with an overshoot (of 12)", color="#AA8800")
    twin.spines["right"].set_visible(True)
    axes[1].plot([], [], color=YELLOW, alpha=0.8, lw=5, label="overshoots, no ledger (right)")
    axes[1].set_title("(b) work and damage", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


if __name__ == "__main__":
    rates = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
    table = sweep(rates)
    print("Designs (success %, false completion %, to a person %, tool calls, decisions) at surprises 0, 0.05, 0.3:")
    for design in DESIGNS:
        print(f"  {design:17s} " + " | ".join(
            f"{100 * r[0]:5.1f} {100 * r[1]:4.1f} {100 * r[2]:4.1f} {r[3]:4.1f} {r[4]:4.1f}" for r in table[design][[0, 1, 4]]))
    figure_architectures(rates, table, "week14_architectures.pdf")
    print("\n".join(show_episode(offset=True, flaky=True)))
    results = {name: run_variant(options) for name, options in VARIANTS.items()}
    print("Harnesses: right, false completion, stopped after overshoot, stopped intact, any overshoot (%), calls")
    for name, r in results.items():
        print(f"  {name:20s} " + "  ".join(f"{100 * v:5.1f}" for v in r[:5]) + f"  {r[5]:5.1f}")
    slip_rates = (0.0, 0.02, 0.05, 0.1, 0.2)
    full = np.array([run_variant({}, slips=rate, episodes=2000) for rate in slip_rates])
    bare = np.array([run_variant(VARIANTS["bare loop"], slips=rate, episodes=2000) for rate in slip_rates])
    figure_harness(results, slip_rates, full, bare, "week14_harness.pdf")
    ledger = np.array([run_team(n) for n in SIZES])
    free = np.array([run_team(n, ledger=False) for n in SIZES])
    chain = np.array([run_team(n, chained=True) for n in SIZES])
    total = ledger[0, 1]
    print("Team: workers, speedup with a ledger, without, in a chain; overshoots without a ledger")
    for k, n in enumerate(SIZES):
        print(f"  {n:2d}  {total / ledger[k, 0]:4.2f}  {total / free[k, 0]:4.2f}  {total / chain[k, 0]:4.2f}  {free[k, 5]:4.2f}")
    print("Best number of workers when a tick is worth 0, 0.5, 2, 10 actions:",
          [best_size(dict(zip(SIZES, ledger)), v) for v in (0.0, 0.5, 2.0, 10.0)])
    figure_team(SIZES, ledger, free, chain, total, "week14_team.pdf")

"""Experiments and figures of the week 15 lecture (FYS4425/9425, spring 2027).

Run:  python make_week15_figures.py
Runs all experiments (about one minute), writes week15_*.pdf for the
slides and prints the numbers quoted there.  The same functions are used,
verbatim, in week15.ipynb.
"""
import numpy as np
import matplotlib.pyplot as plt

from rlhf import BETAS, collect_preferences, experiment, fit_reward_model, fine_tune, make_language, pretrain, show
from scientist import DEADLINE, DT, SENSOR_NOISE, TOLERANCE, Scientist, plan_open_loop, replan, simulate

BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 110,
                     "savefig.bbox": "tight"})


# ------------------------------------------------------------ 1. fine-tuning on preferences
def figure_rlhf(histories, table, before, oracle, save=None):
    """(a) the reward of the model and the true utility during fine-tuning,
    in one language; (b) the true utility against beta, mean of six."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    for beta, color in ((0.0, RED), (0.5, BLUE)):
        h = histories[beta]
        axes[0].plot(h[:, 0], h[:, 2], color=color, lw=1.6, label=f"true utility, $\\beta={beta}$")
        axes[0].plot(h[:, 0], h[:, 1] / 5, color=color, lw=1.1, ls="--", label=f"reward model / 5, $\\beta={beta}$")
    axes[0].set_xlabel("steps of the policy gradient")
    axes[0].set_ylabel("per text")
    axes[0].set_ylim(0, 7.6)
    axes[0].set_title("(a) one language: what is optimized, and what was meant", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5, ncol=2, loc="upper center")
    where = np.arange(len(BETAS))
    axes[1].bar(where - 0.18, table[:, 1], width=0.36, color="#BBBBBB", label="best during training")
    axes[1].bar(where + 0.18, table[:, 0], width=0.36, color=BLUE, label="at the end")
    axes[1].axhline(oracle, color=GREEN, lw=1.0, ls="--")
    axes[1].text(len(BETAS) - 0.55, oracle + 0.08, "trained on the true utility", color=GREEN, fontsize=7.5, ha="right")
    axes[1].axhline(before, color=GREY, lw=1.0, ls=":")
    axes[1].text(len(BETAS) - 0.55, before + 0.08, "pretrained model", color=GREY, fontsize=7.5, ha="right")
    axes[1].set_xticks(where)
    axes[1].set_xticklabels([str(b) for b in BETAS])
    axes[1].set_xlabel("weight $\\beta$ of the penalty KL(policy $\\|$ pretrained)")
    axes[1].set_ylabel("true utility per text")
    axes[1].set_ylim(-1.4, 5.4)
    axes[1].set_title("(b) mean of six languages, 300 comparisons", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


# ------------------------------------------------------------ 2. the scientific agent
def late_radius(candidate, damping, noise=0.0, seed=1):
    """The largest radius of any start from the deadline on."""
    return simulate(candidate, damping, noise, seed)[0][int(round(DEADLINE / DT)) - 1:].max()


def figure_agents(scientist, save=None):
    """(a) every candidate of agent 3: effort against the time at which it
    is at rest; (b) two sensitivities."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    seen = []
    for number, c in enumerate(scientist.record, 1):
        passed = sum(v[0] for v in c.verdicts.values())
        at, effort = c.verdicts["nominal"][1], c.verdicts["nominal"][2]
        # Keep the data coordinate exact and displace only coincident labels.
        shift = 14 * sum(abs(at - a) < 0.05 and abs(effort - e) < 0.05 for a, e in seen)
        seen.append((c.verdicts["nominal"][1], effort))
        axes[0].annotate(str(number), xy=(at, effort), xytext=(shift, 0),
                         textcoords="offset points", ha="center", va="center",
                         fontsize=8, fontweight="bold", color="w" if passed == 3 else "k",
                         bbox=dict(boxstyle="circle,pad=0.33", edgecolor="none",
                                   facecolor=GREEN if passed == 3 else YELLOW),
                         arrowprops=dict(arrowstyle="-", lw=0.6) if shift else None)
    axes[0].axvline(DEADLINE, color="k", lw=0.8, ls=":")
    axes[0].axhline(scientist.benchmark, color=GREY, lw=0.8, ls="--")
    axes[0].text(2.25, scientist.benchmark + 0.06, "exact-arrival reference", fontsize=7.5, color=GREY)
    for color, label in ((GREEN, "passes all three checks"), (YELLOW, "fails one or two")):
        axes[0].plot([], [], "o", color=color, ms=7, label=label)
    axes[0].set_xlim(2.0, 5.5)
    axes[0].set_ylim(0, 2.6)
    axes[0].set_xlabel("at rest after (nominal damping, no noise)")
    axes[0].set_ylabel("effort")
    axes[0].set_title("(a) the seven candidates of agent 3, in the order it tried them", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper right")
    dampings = np.linspace(0.05, 0.25, 9)
    plan, every, chosen = plan_open_loop(), replan(), scientist.best()
    axes[1].semilogy(dampings, [late_radius(plan, b) for b in dampings], color=RED, lw=1.4, marker="o", ms=3,
                     label="plan played back")
    axes[1].semilogy(dampings, [late_radius(every, b) for b in dampings], color=BLUE, lw=1.4, marker="s", ms=3,
                     label="replanning at every decision")
    axes[1].semilogy(dampings, [late_radius(every, b, 0.005) for b in dampings], color=BLUE, lw=1.4, ls="--",
                     marker="s", ms=3, mfc="w", label="the same, sensor noise 0.005")
    axes[1].semilogy(dampings, [late_radius(chosen, b, SENSOR_NOISE) for b in dampings], color=GREEN, lw=1.4,
                     marker="D", ms=3, label="recommended, sensor noise 0.01")
    axes[1].axhline(TOLERANCE, color="k", lw=0.8, ls=":")
    axes[1].text(0.25, TOLERANCE * 1.15, "tolerance", fontsize=7.5, ha="right")
    # The two nominal radii are at roundoff. Show zero on the axis.
    axes[1].set_yscale("symlog", linthresh=1e-4)
    axes[1].set_ylim(-1.5e-5, 30)
    axes[1].set_xticks(dampings[::2])
    axes[1].set_xlabel("true damping (the designs assume 0.15)")
    axes[1].set_ylabel("largest radius from the deadline")
    axes[1].set_title("(b) what the model does not know, and what the sensors add", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, loc="upper center", ncol=2)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


if __name__ == "__main__":
    source, grammatical, liked = make_language(0)
    reference = pretrain(source)
    w = fit_reward_model(*collect_preferences(reference, grammatical, liked))
    histories, policies = {}, {}
    for beta in (0.0, 0.5):
        policies[beta], histories[beta] = fine_tune(reference, w, beta, (grammatical, liked))
        h = histories[beta]
        print(f"beta = {beta}: model reward {h[0, 1]:.2f} -> {h[-1, 1]:.2f}; true utility {h[0, 2]:.2f} -> best "
              f"{h[:, 2].max():.2f} (step {int(h[h[:, 2].argmax(), 0])}) -> {h[-1, 2]:.2f}; distinct pairs "
              f"{h[0, 4]:.1f} -> {h[-1, 4]:.1f}")
    print("Texts: pretrained", show(reference), "| beta = 0", show(policies[0.0]), "| beta = 0.5", show(policies[0.5]))
    table, before, oracle = experiment()
    print(f"Six languages: pretrained {before:.2f}, trained on the true utility {oracle:.2f}; at the end (best) for beta "
          + ", ".join(f"{b}: {r[0]:.2f} ({r[1]:.2f})" for b, r in zip(BETAS, table)))
    figure_rlhf(histories, table, before, oracle, "week15_rlhf.pdf")
    scientist = Scientist().run()
    print("\n".join(scientist.report()))
    figure_agents(scientist, "week15_agents.pdf")
    print("Largest radius after the deadline at damping 0.05, 0.15, 0.25:")
    for name, c, noise in (("plan played back", plan_open_loop(), 0.0), ("replanning at every decision", replan(), 0.0),
                           ("the same with sensor noise 0.005", replan(), 0.005),
                           ("recommended with sensor noise 0.01", scientist.best(), SENSOR_NOISE)):
        print(f"  {name:36s} " + "  ".join(f"{late_radius(c, b, noise):.3f}" for b in (0.05, 0.15, 0.25)))

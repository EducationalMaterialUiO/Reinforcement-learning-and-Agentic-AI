"""Experiments and figures of the week 10 lecture (FYS4425/9425, spring 2027).

Run:  python make_week10_figures.py
Runs all experiments (about one minute), writes week10_*.pdf for the slides
and prints the numbers quoted there.  The same functions are used, verbatim,
in week10.ipynb.
"""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from rod import (X_ROD, DT, STEPS, U_MAX, TARGET, SENSORS, simulate, lqr_policy, fit_surrogate,
                 surrogate_policy, policy_search)
from sampling import (X_WELL, U, RELEVANT, WELLS, TRAJECTORIES, run_sampling, free_energy)
from offline import (dynamics, plan, policy_value, CLINICIAN, experiment_evaluation, experiment_offline)

BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 110,
                     "savefig.bbox": "tight"})


# ------------------------------------------------------------ 1. the rod
def experiment_rod(episodes=5, seed=0):
    """Episodes on the solver for the constant power, the reference, and
    the surrogate's feedback without and with the safety filter."""
    surrogate = fit_surrogate(episodes, seed)
    policies = {"hold": lambda t, y, u: 1.0, "reference": lqr_policy(),
                "surrogate": surrogate_policy(surrogate),
                "filter, margin 0": surrogate_policy(surrogate, True),
                "filter, margin 0.03": surrogate_policy(surrogate, True, 0.03)}
    runs = {}
    for name, policy in policies.items():
        cost, peak, history = simulate(policy, record=True)
        runs[name] = dict(cost=cost, peak=peak, power=np.array([h[1] for h in history]),
                          field=np.array([h[2] for h in history]))
    return surrogate, runs


def figure_rod(runs, save=None):
    """(a) the temperature along the rod; (b) the heater power."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    x = np.r_[0.0, X_ROD, 1.0]
    pad = lambda field: np.r_[0.0, field, 0.0]
    axes[0].plot(x, pad(TARGET), color=GREY, lw=3, alpha=0.4, label="target $u^*(x)$")
    for step, shade in ((9, 0.35), (29, 0.65), (99, 1.0)):
        axes[0].plot(x, pad(runs["hold"]["field"][step]), color=RED, lw=1.2, ls="--", alpha=shade)
        axes[0].plot(x, pad(runs["reference"]["field"][step]), color=BLUE, lw=1.4, alpha=shade)
    axes[0].plot([], [], color=RED, ls="--", label="constant power")
    axes[0].plot([], [], color=BLUE, label="optimal feedback")
    axes[0].plot(X_ROD[SENSORS], 0 * SENSORS - 0.04, "k^", ms=4, label="sensors")
    axes[0].set_xlabel("position $x$")
    axes[0].set_ylabel("temperature")
    axes[0].set_title("(a) the rod at $t=0.2$, $0.6$ and $2$ (darker: later)", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5)
    time = DT * np.arange(STEPS)
    for name, color, ls in (("hold", RED, "--"), ("reference", BLUE, "-"), ("filter, margin 0.03", GREEN, "-")):
        axes[1].step(time, runs[name]["power"], color=color, ls=ls, lw=1.3, where="post",
                     label={"hold": "constant power", "reference": "optimal feedback (true model)",
                            "filter, margin 0.03": "surrogate with safety filter"}[name])
    axes[1].set_xlim(0, 1.2)
    axes[1].set_xlabel("time")
    axes[1].set_ylabel("heater power $a_t$")
    axes[1].set_title("(b) full power first, then back to the holding power", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def experiment_search(surrogate, seeds=range(5)):
    """Model-free search for a feedback gain, without a constraint, with a
    penalty, and with the safety filter.  Per variant: cost and peak of the
    mean gain after every update [seed, update], unsafe training episodes."""
    out = {}
    for name, kwargs in (("no constraint", {}), ("penalty", dict(penalty=10.0)),
                         ("filter", dict(model=surrogate, margin=0.05))):
        runs = [policy_search(seed=s, **kwargs) for s in seeds]
        out[name] = (np.array([r[1] for r in runs]), np.array([r[2] for r in runs]))
    return out


def figure_safety(runs, search, save=None):
    """(a) the highest temperature in time; (b) search with the solver."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    time = DT * np.arange(1, STEPS + 1)
    for name, color, ls, label in (("reference", BLUE, "-", "optimal feedback, no limit"),
                                   ("filter, margin 0", YELLOW, "-", "safety filter, margin 0"),
                                   ("filter, margin 0.03", GREEN, "-", "safety filter, margin 0.03")):
        axes[0].plot(time, runs[name]["field"].max(axis=1), color=color, ls=ls, lw=1.4, label=label)
    axes[0].axhline(U_MAX, color="k", lw=0.8, ls=":")
    axes[0].text(1.98, U_MAX + 0.006, "limit", fontsize=7.5, ha="right")
    axes[0].set_xlim(0, 2)
    axes[0].set_ylim(0.6, 1.2)
    axes[0].set_xlabel("time")
    axes[0].set_ylabel("highest temperature in the rod")
    axes[0].set_title("(a) the limit, the filter, and its margin", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    episodes = 16 * np.arange(1, 41)
    for name, color, label in (("no constraint", BLUE, "no constraint"), ("penalty", RED, "penalty on the peak"),
                               ("filter", GREEN, "safety filter, margin 0.05")):
        curves, unsafe = search[name]
        axes[1].plot(episodes, curves[:, :, 0].mean(axis=0), color=color, lw=1.4,
                     label=f"{label}: {unsafe.mean():.0f} unsafe episodes")
    axes[1].axhline(runs["reference"]["cost"], color=GREY, lw=0.8, ls="--")
    axes[1].set_ylim(0.066, 0.09)
    axes[1].set_xlabel("episodes on the solver")
    axes[1].set_ylabel("cost of the current gain")
    axes[1].set_title("(b) model-free search for a feedback gain", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


# ------------------------------------------------------------ 2. adaptive sampling
def experiment_sampling(seeds=range(50)):
    """Wells found after every trajectory (mean over the seeds), and the
    counts of the first run, for the four rules."""
    found, first = {}, {}
    for method in ("continue", "random", "counts", "relevant"):
        runs = [run_sampling(method, seed) for seed in seeds]
        found[method] = np.mean([r[2] for r in runs], axis=0)
        first[method] = runs[0][0]
    return found, first


def figure_sampling(found, first, save=None):
    """(a) the free energy and two estimates of it; (b) wells found."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    counts = first["counts"]
    visits = counts.sum(axis=1)
    shift = lambda F: F - np.nanmin(F[RELEVANT])
    with np.errstate(divide="ignore"):
        histogram = -np.log(visits / visits.sum())
    axes[0].plot(X_WELL, shift(U), color=GREY, lw=3, alpha=0.4, label="exact")
    axes[0].plot(X_WELL, shift(free_energy(counts)), color=BLUE, lw=1.3, label="from the transitions")
    axes[0].plot(X_WELL, shift(np.where(visits > 0, histogram, np.nan)), color=RED, lw=1.3, ls="--",
                 label="from a histogram of the visits")
    one = first["continue"].sum(axis=1)
    axes[0].fill_between(X_WELL, 0, 12 * one / one.max(), color=YELLOW, alpha=0.35, lw=0,
                         label="visits of one long simulation")
    axes[0].set_ylim(-0.5, 20)
    axes[0].set_xlabel("position $x$")
    axes[0].set_ylabel("free energy ($kT$)")
    axes[0].set_title("(a) one run of the rule 'counts': the same data, two estimates", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper center", ncol=2)
    style = {"continue": (GREY, "one long simulation"), "random": (YELLOW, "random visited bin"),
             "counts": (BLUE, "least visited bin"), "relevant": (GREEN, "least visited below the cutoff")}
    for method, (color, label) in style.items():
        axes[1].plot(np.arange(1, len(found[method]) + 1), found[method], color=color, lw=1.4, label=label)
    axes[1].set_xlabel("trajectories (200 steps each)")
    axes[1].set_ylabel("wells found (mean of 50 runs)")
    axes[1].set_title("(b) where to start the next trajectory", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, loc="center right")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


# ------------------------------------------------------------ 3. logged data
def figure_offline(evaluation, offline, save=None):
    """(a) three estimates of the same value; (b) offline learning."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    truth = plan(dynamics())[1]
    bins = np.linspace(0, 2, 61)
    for column, color, label in ((0, RED, "importance sampling"), (1, YELLOW, "weighted importance sampling"),
                                 (2, BLUE, "fitted model")):
        axes[0].hist(np.clip(evaluation[:, column], 0, 2), bins=bins, color=color, alpha=0.6, label=label)
    axes[0].axvline(truth, color="k", lw=0.8, ls=":")
    axes[0].set_ylim(0, 60)
    axes[0].set_xlabel("estimated value of the optimal policy (values above 2 at 2)")
    axes[0].set_ylabel("data sets (of 200)")
    axes[0].set_title("(a) 1000 records, 200 times: three estimators (dotted: truth)", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5)
    sizes = np.array(list(offline))
    rows = np.array([offline[n] for n in sizes])
    axes[1].semilogx(sizes, rows[:, 0], color=RED, lw=1.4, marker="o", ms=3, label="greedy: true value")
    axes[1].semilogx(sizes, rows[:, 1], color=RED, lw=1.0, ls="--", marker="o", ms=3, label="greedy: promised by its model")
    axes[1].semilogx(sizes, rows[:, 2], color=BLUE, lw=1.4, marker="o", ms=3, label="pessimistic: true value")
    axes[1].axhline(truth, color="k", lw=0.8, ls=":")
    axes[1].axhline(policy_value(dynamics(), CLINICIAN), color=GREY, lw=0.8, ls="--")
    axes[1].text(sizes[-1], policy_value(dynamics(), CLINICIAN) + 0.006, "the clinicians", fontsize=7.5, ha="right", color=GREY)
    axes[1].text(sizes[-1], truth + 0.006, "optimal", fontsize=7.5, ha="right")
    axes[1].set_xlabel("patients in the records")
    axes[1].set_ylabel("probability of recovery")
    axes[1].set_title("(b) a new policy from the records", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, loc="center right")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


if __name__ == "__main__":
    surrogate, runs = experiment_rod()
    print("The rod: cost and highest temperature")
    for name, r in runs.items():
        print(f"  {name:20s} {r['cost']:.4f}  {r['peak']:.3f}   largest power {r['power'].max():.2f}")
    figure_rod(runs, "week10_rod.pdf")
    search = experiment_search(surrogate)
    for name, (curves, unsafe) in search.items():
        print(f"  search, {name:14s}: cost after 80, 160, 640 episodes "
              + " ".join(f"{curves[:, i, 0].mean():.4f}" for i in (4, 9, 39))
              + f"; peak {curves[:, -1, 1].mean():.3f}; unsafe episodes {unsafe.mean():.0f}")
    figure_safety(runs, search, "week10_safety.pdf")
    found, first = experiment_sampling()
    print("Wells found after 50, 100, 200, 400 trajectories (mean of 50 runs)")
    for method, curve in found.items():
        print(f"  {method:9s}" + "".join(f" {curve[i]:.2f}" for i in (49, 99, 199, 399)))
    figure_sampling(found, first, "week10_sampling.pdf")
    evaluation = experiment_evaluation()
    offline = experiment_offline()
    print("Importance sampling: share of the 200 estimates outside [0, 1]: "
          f"{100 * np.mean((evaluation[:, 0] > 1) | (evaluation[:, 0] < 0)):.0f}%, median "
          f"{np.median(evaluation[:, 0]):.3f}, largest {evaluation[:, 0].max():.1f}")
    figure_offline(evaluation, offline, "week10_offline.pdf")

"""Experiments and figures of the week 7 lecture (FYS4425/9425, spring 2027).

Run:  python make_week7_figures.py
Runs all experiments, writes week7_*.pdf for the slides
and prints the numbers quoted there.  The same functions are used, verbatim,
in week7.ipynb.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import beta

from bandits import PROBS, posterior, summary, run_bandit, kl_bernoulli, lai_robbins
from calibration import TAUS, OMEGA_GRID, excitation, run_calibration
from psrl import (HORIZON, P_TRUE, R_TRUE, run_model_based, run_q_learning, model_error)
from frozenlake import backward_recursion

BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 110,
                     "savefig.bbox": "tight"})
METHODS = {"greedy": GREY, "eps-greedy": YELLOW, "ucb1": GREEN, "bayes-ucb": RED,
           "thompson": BLUE}


# ------------------------------------------------------- 1. the posterior
def figure_posterior(save=None):
    """(a) the posterior contracts with the data; (b) three priors."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    x = np.linspace(0, 1, 801)
    for n, color in ((0, GREY), (10, YELLOW), (100, RED), (1000, BLUE)):
        a, b = posterior(0.7 * n, 0.3 * n)
        axes[0].plot(x, beta.pdf(x, a, b), color=color, lw=1.4, label=f"$n$ = {n}")
    axes[0].set_ylim(0, 30)
    axes[0].set_title("(a) uniform prior, 70% successes in $n$ observations", fontsize=9)
    for name, prior, color in (("uniform Beta(1, 1)", (1, 1), GREY),
                               ("optimistic Beta(8, 2)", (8, 2), RED),
                               ("skeptical Beta(2, 8)", (2, 8), BLUE)):
        axes[1].plot(x, beta.pdf(x, *prior), color=color, lw=0.9, ls=":")
        axes[1].plot(x, beta.pdf(x, *posterior(7, 3, prior)), color=color, lw=1.4, label=name)
    axes[1].set_title("(b) 7 successes in 10 observations (dotted: the priors)", fontsize=9)
    for ax in axes:
        ax.set_xlabel("success probability $\\theta$")
        ax.set_ylabel("density")
        ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


# ----------------------------------------------------------- 2. the bandit
def experiment_bandit(horizon=5000, runs=1000):
    """{method: (cumulative regret [runs, horizon], pulls and successes of
    every arm [runs, arms])}."""
    return {method: run_bandit(method, horizon=horizon, runs=runs) for method in METHODS}


def figure_bandit(results, save=None):
    """(a) mean regret; (b) the regret of the single runs, sorted."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.3))
    horizon = next(iter(results.values()))[0].shape[1]
    t = np.arange(1, horizon + 1)
    for method, color in METHODS.items():
        regret = results[method][0]
        axes[0].plot(t, regret.mean(axis=0), color=color, lw=1.4, label=method)
        axes[1].plot(np.linspace(0, 100, len(regret)), np.sort(regret[:, -1]), color=color,
                     lw=1.4, label=method)
    # Match the asymptotic slope at the Thompson endpoint, without
    # suggesting a finite-time lower bound or plotting negative losses.
    ref = results["thompson"][0][:, -1].mean() + lai_robbins() * np.log(t / horizon)
    show = ref >= 0
    axes[0].plot(t[show], ref[show], color="k", lw=0.8, ls=":",
                 label=r"$c\,\ln T$ + offset")
    axes[0].set_xscale("log"); axes[0].set_xlim(10, horizon)
    axes[0].set_xlabel("round $T$"); axes[0].set_ylabel("mean pseudo-regret")
    axes[0].set_title("(a) mean of the runs", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5)
    axes[1].set_yscale("symlog", linthresh=1)
    axes[1].set_xlabel("percentile within each method")
    axes[1].set_ylabel(f"pseudo-regret after {horizon} rounds")
    axes[1].set_title("(b) sorted losses (linear scale up to 1)", fontsize=9)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_thompson(results, save=None, seed=3):
    """(a) the five posteriors of one Thompson run; (b) pulls of every arm."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    horizon = results["thompson"][0].shape[1]
    _, counts, successes = run_bandit("thompson", horizon=horizon, runs=1, seed=seed)
    x = np.linspace(0, 1, 1201)
    mean_counts = {m: results[m][1].mean(axis=0) for m in ("ucb1", "bayes-ucb", "thompson")}
    for k, color in zip(range(5), (GREY, YELLOW, GREEN, RED, BLUE)):
        density = beta.pdf(x, *posterior(successes[0, k], counts[0, k] - successes[0, k]))
        axes[0].plot(x, density / density.max(), color=color, lw=1.3,
                     label=f"$\\mu$ = {PROBS[k]:.2f}, {int(counts[0, k])} pulls")
    axes[0].set_xlabel("success probability")
    axes[0].set_ylabel("posterior density (scaled)")
    axes[0].set_title("(a) one run of Thompson sampling: what it knows at the end", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5)
    arms = np.arange(4)
    for i, (method, color) in enumerate((("ucb1", GREEN), ("bayes-ucb", RED),
                                         ("thompson", BLUE))):
        axes[1].bar(arms + 0.25 * (i - 1), mean_counts[method][:4], width=0.25, color=color,
                    label=method)
    axes[1].plot(arms, np.log(horizon) / kl_bernoulli(PROBS[:4], PROBS[4]), "k_", ms=22, mew=1.5,
                 label="$\\ln T/\\mathrm{KL}(\\mu_a,\\mu^*)$")
    axes[1].set_yscale("log")
    axes[1].set_xticks(arms); axes[1].set_xticklabels([f"{p:.2f}" for p in PROBS[:4]])
    axes[1].set_xlabel("success probability of the arm (the best arm has 0.60)")
    axes[1].set_ylabel(f"mean number of pulls in {horizon} rounds")
    axes[1].set_title("(b) how often the wrong arms are pulled", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def print_bandit(results):
    horizon = results["thompson"][0].shape[1]
    print(f"Mean number of pulls of the arms in {horizon} rounds:")
    for method in ("ucb1", "bayes-ucb", "thompson"):
        print(f"  {method:10s}" + "".join(f" {x:8.1f}" for x in results[method][1].mean(axis=0)))
    print("  ln T / KL " + "".join(f" {x:8.1f}" for x in
                                    np.log(horizon) / kl_bernoulli(PROBS[:4], PROBS[4])))
    for method in ("ucb1", "thompson"):
        m = results[method][0].mean(axis=0)
        slope = (m[-1] - m[horizon // 5 - 1]) / np.log(5)
        print(f"  {method}: growth of the regret per unit of ln T, last factor 5 in T: {slope:.1f}")


# ----------------------------------------------------- 3. the calibration
CALIBRATION = {"sweep, 20 shots each": ("sweep", {}, GREY),
               "Thompson, 17 arms": ("thompson", {}, YELLOW),
               "greedy, model": ("model-greedy", {}, RED),
               "Thompson, model": ("model", {}, BLUE)}


def experiment_calibration(shots=1000, runs=1000):
    return {name: run_calibration(method, shots, runs, **kw)
            for name, (method, kw, _) in CALIBRATION.items()}


def figure_calibration(results, save=None):
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.1))
    tau = np.linspace(0.6, 2.6, 201)
    for omega, color in ((1.6, RED), (2.0, GREY), (2.4, BLUE)):
        axes[0].plot(tau, excitation(tau, [omega])[0], color=color, lw=1.3,
                     label=f"$\\Omega$ = {omega}")
        axes[0].plot(TAUS, excitation(TAUS, [omega])[0], "o", color=color, ms=2.5)
    axes[0].set_xlabel("pulse length $\\tau$"); axes[0].set_ylabel("probability of $|1\\rangle$")
    axes[0].set_title("(a) the arms", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5)
    for name, (regret, spread) in results.items():
        color = CALIBRATION[name][2]
        axes[1].plot(np.arange(1, regret.shape[1] + 1), regret.mean(axis=0), color=color,
                     lw=1.4, label=name)
        if spread.any():
            axes[2].plot(np.arange(1, len(spread)), spread[1:], color=color, lw=1.4, label=name)
    axes[1].set_xlabel("shots"); axes[1].set_ylabel("mean excess failures (expected)")
    axes[1].set_title("(b) the cost of calibrating", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7)
    axes[2].set_xscale("log"); axes[2].set_yscale("log")
    axes[2].set_xlabel("completed shots"); axes[2].set_ylabel("mean posterior std of $\\Omega$")
    axes[2].set_title("(c) what is known about $\\Omega$", fontsize=9)
    axes[2].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


# ----------------------------------------------------- 4. the frozen lake
def experiment_lake(episodes=1000, seeds=range(20)):
    """Success of every episode [seed, episode] for the three methods."""
    return {"posterior sampling": np.array([run_model_based("psrl", episodes, s)[0] for s in seeds]),
            "posterior mean": np.array([run_model_based("mean", episodes, s)[0] for s in seeds]),
            "Q-learning": np.array([run_q_learning(episodes, s) for s in seeds])}


def figure_lake(results, save=None, window=50):
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.2))
    best = backward_recursion(P_TRUE, R_TRUE, HORIZON)[0][0, 0]
    kernel = np.ones(window) / window
    for (name, success), color in zip(results.items(), (BLUE, RED, GREY)):
        smooth = np.convolve(success.mean(axis=0), kernel, mode="valid")
        axes[0].plot(np.arange(window, success.shape[1] + 1), smooth, color=color, lw=1.4,
                     label=name)
        regret = np.cumsum(best - success, axis=1)
        for row in regret:
            axes[1].plot(np.arange(1, len(row) + 1), row, color=color, lw=0.4, alpha=0.35)
        axes[1].plot(np.arange(1, success.shape[1] + 1), regret.mean(axis=0), color=color, lw=1.6, label=name)
    axes[0].axhline(best, color="k", lw=0.8, ls=":", label="known model")
    axes[0].set_xlabel("episode"); axes[0].set_ylabel(f"success rate, last {window} episodes")
    axes[0].set_title("(a) reaching the goal", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5)
    axes[1].set_xlabel("episode"); axes[1].set_ylabel("observed success shortfall")
    axes[1].set_title(f"(b) cumulative shortfall, {len(success)} seeds and mean", fontsize=9)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


if __name__ == "__main__":
    figure_posterior("week7_posterior.pdf")
    bandit = experiment_bandit()
    print_bandit(bandit)
    figure_bandit(bandit, "week7_bandit.pdf")
    figure_thompson(bandit, "week7_thompson.pdf")
    calibration = experiment_calibration()
    figure_calibration(calibration, "week7_calibration.pdf")
    for name, (regret, spread) in calibration.items():
        if spread.any():
            print(f"  {name}: posterior std of Omega after 10, 100, 1000 shots:"
                  f" {spread[10]:.3f} {spread[100]:.3f} {spread[-1]:.3f}")
    lake = experiment_lake()
    figure_lake(lake, "week7_lake.pdf")
    for name, success in lake.items():
        print(f"  {name}: success rate in the last 200 episodes {success[:, -200:].mean():.3f}")

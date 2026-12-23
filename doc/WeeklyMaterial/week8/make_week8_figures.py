"""Experiments and figures of the week 8 lecture (FYS4425/9425, spring 2027).

Run:  python make_week8_figures.py
Runs the three-seed experiments, writes week8_*.pdf and prints the results.
Training can take several minutes and vary across PyTorch versions. The
notebook uses the same functions with one seed for the networks.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import torch

from oscillator import TEST_BANK_SEED, initial_bank
from dp_oscillator import Grid, optimal_values
from dqn import Config
from belief import solve_belief, sensing_region, bayes_optimal, greedy_value, simulated_regret
from corridor import GOAL, WALK_COST, run_method, known_return, threshold
from ensemble_dqn import EnsembleQ, train, evaluate_ensemble, calibration, outside_states

BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 110,
                     "savefig.bbox": "tight"})


def run_many(function, jobs, workers):
    """function(job) for all jobs, in `workers` processes (1: in this one)."""
    if workers == 1:
        return [function(job) for job in jobs]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(function, jobs))


# ------------------------------------------------------------ 1. sensing
def figure_sensing(save=None):
    """(a) the value of a belief; (b) where reading the sensor is optimal."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    beliefs = np.linspace(0, 1, 401)
    for readings, color in ((0, GREY), (1, YELLOW), (2, RED), (3, BLUE)):
        value = [solve_belief(float(b), readings)[0] for b in beliefs]
        axes[0].plot(beliefs, value, color=color, lw=1.4, label=f"{readings} readings allowed")
    axes[0].set_xlabel("belief $b=P(H=\\mathrm{right})$")
    axes[0].set_ylabel("value of the belief")
    axes[0].set_title("(a) sensor correct with probability 0.76, cost 0.08", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5)
    costs = np.linspace(0.005, 0.45, 60)
    for accuracy, color in ((0.65, YELLOW), (0.76, BLUE), (0.9, RED)):
        low, high = [], []
        for cost in costs:
            solve_belief.cache_clear()
            region = sensing_region(3, accuracy, float(cost), n=401)
            low.append(region[0] if region else np.nan)
            high.append(region[1] if region else np.nan)
        axes[1].fill_between(costs, low, high, color=color, alpha=0.25, lw=0)
        axes[1].plot(costs, low, color=color, lw=1.2, label=f"accuracy {accuracy}")
        axes[1].plot(costs, high, color=color, lw=1.2)
    solve_belief.cache_clear()
    axes[1].set_xlabel("cost of one reading")
    axes[1].set_ylabel("beliefs in which sensing is optimal")
    axes[1].set_title("(b) the sensing region, 3 readings allowed", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


# ------------------------------------------- 2. the Bayes-adaptive bandit
def experiment_bayes(horizons=(10, 20, 50, 100, 200, 300)):
    """Bayesian regret against the horizon: exact for the optimal rule and
    for greedy, simulated (20 000 bandits from the prior) for the others."""
    table = {"optimal": [], "greedy": [], "thompson": [], "bayes-ucb": [], "ucb1": []}
    for T in horizons:
        table["optimal"].append(2 * T / 3 - bayes_optimal(T, keep=False)[0][0, 0][0, 0])
        table["greedy"].append(2 * T / 3 - greedy_value(T))
        for method in ("thompson", "bayes-ucb", "ucb1"):
            table[method].append(simulated_regret(method, T)[0])
    return horizons, {k: np.array(v) for k, v in table.items()}


def figure_bayes(horizons, table, save=None, T=100):
    """(a) Bayesian regret; (b) the optimal rule: an unknown arm against an
    arm with n pulls."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.2))
    for name, color, ls in (("ucb1", GREEN, "-"), ("greedy", GREY, "-"), ("thompson", BLUE, "-"),
                            ("bayes-ucb", RED, "-"), ("optimal", "k", "--")):
        axes[0].plot(horizons, table[name], "o" + ls, color=color, ms=3, lw=1.3,
                     label="Bayes-optimal (exact)" if name == "optimal" else name)
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel("number of pulls $T$")
    axes[0].set_ylabel("Bayesian regret")
    axes[0].set_title("(a) two arms, uniform priors", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5)
    _, Q = bayes_optimal(T)
    n, mean, unknown = [], [], []
    for pulls in range(1, T):
        q = Q[0, pulls]
        for s in range(pulls + 1):
            n.append(pulls); mean.append((s + 1) / (pulls + 2))
            unknown.append(q[0, 0, s] > q[1, 0, s])
    n, mean, unknown = np.array(n), np.array(mean), np.array(unknown)
    axes[1].scatter(n[unknown], mean[unknown], s=2, color=BLUE, label="pull the untried arm")
    axes[1].scatter(n[~unknown], mean[~unknown], s=2, color=YELLOW, label="pull the tested arm")
    axes[1].axhline(0.5, color="k", lw=0.7, ls=":")
    axes[1].set_xlabel(f"pulls $n$ of the tested arm ({T} - $n$ pulls are left)")
    axes[1].set_ylabel("posterior mean of the tested arm")
    axes[1].set_title("(b) the optimal rule: untried arm (mean 0.5) or tested arm?",
                      fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, loc="lower left", markerscale=4)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


# ----------------------------------------------------------- 3. corridor
def experiment_corridor(worlds=(0.85, 0.45), seeds=range(200)):
    return {p: {m: [run_method(m, p, seed=s) for s in seeds]
                for m in ("mean", "sampling", "optimism")} for p in worlds}


def figure_corridor(results, save=None):
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1), sharey=True)
    for ax, (p_true, runs) in zip(axes, results.items()):
        for (method, data), color in zip(runs.items(), (GREY, BLUE, RED)):
            returns = np.array([r[0] for r in data]).mean(axis=0)
            ax.plot(np.arange(1, len(returns) + 1), returns, color=color, lw=1.2,
                    label={"mean": "posterior mean", "sampling": "posterior sampling",
                           "optimism": "optimism"}[method])
        ax.axhline(known_return(p_true), color="k", lw=0.8, ls=":", label="$p$ known")
        ax.set_xscale("log")
        ax.set_xlabel("episode")
        ax.set_title(f"jump succeeds with probability {p_true}", fontsize=9)
    axes[0].set_ylabel("mean undiscounted score")
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def print_corridor(results):
    print(f"Walking only: score {1 - GOAL * WALK_COST:.3f}; first grid jump at"
          f" p = {threshold():.3f}")
    for p_true, runs in results.items():
        print(f"  p = {p_true}: score with p known {known_return(p_true):.3f}")
        for method, data in runs.items():
            returns = np.array([r[0] for r in data])
            failed = np.array([r[2] for r in data]).sum(axis=1)
            never = np.mean([r[1].sum() == 0 for r in data])
            print(f"    {method:9s} score, episodes 1-20: {returns[:, :20].mean():.3f},"
                  f" 21-200: {returns[:, 20:].mean():.3f}; failed jumps {failed.mean():.1f}"
                  f" (largest {failed.max():.0f}); never jumped {100 * never:.0f}%")


# ----------------------------------------------------------- 4. ensemble
def ensemble_job(job):
    explore, seed, batches = job
    model, history = train(seed, explore, config=Config(batches=batches), verbose=False)
    bank = initial_bank(256, TEST_BANK_SEED)
    grid = Grid()
    exact = optimal_values(grid)
    return dict(explore=explore, seed=seed, batches=batches, history=history,
                test=evaluate_ensemble(model, bank),
                inside=calibration(model, bank[:, 0], bank[:, 1], grid, exact),
                outside=calibration(model, *outside_states(), grid, exact))


def experiment_ensemble(seeds=(7, 19, 42), long_run=600, workers=2):
    jobs = [(explore, seed, 120) for explore in ("sample", "ucb") for seed in seeds]
    jobs += [("sample", seed, long_run) for seed in seeds] if long_run else []
    return run_many(ensemble_job, jobs, workers)


def print_ensemble(runs):
    print("Ensembles of 5 Q-networks: return of the greedy policy of the mean on the")
    print("test starts; then, against the interpolated grid values at t = 0: RMS error,")
    print("bias, spread of the members, and how often |error| < 2 spreads")
    for explore, batches in sorted({(r["explore"], r["batches"]) for r in runs}):
        group = [r for r in runs if (r["explore"], r["batches"]) == (explore, batches)]
        test = np.array([r["test"] for r in group])
        print(f"  {explore:6s} {batches:4d} batches: {test.mean():.3f}  ("
              + ", ".join(f"{x:.3f}" for x in test) + ")")
        for where in ("inside", "outside"):
            c = {k: np.mean([r[where][k] for r in group])
                 for k in ("rms_error", "bias", "spread", "coverage")}
            seeds = ", ".join(f"{100 * r[where]['coverage']:.0f}%" for r in group)
            print(f"      {where:8s} RMS error {c['rms_error']:.3f}, bias {c['bias']:+.3f},"
                  f" spread {c['spread']:.3f}, covered {100 * c['coverage']:.0f}% ({seeds})")


def figure_ensemble(runs, save=None):
    """(a) belief, spread and result during training; (b) error against
    spread."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.3))
    longest = max(r["batches"] for r in runs)
    group = [r for r in runs if r["explore"] == "sample" and r["batches"] == longest]
    for k, r in enumerate(group):
        rows = [row for row in r["history"] if "validation_return" in row]
        t = np.array([row["transitions"] for row in rows])
        got = np.array([row["validation_return"] for row in rows])
        said = np.array([row["validation_belief"] for row in rows])
        spread = np.array([row["validation_spread"] for row in rows])
        axes[0].plot(t, got, color=BLUE, lw=0.9, label="return of the greedy policy" if k == 0 else None)
        axes[0].plot(t, said, color=RED, lw=0.9, label="mean of the member maxima" if k == 0 else None)
        axes[0].fill_between(t, said - 2 * spread, said + 2 * spread, color=RED, alpha=0.15, lw=0,
                             label="$\\pm2$ spreads" if k == 0 else None)
    axes[0].set_yscale("symlog", linthresh=1, linscale=2)
    axes[0].set_yticks([-10, -2, -1, -0.5, 0, 0.5], labels=["−10", "−2", "−1", "−0.5", "0", "0.5"])
    axes[0].axhline(0.0, color="k", lw=0.5, ls=":")
    axes[0].set_xlabel("transitions")
    axes[0].set_ylabel("mean over the validation starts")
    axes[0].set_title("(a) validation returns and estimates (linear for |y| ≤ 1)", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    short = [r for r in runs if r["explore"] == "sample" and r["batches"] == 120][0]
    for r, marker, label in ((short, "o", "120 batches"), (group[0], "^", f"{longest} batches")):
        for where, color in (("inside", BLUE), ("outside", RED)):
            axes[1].scatter(r[where]["std"], np.abs(r[where]["error"]), s=5, color=color,
                            marker=marker, alpha=0.5 if marker == "o" else 0.9,
                            facecolors="none" if marker == "^" else color, linewidths=0.5,
                            label=f"{label}, {where} the training box")
    line = np.array([1e-3, 1.0])
    axes[1].plot(line, 2 * line, color="k", lw=0.8, ls=":", label="error = 2 spreads")
    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    axes[1].autoscale(enable=True, axis='both')
    axes[1].set_xlabel("spread of the members")
    axes[1].set_ylabel("absolute error against grid DP")
    axes[1].set_title("(b) is the spread as large as the error?", fontsize=9)
    axes[1].legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


if __name__ == "__main__":
    figure_sensing("week8_sensing.pdf")
    horizons, table = experiment_bayes()
    print("Bayesian regret, two arms, uniform priors; T =", horizons)
    for name, row in table.items():
        print(f"  {name:10s}" + "".join(f" {x:7.3f}" for x in row))
    figure_bayes(horizons, table, "week8_bayes.pdf")
    corridor = experiment_corridor()
    print_corridor(corridor)
    figure_corridor(corridor, "week8_corridor.pdf")
    runs = experiment_ensemble()
    print_ensemble(runs)
    figure_ensemble(runs, "week8_ensemble.pdf")

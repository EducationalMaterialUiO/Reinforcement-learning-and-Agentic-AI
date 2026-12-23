"""Experiments and figures of the week 5 lecture (FYS4425/9425, spring 2027).

Run:  python make_week5_figures.py
Runs all experiments (about seven minutes on two cores), writes week5_*.pdf
for the slides and prints the numbers quoted there.  The same functions are
used, verbatim, in week5.ipynb, there with one seed instead of three.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import pickle

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import torch

from oscillator import HORIZON, TEST_BANK_SEED, initial_bank, evaluate
from oscillator import zero_policy, feedback_policy
from dp_oscillator import Grid, optimal_values, action_values, greedy_policy
from value_network import train_value
from dqn import Config, QNetwork, train, evaluate_q, observe

BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 110,
                     "savefig.bbox": "tight"})

VALUE_RUNS = {"Monte Carlo targets": dict(target="mc"),
              "TD targets": dict(target="td"),
              "TD, copy every batch": dict(target="td-target", refresh=1),
              "TD, copy every 5 batches": dict(target="td-target", refresh=5),
              "Monte Carlo, 3 x step size": dict(target="mc", alpha=3e-3),
              "TD, 3 x step size": dict(target="td", alpha=3e-3)}

DQN_RUNS = {"DQN": dict(),
            "online target": dict(refresh=1),
            "short replay": dict(capacity=256),
            "online + short": dict(refresh=1, capacity=256),
            "Double DQN": dict(double=True),
            "DQN, 600 batches": dict(batches=600)}


def _packed(function, job):
    # Return ordinary bytes so PyTorch does not need a shared-memory daemon
    # to transfer state_dict tensors from the worker to the parent.
    return pickle.dumps(function(job), protocol=pickle.HIGHEST_PROTOCOL)


def run_many(function, jobs, workers):
    if workers == 1:
        return [function(job) for job in jobs]
    with ProcessPoolExecutor(workers) as pool:
        return [pickle.loads(data) for data in pool.map(partial(_packed, function), jobs)]


def value_job(job):
    name, seed, batches = job
    torch.set_num_threads(1)
    return train_value(seed=seed, batches=batches, **VALUE_RUNS[name])[1]


def experiment_value(names=tuple(VALUE_RUNS), seeds=(0, 1, 2), batches=300, workers=2):
    """RMS error of the value network after every batch: {name: [seed, batch]}."""
    jobs = [(name, seed, batches) for name in names for seed in seeds]
    errors = run_many(value_job, jobs, workers)
    return {name: np.array(errors[k * len(seeds):(k + 1) * len(seeds)])
            for k, name in enumerate(names)}


def dqn_job(job):
    name, seed = job
    model, history = train(seed, Config(**DQN_RUNS[name]), verbose=False)
    test = evaluate_q(model, initial_bank(256, TEST_BANK_SEED))
    return dict(history=history, test=test, weights=model.state_dict())


def experiment_dqn(names=tuple(DQN_RUNS), seeds=(7, 19, 42), workers=2):
    """Train every variant with every seed: {name: [result of each seed]}."""
    jobs = [(name, seed) for name in names for seed in seeds]
    results = run_many(dqn_job, jobs, workers)
    return {name: results[k * len(seeds):(k + 1) * len(seeds)]
            for k, name in enumerate(names)}


def curve(result, key="validation_return"):
    """(transitions, values) of the rows of a history which have `key`."""
    rows = [row for row in result["history"] if key in row]
    return (np.array([row["transitions"] for row in rows]),
            np.array([row[key] for row in rows]))


def references():
    """Returns of the controllers of weeks 1 and 2 on the validation starts
    and on the test starts."""
    grid = Grid()
    grid_policy = greedy_policy(grid, optimal_values(grid))
    out = {}
    for name, policy in (("no force", zero_policy), ("feedback", feedback_policy),
                         ("grid DP", grid_policy)):
        out[name] = (evaluate(policy, initial_bank(128, 12001))["mean_return"],
                     evaluate(policy, initial_bank(256, TEST_BANK_SEED))["mean_return"])
    return out


# ---------------------------------------------------------------- figures
def figure_value(errors, save=None):
    """The error of the value network against the amount of experience."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.2), sharey=True)
    styles = {"Monte Carlo targets": (RED, "-"), "TD targets": (BLUE, "-"),
              "TD, copy every batch": (GREEN, "-"),
              "TD, copy every 5 batches": (GREEN, "--"),
              "Monte Carlo, 3 x step size": (RED, "-"), "TD, 3 x step size": (BLUE, "-")}
    for name, e in errors.items():
        ax = axes[1] if "3 x" in name else axes[0]
        color, ls = styles[name]
        transitions = 2560 * np.arange(e.shape[1])
        for row in e:
            ax.plot(transitions[1:], row[1:], color=color, ls=ls, lw=0.5, alpha=0.35)
        ax.plot(transitions[1:], e.mean(axis=0)[1:], color=color, ls=ls, lw=1.5,
                label=name.replace(", 3 x step size", " targets"))
    for ax, title in zip(axes, ("(a) step size $\\alpha=10^{-3}$",
                                "(b) step size $\\alpha=3\\times10^{-3}$")):
        ax.set_yscale("log")
        ax.set_xlabel("transitions")
        ax.set_title(title, fontsize=9)
        ax.legend(frameon=False, fontsize=7.5)
    axes[0].set_ylabel("RMS error of $\\hat v$ on the test states")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_dqn(results, refs, save=None):
    """Learning curves of DQN and of the variants with a shorter memory or more frequent copies."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.3))
    for result in results["DQN"]:
        t, r = curve(result)
        axes[0].plot(t[1:], -r[1:], color=BLUE, lw=0.6, alpha=0.5)
    t = curve(results["DQN"][0])[0]
    mean = np.mean([curve(result)[1] for result in results["DQN"]], axis=0)
    axes[0].plot(t[1:], -mean[1:], color=BLUE, lw=1.6, label="DQN, mean of the seeds")
    for name, ls in (("no force", ":"), ("feedback", "--"), ("grid DP", "-")):
        axes[0].axhline(-refs[name][0], color=GREY, ls=ls, lw=0.9, label=name)
    axes[0].set_title("(a) deep Q-learning", fontsize=9)
    for name, color in (("DQN", BLUE), ("online target", GREEN),
                        ("short replay", YELLOW), ("online + short", RED)):
        if name in results:
            mean = np.mean([curve(result)[1] for result in results[name]], axis=0)
            axes[1].plot(t[1:], -mean[1:], color=color, lw=1.3, label=name)
    axes[1].axhline(-refs["grid DP"][0], color=GREY, lw=0.9)
    axes[1].set_title("(b) varying the copy interval and replay capacity", fontsize=9)
    for ax in axes:
        ax.set_yscale("log")
        ax.set_xlabel("transitions")
        ax.set_ylabel("mean cost $-G_0$, validation starts")
        ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_belief(results, refs, save=None, name="DQN, 600 batches"):
    """What the network says about its policy, and what the policy gets."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.3), gridspec_kw={"width_ratios": [1.25, 1]})
    for k, result in enumerate(results[name]):
        t, got = curve(result)
        _, said = curve(result, "validation_belief")
        axes[0].plot(t[1:], got[1:], color=BLUE, lw=0.9,
                     label="return of the greedy policy" if k == 0 else None)
        axes[0].plot(t[1:], said, color=RED, lw=0.9,
                     label="$\\max_a\\hat q(S_0,a)$ of the network" if k == 0 else None)
    axes[0].axhline(refs["grid DP"][0], color=GREY, lw=0.9, label="grid DP")
    axes[0].axhline(0.0, color="k", lw=0.5, ls=":")
    axes[0].set_xlabel("transitions")
    axes[0].set_ylabel("mean over the validation starts")
    axes[0].set_title("(a) predicted and realized returns", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    # (b) the greedy action of the network at t = 0, and the grid DP
    model = QNetwork()
    model.load_state_dict(results[name][0]["weights"])
    xs, vs = np.linspace(-1.8, 1.8, 181), np.linspace(-1.8, 1.8, 181)
    X, V = np.meshgrid(xs, vs)
    with torch.no_grad():
        action = model(observe(X.ravel().astype(np.float32), V.ravel().astype(np.float32),
                               0)).argmax(1).numpy().reshape(X.shape)
    grid = Grid()
    values = optimal_values(grid)
    best = action_values(grid, values[1], X, V).argmax(-1)
    cmap = matplotlib.colors.ListedColormap([BLUE, "#EEEEEE", RED])
    axes[1].pcolormesh(X, V, action, cmap=cmap, vmin=0, vmax=2, shading="auto", rasterized=True)
    axes[1].contour(X, V, best, levels=[0.5, 1.5], colors="k", linewidths=0.9)
    axes[1].set_xlabel("position $x$")
    axes[1].set_ylabel("velocity $v$")
    axes[1].set_title("(b) greedy force at $t=0$: blue $-2$, grey 0, red $+2$", fontsize=9)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def print_value(errors):
    print("RMS error of the value network on the test states, mean of the seeds")
    print("(smallest and largest at the end)")
    last = next(iter(errors.values())).shape[1] - 1
    checkpoints = [i for i in (10, 25, 50, 100) if i < last] + [last]
    print(f"  {'batches of 2560 transitions':28s}" + "".join(f"{i:7d}" for i in checkpoints))
    for name, e in errors.items():
        m = e.mean(axis=0)
        row = "".join(f"{m[i]:7.3f}" for i in checkpoints)
        print(f"  {name:28s}{row}   ({e[:, -1].min():.3f}, {e[:, -1].max():.3f})")


def print_dqn(results):
    print("Return of the greedy policy on the 256 test starts, mean (each seed);")
    print("belief: mean of max_a q(S_0, a) on the same starts; worst: the lowest")
    print("validation return in the second half of the training")
    for name, runs in results.items():
        test = np.array([r["test"]["mean_return"] for r in runs])
        belief = np.mean([r["test"]["belief"] for r in runs])
        worst = min(curve(r)[1][len(curve(r)[1]) // 2:].min() for r in runs)
        print(f"  {name:18s} {test.mean():7.3f}  (" + ", ".join(f"{x:.3f}" for x in test)
              + f")   belief {belief:6.3f}   worst {worst:6.3f}")


def positive_share(weights):
    """Share of the test starts where the network claims max_a q(S_0, a) > 0.
    Every reward is nonpositive, so that no true action value is positive."""
    model = QNetwork()
    model.load_state_dict(weights)
    bank = initial_bank(256, TEST_BANK_SEED)
    with torch.no_grad():
        q = model(observe(bank[:, 0], bank[:, 1], 0)).max(dim=1).values
    return float((q > 0).float().mean())


def print_gap():
    """The action gap: how much the choice of one force matters."""
    grid = Grid()
    values = optimal_values(grid)
    bank = initial_bank(256, TEST_BANK_SEED).astype(float)
    q = np.sort(action_values(grid, values[1], bank[:, 0], bank[:, 1]), axis=-1)
    gap = q[:, -1] - q[:, -2]
    print("Grid estimates of action values at t = 0 on the test starts:")
    print(f"  mean of |max_a q_grid|: {np.abs(q[:, -1]).mean():.3f};  mean gap between the best"
          f" and the second best force: {gap.mean():.4f};  median {np.median(gap):.4f}")


if __name__ == "__main__":
    refs = references()
    print("References (validation starts, test starts):")
    for name, (a, b) in refs.items():
        print(f"  {name:10s} {a:.3f}  {b:.3f}")
    print_gap()
    errors = experiment_value()
    print_value(errors)
    figure_value(errors, "week5_value.pdf")
    results = experiment_dqn()
    print_dqn(results)
    figure_dqn(results, refs, "week5_dqn.pdf")
    figure_belief(results, refs, "week5_belief.pdf")
    for name in ("DQN", "Double DQN", "DQN, 600 batches"):
        share = [positive_share(r["weights"]) for r in results[name]]
        print(f"  {name}: share of the test starts with max_a q(S_0, a) > 0: "
              + ", ".join(f"{100 * x:.0f}%" for x in share))
    for name in ("DQN", "DQN, 600 batches"):
        said = np.mean([curve(r, "validation_belief")[1] for r in results[name]], axis=0)
        got = np.mean([curve(r)[1][1:] for r in results[name]], axis=0)
        print(f"  {name}: validation belief/return at the end {said[-1]:.3f} / {got[-1]:.3f};"
              f" largest belief during training {said.max():.3f}")

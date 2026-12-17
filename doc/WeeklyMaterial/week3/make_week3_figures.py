"""Experiments and figures of the week 3 lecture (FYS4425/9425, spring 2027).

Run:  python make_week3_figures.py
Trains all networks (about four minutes on one core), writes week3_*.pdf for
the slides and prints the numbers quoted there.  The same functions are
used, verbatim, in week3.ipynb.
"""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import torch

from oscillator import (HORIZON, DT, FORCES, TEST_BANK_SEED, rollout,
                        initial_bank, evaluate, zero_policy, feedback_policy)
from dp_oscillator import Grid, optimal_values, greedy_policy, action_values, lqr
from ppo import (Config, VALIDATION_BANK_SEED, observe, train, evaluate_network)

BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
SEEDS = (7, 19, 42)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 110,
                     "savefig.bbox": "tight"})


def run_experiments(seeds=SEEDS, verbose=True):
    """Train every network of the lecture.  Returns a dictionary
    name -> list of (model, history), one entry per seed."""
    settings = {"REINFORCE": ("reinforce", Config(lr=3e-3)),
                "with baseline": ("baseline", Config(lr=3e-3)),
                "PPO": ("ppo", Config()),
                "PPO, 600 batches": ("ppo", Config(updates=600))}
    runs = {}
    for name, (method, config) in settings.items():
        runs[name] = [train(method, seed, config, verbose=False) for seed in seeds]
        if verbose:
            print("  trained:", name, flush=True)
    return runs


def references(bank, grid, V):
    """Mean returns of the reference controllers of weeks 1 and 2 on a bank."""
    gains, P0 = lqr()
    return {"no force": evaluate(zero_policy, bank)["mean_return"],
            "feedback": evaluate(feedback_policy, bank)["mean_return"],
            "optimum": evaluate(greedy_policy(grid, V), bank)["mean_return"],
            "LQR bound": -np.einsum("ni,ij,nj->n", bank, P0, bank).mean()}


def test_table(runs, grid, V):
    """Mean return and final radius on the 256 test starts, all seeds."""
    bank = initial_bank(256, TEST_BANK_SEED)
    rows = {}
    for name, results in runs.items():
        for label, greedy in (("sampled", False), ("greedy", True)):
            scores = [evaluate_network(model, bank, greedy) for model, _ in results]
            means = np.array([s["mean_return"] for s in scores])
            rows[f"{name}, {label}"] = (means.mean(), means.std(ddof=1),
                                        np.mean([s["final_radius"] for s in scores]))
    print("  policy                              mean return (std over seeds)  final radius")
    for name, (mean, std, radius) in rows.items():
        print(f"  {name:34s}  {mean:7.3f}  ({std:.3f})               {radius:.3f}")
    for name, value in references(bank, grid, V).items():
        print(f"  {name:34s}  {value:7.3f}")
    return rows


def figure_clipping(save=None):
    """The clipped objective of one sample as a function of the ratio."""
    rho = np.linspace(0.3, 1.7, 301)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.9))
    for ax, advantage in zip(axes, (1.0, -1.0)):
        ax.plot(rho, rho * advantage, "--", color=GREY, label="$\\rho\\,\\hat A$ (not clipped)")
        ax.plot(rho, np.minimum(rho * advantage, np.clip(rho, 0.8, 1.2) * advantage),
                color=BLUE, lw=2, label="PPO term")
        for edge in (0.8, 1.2):
            ax.axvline(edge, color=GREY, lw=0.6, ls=":")
        ax.plot(1, advantage, "o", color=RED, ms=5)
        ax.set_title(f"advantage $\\hat A$ = {advantage:+.0f}", fontsize=9)
        ax.set_xlabel("probability ratio $\\rho=\\pi_\\theta(a|s)/\\pi_{\\rm old}(a|s)$")
        ax.set_ylabel("contribution to the objective")
        ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def validation_curve(history):
    rows = [row for row in history if "validation_return" in row]
    return (np.array([row["transitions"] for row in rows]),
            -np.array([row["validation_return"] for row in rows]))


def figure_methods(runs, grid, V, save=None):
    """Three ways to use the same batches: validation cost during training."""
    ref = references(initial_bank(128, VALIDATION_BANK_SEED), grid, V)
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    for name, color in (("REINFORCE", GREY), ("with baseline", YELLOW), ("PPO", BLUE)):
        curves = []
        for model, history in runs[name]:
            n, cost = validation_curve(history)
            ax.plot(n / 1000, cost, color=color, lw=0.6, alpha=0.6)
            curves.append(cost)
        ax.plot(n / 1000, np.mean(curves, axis=0), color=color, lw=2, label=name)
    for name, ls in (("no force", ":"), ("feedback", "--"), ("optimum", "-")):
        ax.axhline(-ref[name], color="k", lw=0.8, ls=ls)
        ax.text(309, -ref[name] * 1.04, name, fontsize=7, ha="right")
    ax.set_yscale("log")
    ax.set_xlabel("training transitions (thousands)")
    ax.set_ylabel("mean cost $-G_0$ on 128 validation starts")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_diagnostics(history, save=None):
    """What happens inside one PPO run (one seed)."""
    rows = history[1:]
    update = [row["update"] for row in rows]
    fig, axes = plt.subplots(1, 4, figsize=(12.0, 2.7))
    for ax, key, label in zip(axes, ("entropy", "kl", "clip_fraction", "value_mse"),
                              ("entropy of the policy", "KL from the old policy",
                               "fraction of ratios outside $[0.8, 1.2]$",
                               "critic: mean squared error")):
        ax.plot(update, [row[key] for row in rows], color=BLUE, lw=1)
        ax.set_title(label, fontsize=9)
        ax.set_xlabel("batch")
    axes[0].axhline(np.log(3), color=GREY, ls=":", lw=1)
    axes[1].axhline(0.02, color=RED, ls=":", lw=1)
    axes[3].set_yscale("log")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_learning(runs, grid, V, save=None):
    """The long PPO runs against all references."""
    ref = references(initial_bank(128, VALIDATION_BANK_SEED), grid, V)
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    for (model, history), color in zip(runs["PPO, 600 batches"], (BLUE, GREEN, RED)):
        n, cost = validation_curve(history)
        ax.plot(n / 1000, cost, color=color, lw=1)
    ax.axvline(120 * 2.56, color=GREY, lw=0.8, ls=":")
    ax.text(120 * 2.56 + 15, 3.0, "120 batches", fontsize=7, color=GREY)
    for name, ls in (("no force", ":"), ("feedback", "--"), ("optimum", "-"),
                     ("LQR bound", "-.")):
        ax.axhline(-ref[name], color="k", lw=0.8, ls=ls)
        ax.text(1530, -ref[name] * 1.03, name, fontsize=7, ha="right")
    ax.set_yscale("log")
    ax.set_ylim(0.35, 8)
    ax.set_xlabel("training transitions (thousands)")
    ax.set_ylabel("mean cost $-G_0$ on 128 validation starts")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_trajectory(model_short, model_long, grid, V, save=None):
    """One episode from (1.2, 0.6): two networks against the optimum."""
    time = DT * np.arange(HORIZON + 1)
    start = np.array([[1.2, 0.6]])
    optimal = rollout(greedy_policy(grid, V), 1.2, 0.6)
    traces = [("PPO, 120 batches (sampled)", evaluate_network(model_short, start, seed=73, trace=True), YELLOW),
              ("PPO, 600 batches (sampled)", evaluate_network(model_long, start, seed=73, trace=True), BLUE),
              ("dynamic programming", dict(x=optimal["x"], v=optimal["v"], f=optimal["f"],
                                           mean_return=optimal["r"].sum()), RED)]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 2.9))
    for k, (name, tr, color) in enumerate(traces):
        axes[0].plot(time, tr["x"][:, 0], color=color, label=f"{name}: $G_0$ = {tr['mean_return']:.2f}")
        axes[1].plot(time, tr["v"][:, 0], color=color)
        axes[2].step(time[:-1], tr["f"][:, 0] + 0.08 * (k - 1), color=color, where="post", lw=1)
        print(f"  from (1.2, 0.6): {name:28s} G_0 = {tr['mean_return']:.3f}")
    for ax, label in zip(axes, ("position $x$", "velocity $v$", "force $f$")):
        ax.set_title(label, fontsize=9)
        ax.set_xlabel("time $t\\,\\Delta t$")
        ax.axhline(0, color="k", lw=0.4)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


@torch.no_grad()
def policy_on_grid(model, t, axis):
    """Action probabilities of the network on a grid of (x, v) at time t."""
    X, Y = np.meshgrid(axis, axis, indexing="ij")
    dist, _ = model(observe(X.ravel().astype(np.float32), Y.ravel().astype(np.float32), t))
    return X, Y, dist.probs.numpy().reshape(X.shape + (3,))


def figure_policy_maps(model_short, model_long, grid, V, t=0, save=None):
    """What the networks would do in every state, against the optimal policy."""
    axis = np.linspace(-2.5, 2.5, 251)
    cmap = matplotlib.colors.ListedColormap([RED, "#f0f0f0", BLUE])
    fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.0))
    for ax, model, title in ((axes[0], model_short, "PPO, 120 batches"),
                             (axes[1], model_long, "PPO, 600 batches")):
        X, Y, probs = policy_on_grid(model, t, axis)
        ax.pcolormesh(X, Y, probs.argmax(-1), cmap=cmap, vmin=0, vmax=2,
                      shading="auto", rasterized=True)
        ax.set_title(f"{title}: most likely force", fontsize=9)
    best = action_values(grid, V[t + 1], X, Y).argmax(axis=-1)
    axes[2].pcolormesh(X, Y, best, cmap=cmap, vmin=0, vmax=2, shading="auto", rasterized=True)
    axes[2].set_title("dynamic programming: optimal force", fontsize=9)
    im = axes[3].pcolormesh(X, Y, probs.max(-1), cmap="viridis", vmin=1 / 3, vmax=1,
                            shading="auto", rasterized=True)
    axes[3].set_title("PPO, 600 batches: largest probability", fontsize=9)
    fig.colorbar(im, ax=axes[3], pad=0.02)
    agree = (probs.argmax(-1) == best)
    inside = (np.abs(X) <= 1.5) & (np.abs(Y) <= 1.0)
    print(f"  t = {t}: PPO (600) and DP choose the same force in {100 * agree[inside].mean():.0f}%"
          f" of the starting region, {100 * agree.mean():.0f}% of the whole map")
    for ax in axes:
        ax.add_patch(plt.Rectangle((-1.5, -1), 3, 2, fill=False, ec="k", ls="--", lw=0.8))
        ax.set_xlabel("position $x$")
    axes[0].set_ylabel("velocity $v$")
    axes[0].text(-2.3, -2.2, "$f=+2$", color="w", fontsize=8)
    axes[0].text(1.2, 2.0, "$f=-2$", color="w", fontsize=8)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


if __name__ == "__main__":
    matplotlib.use("Agg")
    figure_clipping(save="week3_clipping.pdf")
    grid = Grid(321)
    V = optimal_values(grid)
    print("Training (three seeds for each setting):")
    runs = run_experiments()
    print("Test table:")
    test_table(runs, grid, V)
    print("References on the validation starts:",
          {k: round(float(v), 3) for k, v in
           references(initial_bank(128, VALIDATION_BANK_SEED), grid, V).items()})
    figure_methods(runs, grid, V, save="week3_methods.pdf")
    model_short, history_short = runs["PPO"][0]
    model_long, history_long = runs["PPO, 600 batches"][0]
    last = history_short[-1]
    print("PPO seed 7, last batch:", {k: round(last[k], 4) for k in
                                      ("entropy", "kl", "clip_fraction", "value_mse", "epochs_used")})
    print("  epochs used, mean over the run:",
          np.mean([row["epochs_used"] for row in history_short[1:]]).round(2))
    figure_diagnostics(history_long, save="week3_diagnostics.pdf")
    figure_learning(runs, grid, V, save="week3_learning.pdf")
    figure_trajectory(model_short, model_long, grid, V, save="week3_trajectory.pdf")
    figure_policy_maps(model_short, model_long, grid, V, save="week3_policy_maps.pdf")
    with torch.no_grad():
        dist, value = model_long(observe(np.array([1.0], np.float32), np.array([0.0], np.float32), 0))
    print("PPO (600), seed 7, at (1, 0), t = 0: probabilities", dist.probs.numpy().round(3)[0],
          " critic", round(value.item(), 3))

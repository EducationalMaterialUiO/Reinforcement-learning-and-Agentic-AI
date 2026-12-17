"""Figures of the week 1 lecture (FYS4425/9425, spring 2027).

Run:  python make_week1_figures.py
Writes week1_*.pdf (for the slides) and prints the numbers quoted there.
The plotting functions are also used, verbatim, in week1.ipynb.
"""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from oscillator import (HORIZON, DT, FORCES, TEST_BANK_SEED, POLICIES, step,
                        rollout, initial_bank, evaluate, value_of_policy,
                        returns_from_rewards, zero_policy, feedback_policy)
from gridworld import SimpleGridWorld, run_episode
from pathways import (QUBIT_POLICIES, WELL_POLICIES, BALANCE_POLICIES, fidelity,
                      qubit_episode, double_well_episode, balance_episode)

BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
COLORS = {"Uniform random": GREY, "No force": YELLOW, "Quantized feedback": BLUE}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 110,
                     "savefig.bbox": "tight"})


def figure_baselines(x0=1.2, v0=0.6, save=None):
    """One episode of each hand-written policy from the same start."""
    time = DT * np.arange(HORIZON + 1)
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 2.9))
    for name, policy in POLICIES.items():
        ep = rollout(policy, x0, v0, seed=73)
        c = COLORS[name]
        axes[0].plot(time, ep["x"][:, 0], color=c, label=name)
        axes[1].plot(time, ep["v"][:, 0], color=c)
        axes[2].step(time[:-1], ep["f"][:, 0], color=c, where="post", lw=1)
        axes[3].plot(time[1:], np.cumsum(ep["r"][:, 0]), color=c)
        print(f"  {name:20s} G_0 = {ep['r'].sum():.3f}")
    for ax, label in zip(axes, ("position $x$", "velocity $v$", "force $f$",
                                "accumulated reward")):
        ax.set_xlabel("time $t\\,\\Delta t$")
        ax.set_title(label, fontsize=9)
        ax.axhline(0, color="k", lw=0.4)
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_returns(save=None):
    """Returns G_0 of the three policies on the 256 test starts."""
    bank = initial_bank(256, TEST_BANK_SEED)
    energy = 0.5 * bank[:, 0]**2 + 0.5 * bank[:, 1]**2
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.0))
    bins = np.linspace(-20, 0, 41)
    for name, policy in POLICIES.items():
        e = evaluate(policy, bank)
        axes[0].hist(e["returns"], bins=bins, color=COLORS[name], alpha=0.65,
                     label=f"{name}: mean {e['mean_return']:.2f}")
        axes[0].axvline(e["mean_return"], color=COLORS[name], ls="--", lw=1)
        axes[1].scatter(energy, e["returns"], s=6, color=COLORS[name], alpha=0.7)
    axes[0].set_xlabel("return $G_0$ of an episode")
    axes[0].set_ylabel("number of episodes")
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    axes[1].set_xlabel("initial energy $\\frac{1}{2}x_0^2+\\frac{1}{2}v_0^2$")
    axes[1].set_ylabel("return $G_0$")
    axes[1].set_ylim(-20, 0.5)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_values(save=None):
    """v_pi(x, v, t=0) of two deterministic policies: one rollout per point."""
    axis_x, axis_v = np.linspace(-1.5, 1.5, 121), np.linspace(-1.0, 1.0, 81)
    X, V = np.meshgrid(axis_x, axis_v, indexing="ij")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.1), sharey=True)
    for ax, (name, policy) in zip(axes, (("No force", zero_policy),
                                         ("Quantized feedback", feedback_policy))):
        values = value_of_policy(policy, X, V)
        im = ax.pcolormesh(X, V, values, cmap="viridis", vmin=-7, vmax=0,
                           shading="auto", rasterized=True)
        cs = ax.contour(X, V, values, levels=[-6, -4, -2, -1, -0.5, -0.2],
                        colors="w", linewidths=0.6)
        ax.clabel(cs, fontsize=6, fmt="%g")
        ax.set_title(f"$v_\\pi(x, v, t=0)$, {name.lower()}", fontsize=9)
        ax.set_xlabel("position $x$")
        print(f"  {name:20s} v_pi(1, 0) = {value_of_policy(policy, 1.0, 0.0):.3f}"
              f"   min over the starting region {values.min():.2f}")
    axes[0].set_ylabel("velocity $v$")
    fig.colorbar(im, ax=axes, label="expected return", pad=0.02)
    if save:
        fig.savefig(save)
    return fig


def figure_markov(save=None):
    """Is the position alone a state?  Phase space says no."""
    bank = initial_bank(256, TEST_BANK_SEED)
    ep = rollout(zero_policy, bank[:, 0], bank[:, 1])
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.1))
    axes[0].scatter(ep["x"][:-1].ravel(), ep["x"][1:].ravel() - ep["x"][:-1].ravel(),
                    s=1, color=RED, alpha=0.25, rasterized=True)
    axes[0].set_xlabel("$x_t$")
    axes[0].set_ylabel("$x_{t+1}-x_t$")
    axes[0].set_title("position only: the next step is not determined", fontsize=9)
    resid = ep["x"][1:] - step(ep["x"][:-1], ep["v"][:-1], 0.0)[0]
    axes[1].scatter(ep["x"][:-1].ravel(), resid.ravel(), s=1, color=BLUE,
                    rasterized=True)
    axes[1].set_ylim(-0.21, 0.21)
    axes[1].set_xlabel("$x_t$")
    axes[1].set_ylabel("$x_{t+1}$ minus prediction from $(x_t, v_t, f_t)$")
    axes[1].set_title("position and velocity: determined", fontsize=9)
    for name, policy in POLICIES.items():
        one = rollout(policy, 1.2, 0.6, seed=73)
        axes[2].plot(one["x"][:, 0], one["v"][:, 0], color=COLORS[name], lw=1,
                     label=name)
    axes[2].plot(1.2, 0.6, "ko", ms=4)
    axes[2].plot(0, 0, "k+", ms=8)
    axes[2].set_xlabel("position $x$")
    axes[2].set_ylabel("velocity $v$")
    axes[2].set_title("one episode in the $(x, v)$ plane", fontsize=9)
    axes[2].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_gridworld(save=None):
    """The hand-written grid world with one episode, and its rewards."""
    env = SimpleGridWorld()
    plan = [2, 2, 1, 1, 1, 2]
    transitions, g = run_episode(env, lambda s, t: plan[t])
    path = [transitions[0][0]] + [tr[3] for tr in transitions]
    rewards = [tr[2] for tr in transitions]
    shown = env.grid.copy()
    shown[env.start] = 2
    cmap = ListedColormap([RED, "#f4f4f4", GREEN, "#9db7d6"])
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0),
                             gridspec_kw={"width_ratios": [1, 1.3]})
    axes[0].imshow(shown + 1, cmap=cmap, vmin=0, vmax=3)
    for (row, col), value in np.ndenumerate(env.grid):
        label = "S" if (row, col) == env.start else {1: "G", -1: "H"}.get(int(value), "")
        axes[0].text(col - 0.3, row - 0.25, label, ha="center", va="center",
                     weight="bold")
    axes[0].plot([p[1] for p in path], [p[0] for p in path], "k-o", ms=4, lw=1.5)
    for k in np.arange(-0.5, 4):
        axes[0].axhline(k, color="k", lw=0.8)
        axes[0].axvline(k, color="k", lw=0.8)
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    axes[1].bar(np.arange(1, len(rewards) + 1), rewards, color=BLUE)
    axes[1].axhline(0, color="k", lw=0.5)
    axes[1].set_xlabel("step $t+1$")
    axes[1].set_ylabel("reward $R_{t+1}$")
    axes[1].set_title(f"return $G_0$ = {g:.2f}", fontsize=9)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_pathways(save=None):
    """One panel per pathway: hand-written policies on the three toy tasks."""
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.0))
    colors = (GREY, RED, BLUE)
    for (name, policy), c in zip(QUBIT_POLICIES.items(), colors):
        thetas, rewards = qubit_episode(policy)
        axes[0].plot(fidelity(thetas), "-o", ms=3, color=c,
                     label=f"{name}: $G_0$ = {rewards.sum():.2f}")
    axes[0].set_xlabel("pulse number")
    axes[0].set_ylabel("fidelity with $|1\\rangle$")
    axes[0].set_title("quantum technology: state preparation", fontsize=9)
    for (name, policy), c in zip(WELL_POLICIES.items(), colors):
        xs, rewards = double_well_episode(policy)
        axes[1].plot(0.03 * np.arange(len(xs)), xs, color=c, lw=1,
                     label=f"{name}: $G_0$ = {rewards.sum():.2f}")
    axes[1].axhline(0, color="k", lw=0.4, ls=":")
    axes[1].set_xlabel("time")
    axes[1].set_ylabel("coordinate $x$")
    axes[1].set_title("molecular dynamics: crossing a barrier", fontsize=9)
    for (name, policy), c in zip(BALANCE_POLICIES.items(), (RED, BLUE)):
        thetas, rewards = balance_episode(policy)
        axes[2].plot(0.04 * np.arange(len(thetas)), thetas, color=c, lw=1,
                     label=f"{name}: $G_0$ = {rewards.sum():.1f}")
    axes[2].axhline(0.85, color="k", lw=0.4, ls=":")
    axes[2].axhline(-0.85, color="k", lw=0.4, ls=":")
    axes[2].set_xlabel("time")
    axes[2].set_ylabel("body angle $\\theta$")
    axes[2].set_title("robotics and control: balancing in wind", fontsize=9)
    for ax in axes:
        ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


if __name__ == "__main__":
    matplotlib.use("Agg")
    print("One episode from (1.2, 0.6):")
    figure_baselines(save="week1_baselines.pdf")
    print("Mean return on the 256 test starts (standard error), final radius:")
    bank = initial_bank(256, TEST_BANK_SEED)
    for name, policy in POLICIES.items():
        e = evaluate(policy, bank)
        print(f"  {name:20s} {e['mean_return']:.3f} ({e['stderr']:.3f})  {e['final_radius']:.3f}")
    figure_returns(save="week1_returns.pdf")
    print("Values of two deterministic policies:")
    figure_values(save="week1_values.pdf")
    figure_markov(save="week1_markov.pdf")
    figure_gridworld(save="week1_gridworld.pdf")
    figure_pathways(save="week1_pathways.pdf")
    r = np.array([-0.10, -0.05, -0.02])
    print("Returns of the rewards", r, "backwards:", returns_from_rewards(r))

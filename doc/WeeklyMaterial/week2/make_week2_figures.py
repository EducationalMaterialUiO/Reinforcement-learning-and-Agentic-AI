"""Figures of the week 2 lecture (FYS4425/9425, spring 2027).

Run:  python make_week2_figures.py
Writes week2_*.pdf (for the slides) and prints the numbers quoted there.
The plotting functions are also used, verbatim, in week2.ipynb.
"""
import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import gymnasium as gym

from oscillator import (HORIZON, DT, FORCES, TEST_BANK_SEED, POLICIES, rollout,
                        initial_bank, evaluate, feedback_policy, zero_policy)
from dp_gridworld import (GRID, ACTIONS, GAMMA, N_COLS, GOAL, build_model,
                          evaluate_policy_exact, evaluate_policy_iteratively,
                          policy_iteration, value_iteration)
from dp_frozenlake import model_arrays, backward_recursion
from dp_oscillator import (Grid, optimal_values, greedy_policy, action_values,
                           random_policy_value, lqr, quantized_lqr_policy)
from monte_carlo import mc_oscillator, running_mean, mc_control_blackjack

BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 110,
                     "savefig.bbox": "tight"})


def draw_grid_values(ax, v, pi=None, title="", vmin=-0.75, vmax=1.0):
    """Values of the 5 x 5 grid world as colors and numbers, policy as arrows."""
    table = np.ma.masked_where(GRID == -1, v.reshape(GRID.shape))
    ax.imshow(table, cmap="viridis", vmin=vmin, vmax=vmax)
    names = list(ACTIONS)
    for (row, col), kind in np.ndenumerate(GRID):
        s = row * N_COLS + col
        if kind == -1:
            ax.add_patch(plt.Rectangle((col - 0.5, row - 0.5), 1, 1, color="k"))
        elif (row, col) == GOAL:
            ax.text(col, row, "G", ha="center", va="center", weight="bold")
        else:
            ax.text(col, row + 0.28, f"{v[s]:.2f}", ha="center", va="center",
                    fontsize=7, color="w")
            if pi is not None:
                d_row, d_col = ACTIONS[names[pi[s].argmax()]]
                ax.arrow(col - 0.2 * d_col, row - 0.12 - 0.2 * d_row, 0.3 * d_col,
                         0.3 * d_row, head_width=0.14, color="w", lw=1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9)


def figure_gridworld(save=None):
    """Evaluation of the random policy, the optimal values, and convergence."""
    P, R = build_model()
    uniform = np.full(R.shape, 0.25)
    v_random = evaluate_policy_exact(P, R, uniform)
    iterates = evaluate_policy_iteratively(P, R, uniform)
    pi, v_star, history = policy_iteration(P, R)
    _, vi = value_iteration(P, R, tol=1e-12)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3),
                             gridspec_kw={"width_ratios": [1, 1, 1.25]})
    draw_grid_values(axes[0], v_random, title="$v_\\pi$, uniform random policy")
    draw_grid_values(axes[1], v_star, pi, "$v_*$ and a greedy (optimal) policy")
    k = np.arange(len(iterates))
    axes[2].semilogy(k, np.abs(iterates - v_random).max(axis=1), color=BLUE,
                     label="policy evaluation, random policy")
    axes[2].semilogy(np.abs(np.array(vi) - v_star).max(axis=1), "o-", ms=3,
                     color=RED, label="value iteration")
    axes[2].semilogy(k, GAMMA**k, "k:", lw=1, label="$\\gamma^k$")
    axes[2].set_xlim(0, 150)
    axes[2].set_ylim(1e-8, 2)
    axes[2].set_xlabel("sweep $k$")
    axes[2].set_ylabel("$\\max_s|v_k(s)-v(s)|$")
    axes[2].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_frozenlake(save=None):
    """Finite-horizon dynamic programming on the slippery FrozenLake."""
    env = gym.make("FrozenLake-v1", is_slippery=True)
    P, R, terminal = model_arrays(env)
    V, policy = backward_recursion(P, R, 100)
    lake = np.array([list(row) for row in ("SFFF", "FHFH", "FFFH", "HFFG")])
    arrows = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.2),
                             gridspec_kw={"width_ratios": [1, 1, 1.3]})
    for ax, t, title in ((axes[0], 0, "100 steps left"), (axes[1], 96, "4 steps left")):
        ax.imshow(V[t].reshape(4, 4), cmap="viridis", vmin=0, vmax=1)
        for (row, col), kind in np.ndenumerate(lake):
            s = 4 * row + col
            if kind in "HG":
                ax.text(col, row, kind, ha="center", va="center", weight="bold",
                        color="w" if kind == "H" else "k")
                continue
            ax.text(col, row + 0.3, f"{V[t, s]:.2f}", ha="center", va="center",
                    fontsize=7, color="w")
            if V[t, s] > 0:
                d_row, d_col = arrows[policy[t, s]]
                ax.arrow(col - 0.2 * d_col, row - 0.1 - 0.2 * d_row, 0.3 * d_col,
                         0.3 * d_row, head_width=0.13, color="w", lw=1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"$V_t$ and $\\pi_t$, {title}", fontsize=9)
    horizons = np.arange(1, 301)
    long = backward_recursion(P, R, 300)[0]
    axes[2].plot(horizons, long[300 - horizons, 0], color=BLUE)
    axes[2].axvline(100, color=GREY, ls=":", lw=1)
    axes[2].axhline(long[0, 0], color=GREY, ls=":", lw=1)
    axes[2].set_xlabel("steps left, $H-t$")
    axes[2].set_ylabel("probability of reaching G from S")
    print(f"  FrozenLake: V_0(S) = {V[0, 0]:.4f} with 100 steps, {long[0, 0]:.4f} with 300")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_oscillator_dp(grid, V, save=None):
    """Optimal values and the optimal policy early and late in the episode."""
    extent = [-2.5, 2.5, -2.5, 2.5]
    axis = np.linspace(-2.5, 2.5, 301)
    X, Y = np.meshgrid(axis, axis, indexing="ij")
    fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.0))
    im = axes[0].pcolormesh(X, Y, grid.interpolate(V[0], X, Y), cmap="viridis",
                            vmin=-7, vmax=0, shading="auto", rasterized=True)
    cs = axes[0].contour(X, Y, grid.interpolate(V[0], X, Y),
                         levels=[-4, -2, -1, -0.5, -0.2], colors="w", linewidths=0.6)
    axes[0].clabel(cs, fontsize=6, fmt="%g")
    axes[0].add_patch(plt.Rectangle((-1.5, -1), 3, 2, fill=False, ec="w", ls="--", lw=0.8))
    axes[0].set_title("$V_0(x,v)=v_*(x,v,t=0)$", fontsize=9)
    fig.colorbar(im, ax=axes[0], pad=0.02)
    cmap = matplotlib.colors.ListedColormap([RED, "#f0f0f0", BLUE])
    for ax, t in zip(axes[1:], (0, 70, 78)):
        best = action_values(grid, V[t + 1], X, Y).argmax(axis=-1)
        ax.pcolormesh(X, Y, best, cmap=cmap, vmin=0, vmax=2, shading="auto",
                      rasterized=True)
        ax.add_patch(plt.Rectangle((-1.5, -1), 3, 2, fill=False, ec="k", ls="--", lw=0.8))
        ax.set_title(f"optimal force, {HORIZON - t} decisions left", fontsize=9)
    axes[1].text(-2.3, -2.2, "$f=+2$", color="w", fontsize=8)
    axes[1].text(1.2, 2.0, "$f=-2$", color="w", fontsize=8)
    axes[1].text(-0.35, 0.9, "$f=0$", color="k", fontsize=8, rotation=-50)
    for ax in axes:
        ax.set_xlabel("position $x$")
    axes[0].set_ylabel("velocity $v$")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_oscillator_compare(grid, V, save=None):
    """One episode of three controllers, and the ladder of mean returns."""
    bank = initial_bank(256, TEST_BANK_SEED)
    optimal = greedy_policy(grid, V)
    gains, P0 = lqr()
    time = DT * np.arange(HORIZON + 1)
    fig, axes = plt.subplots(1, 4, figsize=(12.0, 2.9),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.35]})
    for name, policy, c in (("No force", zero_policy, YELLOW),
                            ("Quantized feedback", feedback_policy, GREY),
                            ("Dynamic programming", optimal, BLUE)):
        ep = rollout(policy, 1.2, 0.6)
        axes[0].plot(time, ep["x"][:, 0], color=c, label=name)
        axes[1].step(time[:-1], ep["f"][:, 0] + {"No force": 0, "Quantized feedback": 0.06,
                     "Dynamic programming": -0.06}[name], color=c, where="post", lw=1)
        axes[2].plot(time[1:], np.cumsum(ep["r"][:, 0]), color=c)
        print(f"  from (1.2, 0.6): {name:20s} G_0 = {ep['r'].sum():.3f}")
    axes[0].set_ylim(bottom=-1.98)  # space below the trajectories for the legend
    axes[0].legend(frameon=False, fontsize=7)
    for ax, label in zip(axes, ("position $x$", "force $f$", "accumulated reward")):
        ax.set_title(label, fontsize=9)
        ax.set_xlabel("time $t\\,\\Delta t$")
        ax.axhline(0, color="k", lw=0.4)
    ladder = [("uniform random", evaluate(POLICIES["Uniform random"], bank)["mean_return"], GREY),
              ("no force", evaluate(zero_policy, bank)["mean_return"], YELLOW),
              ("feedback $-2x-2v$", evaluate(feedback_policy, bank)["mean_return"], GREY),
              ("PPO network (week 3)", -0.557, GREEN),  # archived 120-batch mean
              ("quantized LQR", evaluate(quantized_lqr_policy(gains), bank)["mean_return"], GREY),
              ("dynamic programming", evaluate(optimal, bank)["mean_return"], BLUE),
              ("LQR, any real force", -np.einsum("ni,ij,nj->n", bank, P0, bank).mean(), RED)]
    for k, (name, value, c) in enumerate(ladder):
        axes[3].barh(k, -value, color=c)
        axes[3].text(-value * 1.08, k, f"{-value:.3f}", va="center", fontsize=7)
        print(f"  ladder: {name:24s} {value:.4f}")
    axes[3].set_yticks(range(len(ladder)))
    axes[3].set_yticklabels([name for name, _, _ in ladder], fontsize=7.5)
    axes[3].set_xscale("log")
    axes[3].set_xlim(0.3, 14)
    axes[3].invert_yaxis()
    axes[3].set_xlabel("mean cost $-G_0$ on the 256 test starts")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_mc_oscillator(save=None):
    """Monte Carlo prediction of one value, against the exact answer."""
    P, c = random_policy_value()
    exact = -(P[0, 0] + c)
    g = mc_oscillator(100_000)
    n = np.arange(1, len(g) + 1)
    estimate = running_mean(g)
    sigma = g.std(ddof=1)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.0))
    axes[0].hist(g, bins=80, color=GREY)
    axes[0].axvline(exact, color=RED, lw=1.2)
    axes[0].set_xlabel("return $G_0$ of one episode from $(1,0)$")
    axes[0].set_ylabel("episodes")
    axes[0].set_title(f"one return: mean {g.mean():.2f}, std {sigma:.2f}", fontsize=9)
    axes[1].semilogx(n, estimate, color=BLUE, lw=1, label="running mean $V_N$")
    axes[1].fill_between(n, exact - 2 * sigma / np.sqrt(n), exact + 2 * sigma / np.sqrt(n),
                         color=BLUE, alpha=0.15, label="exact $\\pm 2\\sigma/\\sqrt{N}$")
    axes[1].axhline(exact, color=RED, lw=1, label=f"exact, {exact:.3f}")
    axes[1].set_ylim(exact - 2.5, exact + 2.5)
    axes[1].set_xlabel("number of episodes $N$")
    axes[1].legend(frameon=False, fontsize=7.5)
    axes[2].loglog(n, np.abs(estimate - exact), color=BLUE, lw=0.8, label="$|V_N-v_\\pi|$")
    axes[2].loglog(n, sigma / np.sqrt(n), "k--", lw=1, label="$\\sigma/\\sqrt{N}$")
    axes[2].set_xlabel("number of episodes $N$")
    axes[2].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_blackjack(q, save=None):
    """Greedy policy and its value from the Monte Carlo action values."""
    fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.0))
    cmap = matplotlib.colors.ListedColormap(["#f0f0f0", BLUE])
    for k, ace in enumerate((0, 1)):
        table = q[12:22, 1:11, ace]                    # player 12..21, dealer 1..10
        axes[2 * k].imshow(table.argmax(axis=-1), origin="lower", cmap=cmap,
                           extent=[0.5, 10.5, 11.5, 21.5], aspect="auto")
        axes[2 * k].set_title(("usable ace" if ace else "no usable ace")
                              + ": blue = hit", fontsize=9)
        im = axes[2 * k + 1].imshow(table.max(axis=-1), origin="lower", cmap="viridis",
                                    vmin=-1, vmax=1, extent=[0.5, 10.5, 11.5, 21.5],
                                    aspect="auto")
        axes[2 * k + 1].set_title("$\\max_a Q(s,a)$", fontsize=9)
    for ax in axes:
        ax.set_xlabel("dealer shows (1 = ace)")
        ax.set_xticks(range(1, 11))
        ax.set_yticks(range(12, 22))
    axes[0].set_ylabel("player sum")
    fig.colorbar(im, ax=axes[3], pad=0.02)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


if __name__ == "__main__":
    matplotlib.use("Agg")
    figure_gridworld(save="week2_gridworld.pdf")
    figure_frozenlake(save="week2_frozenlake.pdf")
    grid = Grid(321)
    V = optimal_values(grid)
    figure_oscillator_dp(grid, V, save="week2_oscillator_dp.pdf")
    figure_oscillator_compare(grid, V, save="week2_oscillator_compare.pdf")
    figure_mc_oscillator(save="week2_mc_oscillator.pdf")
    if os.path.exists("blackjack_q.npz"):
        q = np.load("blackjack_q.npz")["q"]
    else:
        q = mc_control_blackjack(gym.make("Blackjack-v1"))[1]
    figure_blackjack(q, save="week2_blackjack.pdf")

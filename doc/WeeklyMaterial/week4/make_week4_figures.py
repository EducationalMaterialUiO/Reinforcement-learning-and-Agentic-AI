"""Experiments and figures of the week 4 lecture (FYS4425/9425, spring 2027).

Run:  python make_week4_figures.py
Runs all experiments (about eight minutes on one core), writes week4_*.pdf
for the slides and prints the numbers quoted there.  The same functions are
used, verbatim, in week4.ipynb.
"""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import gymnasium as gym

from oscillator import TEST_BANK_SEED, initial_bank, evaluate
from dp_oscillator import Grid, optimal_values, action_values
from td_prediction import FastLake, mc_update, td_update, learning_curve, nstep_scan
from td_control import td_control, greedy_path
from td_oscillator import cell, q_learning, table_policy
from tabular import train_table, evaluate_rule
from qubit import QubitPulseEnv
from ppo import Config, train, evaluate_network

BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 110,
                     "savefig.bbox": "tight"})


def figure_prediction(save=None):
    """Monte Carlo against TD(0) and n-step TD on the slippery FrozenLake."""
    lake = FastLake()
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.2))
    episodes = np.arange(1, 2001)
    for name, update, alpha, color, ls in (("Monte Carlo, $\\alpha=0.01$", mc_update, 0.01, RED, "-"),
                                           ("Monte Carlo, $\\alpha=0.05$", mc_update, 0.05, RED, "--"),
                                           ("TD(0), $\\alpha=0.02$", td_update, 0.02, BLUE, "-"),
                                           ("TD(0), $\\alpha=0.1$", td_update, 0.1, BLUE, "--")):
        axes[0].loglog(episodes, learning_curve(lake, update, alpha), color=color, ls=ls,
                       lw=1.2, label=name)
    axes[0].set_xlabel("episodes")
    axes[0].set_ylabel("RMS error of $V$ over the states")
    axes[0].legend(frameon=False, fontsize=7.5)
    ns, alphas = (1, 2, 4, 8, 1000), (0.01, 0.02, 0.05, 0.1, 0.2)
    table = nstep_scan(lake, ns, alphas)
    for n, row, color in zip(ns, table, (BLUE, GREEN, YELLOW, GREY, RED)):
        axes[1].semilogx(alphas, row, "o-", ms=3, color=color,
                         label="Monte Carlo" if n == 1000 else f"$n$ = {n}")
    axes[1].set_xlabel("step size $\\alpha$")
    axes[1].set_ylabel("mean RMS error, first 500 episodes")
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_cliff(runs=20, save=None):
    """SARSA, Q-learning and Expected SARSA on CliffWalking."""
    env = gym.make("CliffWalking-v1")
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.0), gridspec_kw={"width_ratios": [1, 1.25]})
    axes[1].add_patch(plt.Rectangle((0.5, 2.5), 10, 1, color="k"))
    axes[1].text(5.5, 3, "the cliff", color="w", ha="center", va="center", fontsize=8)
    axes[1].text(0, 3, "S", ha="center", va="center", weight="bold")
    axes[1].text(11, 3, "G", ha="center", va="center", weight="bold")
    for k, (method, color) in enumerate((("sarsa", BLUE), ("q-learning", RED),
                                         ("expected sarsa", GREEN))):
        rewards = np.array([td_control(env, method, seed=run)[1] for run in range(runs)])
        smooth = np.convolve(rewards.mean(axis=0), np.ones(10) / 10, mode="valid")
        Q, _ = td_control(env, method, seed=0)
        path, total = greedy_path(env, Q)
        label = {"sarsa": "SARSA", "q-learning": "Q-learning",
                 "expected sarsa": "Expected SARSA"}[method]
        axes[0].plot(np.arange(10, 501), smooth, color=color, lw=1.2, label=label)
        rows, cols = np.divmod(np.array(path), 12)
        axes[1].plot(cols + 0.08 * (k - 1), rows + 0.08 * (k - 1), "-o", ms=2.5, color=color,
                     lw=1.5, label=f"{label}: greedy path, {total:.0f}")
        print(f"  {label:15s} reward per episode during learning (episodes 401-500):"
              f" {rewards[:, 400:].mean():.1f};  greedy path {total:.0f}")
    axes[0].set_ylim(-110, 0)
    axes[0].set_xlabel("episode")
    axes[0].set_ylabel("sum of rewards in the episode\n(mean of 20 runs, smoothed)")
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    axes[1].set_xlim(-0.5, 11.5)
    axes[1].set_ylim(3.5, -0.5)
    axes[1].set_xticks(np.arange(-0.5, 12), minor=True)
    axes[1].set_yticks(np.arange(-0.5, 4), minor=True)
    axes[1].grid(which="minor", color=GREY, lw=0.4)
    axes[1].tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    axes[1].legend(frameon=False, fontsize=7.5, loc="upper center", ncol=3,
                   bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def oscillator_tables(sizes=(11, 21, 41, 81), marks=(1024, 4096, 16384, 65536), seeds=(0, 1, 2)):
    """Q-learning for every table size; returns the mean test return at the
    marks [size, mark] and the final table of the first seed for each size."""
    bank = initial_bank(256, TEST_BANK_SEED)
    scores, tables = np.zeros((len(sizes), len(marks))), {}
    for k, n in enumerate(sizes):
        for seed in seeds:
            Q, saved = q_learning(n, marks[-1], seed=seed, checkpoints=marks)
            scores[k] += [evaluate(table_policy(Qc), bank)["mean_return"] / len(seeds)
                          for _, Qc in saved]
            tables.setdefault(n, Q)
    return scores, tables


def figure_oscillator(sizes, marks, scores, tables, save=None):
    """Tabular Q-learning for the oscillator: cost against data, and policies."""
    grid = Grid(321)
    V = optimal_values(grid)
    axis = np.linspace(-2.5, 2.5, 251)
    X, Y = np.meshgrid(axis, axis, indexing="ij")
    cmap = matplotlib.colors.ListedColormap([RED, "#f0f0f0", BLUE])
    fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.0))
    for n, row, color in zip(sizes, scores, (GREY, BLUE, GREEN, YELLOW)):
        axes[0].loglog(marks, -row, "o-", ms=3, color=color, label=f"{n} x {n} cells")
    axes[0].loglog([3840, 19200], [0.557, 0.492], "s--", ms=4, color=RED,
                   label="PPO network (week 3)")
    axes[0].axhline(0.478, color="k", lw=0.8)
    axes[0].text(1100, 0.44, "grid DP (week 2)", fontsize=7)
    axes[0].set_ylim(0.4, 6)
    axes[0].set_xlabel("training episodes")
    axes[0].set_ylabel("mean cost $-G_0$ on the test starts")
    axes[0].legend(frameon=False, fontsize=7)
    for ax, n in zip(axes[1:3], (21, 81)):
        i, j = cell(X, Y, n)
        ax.pcolormesh(X, Y, tables[n][i, j].argmax(-1), cmap=cmap, vmin=0, vmax=2,
                      shading="auto", rasterized=True)
        ax.set_title(f"Q-learning, {n} x {n} cells", fontsize=9)
    axes[3].pcolormesh(X, Y, action_values(grid, V[1], X, Y).argmax(-1), cmap=cmap, vmin=0,
                       vmax=2, shading="auto", rasterized=True)
    axes[3].set_title("dynamic programming, $t=0$", fontsize=9)
    for ax in axes[1:]:
        ax.add_patch(plt.Rectangle((-1.5, -1), 3, 2, fill=False, ec="k", ls="--", lw=0.8))
        ax.set_xlabel("position $x$")
    axes[1].set_ylabel("velocity $v$")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def qubit_experiment(seeds=range(5)):
    """Greedy fidelity and training curves for the method/reward pairs."""
    settings = (("Monte Carlo, terminal reward", "mc", "terminal"),
                ("Monte Carlo, shaped reward", "mc", "shaped"),
                ("SARSA, shaped reward", "sarsa", "shaped"),
                ("Q-learning, shaped reward", "q-learning", "shaped"),
                ("Q-learning, terminal reward", "q-learning", "terminal"))
    results = {}
    for name, method, mode in settings:
        fidelities, curves, returns = [], [], []
        for seed in seeds:
            env = QubitPulseEnv(reward_mode=mode, seed=seed)
            Q, during = train_table(env, method, seed=seed + 1)
            f, _, g = evaluate_rule(env, lambda s: int(np.argmax(Q[s])))
            fidelities.append(f)
            returns.append(g)
            curves.append(during)
        results[name] = (np.array(fidelities), np.mean(curves, axis=0))
        print(f"  {name:30s} fidelity {np.mean(fidelities):.4f} +/- {np.std(fidelities, ddof=1):.4f}  return {np.mean(returns):.4f}")
    return results


def figure_qubit(results, save=None):
    """Learning curves and final fidelities for the qubit inversion."""
    colors = dict(zip(results, (RED, YELLOW, BLUE, GREEN, GREY)))
    open_loop = evaluate_rule(QubitPulseEnv(), lambda s: 1 if s[0] < 6 else 0)[0]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.1), gridspec_kw={"width_ratios": [1.2, 1]})
    for name, (fidelities, curve) in results.items():
        smooth = np.convolve(curve, np.ones(50) / 50, mode="valid")
        axes[0].plot(np.arange(50, 2501), smooth, color=colors[name], lw=1.1, label=name)
    axes[0].axhline(open_loop, color="k", lw=0.8, ls=":")
    axes[0].set_xlabel("training episode")
    axes[0].set_ylabel("final fidelity while learning\n(5 seeds, smoothed)")
    axes[0].legend(frameon=False, fontsize=7)
    names = list(results)
    for k, name in enumerate(names):
        fidelities = results[name][0]
        axes[1].barh(k, 1 - fidelities.mean(), color=colors[name])
        axes[1].plot(1 - fidelities, np.full(len(fidelities), k), "k|", ms=6)
    axes[1].barh(len(names), 1 - open_loop, color="k")
    axes[1].set_yticks(range(len(names) + 1))
    axes[1].set_yticklabels(names + ["six pulses $+x$, no learning"], fontsize=7.5)
    axes[1].set_xscale("log")
    axes[1].invert_yaxis()
    axes[1].set_xlabel("infidelity $1-F$ of the greedy policy")
    print(f"  six pulses +x, then wait: fidelity {open_loop:.4f}")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def gae_experiment(lams=(0.0, 0.5, 0.8, 0.9, 0.95, 1.0), seeds=(7, 19, 42)):
    """PPO of week 3 with the advantage estimate GAE(lambda), 120 batches."""
    bank = initial_bank(256, TEST_BANK_SEED)
    results = {}
    for lam in lams:
        scores, curves = [], []
        for seed in seeds:
            model, history = train("ppo", seed, Config(lam=lam), verbose=False)
            scores.append(evaluate_network(model, bank)["mean_return"])
            curves.append([-row["validation_return"] for row in history
                           if "validation_return" in row])
        results[lam] = (np.array(scores), np.mean(curves, axis=0))
        print(f"  lambda = {lam:4.2f}:  mean test return {np.mean(scores):8.3f}"
              f"   seeds: {np.round(scores, 3)}", flush=True)
    return results


def figure_gae(results, save=None):
    """The network of week 3 with n-step ideas in its advantage estimate."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    lams = list(results)
    for lam in lams:
        axes[0].semilogy(np.full(len(results[lam][0]), lam), -results[lam][0], "o", ms=4, color=BLUE)
    axes[0].axhline(0.478, color="k", lw=0.8)
    axes[0].text(0.02, 0.43, "grid DP", fontsize=7)
    axes[0].set_xlabel("$\\lambda$  (0: one-step TD error,  1: complete return)")
    axes[0].set_ylabel("test cost per seed")
    transitions = 2.56 * 5 * np.arange(len(results[lams[0]][1]))
    for lam, color in zip((0.5, 0.8, 0.9, 0.95, 1.0), (GREY, YELLOW, GREEN, BLUE, RED)):
        axes[1].semilogy(transitions, results[lam][1], color=color, lw=1.2,
                         label=f"$\\lambda$ = {lam}")
    axes[1].set_xlabel("training transitions (thousands)")
    axes[1].set_ylabel("mean cost on the validation starts")
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


if __name__ == "__main__":
    matplotlib.use("Agg")
    figure_prediction(save="week4_prediction.pdf")
    print("CliffWalking:")
    figure_cliff(save="week4_cliff.pdf")
    sizes, marks = (11, 21, 41, 81), (1024, 4096, 16384, 65536)
    scores, tables = oscillator_tables(sizes, marks)
    print("Oscillator, tabular Q-learning, mean test return (3 seeds):")
    print("  cells    " + "  ".join(f"{m:7d}" for m in marks) + "  episodes")
    for n, row in zip(sizes, scores):
        print(f"  {n:3d}^2   " + "  ".join(f"{s:7.3f}" for s in row))
    figure_oscillator(sizes, marks, scores, tables, save="week4_oscillator.pdf")
    print("Qubit inversion, greedy fidelity (5 seeds):")
    figure_qubit(qubit_experiment(), save="week4_qubit.pdf")
    print("PPO with GAE(lambda), 120 batches:")
    figure_gae(gae_experiment(), save="week4_gae.pdf")

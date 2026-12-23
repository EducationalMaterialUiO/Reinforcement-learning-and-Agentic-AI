"""Experiments and figures of the week 6 lecture (FYS4425/9425, spring 2027).

Run:  python make_week6_figures.py
Runs all experiments (about nine minutes on two cores), writes week6_*.pdf
for the slides and prints the numbers quoted there.  The same functions are
used, verbatim, in week6.ipynb, there with one seed instead of three.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import pickle

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import torch

from oscillator import HORIZON, FORCES, TEST_BANK_SEED, step, initial_bank
from dp_oscillator import Grid, optimal_values, action_values, lqr
from linear_fa import FEATURES, limits, sgd_prediction, update_footprint
from divergence import two_state, baird, baird_sampled
from ppo import Config
from continuous_ppo import GaussianActorCritic, train_gaussian, evaluate_gaussian
from continuous_ppo import lqr_return, optimum_with_forces
from qubit_network import train_qubit, evaluate_pulses, pulse_network_policy
from qubit_network import no_pulse_policy, random_pulse_policy, myopic_policy

BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 110,
                     "savefig.bbox": "tight"})


def _packed(function, job):
    # Return ordinary bytes so PyTorch does not need a shared-memory daemon
    # to transfer state_dict tensors from the worker to the parent.
    return pickle.dumps(function(job), protocol=pickle.HIGHEST_PROTOCOL)


def run_many(function, jobs, workers):
    if workers == 1:
        return [function(job) for job in jobs]
    with ProcessPoolExecutor(workers) as pool:
        return [pickle.loads(data) for data in pool.map(partial(_packed, function), jobs)]


def experiment_limits(episodes=(100, 1000, 4000)):
    """Three batch solutions for every feature map and several sizes of the data."""
    return {name: [limits(name, n) for n in episodes] for name in FEATURES}


def print_limits(table, episodes=(100, 1000, 4000)):
    print("RMS error on the test states of the three batch solutions:")
    print(f"  {'features':10s} {'d':>4s} {'episodes':>9s} {'best fit':>9s}"
          f" {'Monte Carlo':>12s} {'TD fixed point':>15s}")
    for name, rows in table.items():
        for n, e in zip(episodes, rows):
            print(f"  {name:10s} {e['d']:4d} {n:9d} {e['best']:9.3f} {e['mc']:12.3f}"
                  f" {e['td']:15.3f}")


def figure_features(save=None):
    """One update at one state: where else does the estimate change?"""
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.1), sharey=True)
    for ax, (name, title) in zip(axes, (("table", "(a) table, $11\\times11$ cells"),
                                        ("rbf", "(b) radial basis functions"),
                                        ("quadratic", "(c) quadratic features"))):
        X, V, change = update_footprint(name)
        mesh = ax.pcolormesh(X, V, change, cmap="RdBu_r", vmin=-1, vmax=1, shading="auto",
                             rasterized=True)
        ax.plot([1.0], [0.0], "k+", ms=9, mew=1.5)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("position $x$")
    axes[0].set_ylabel("velocity $v$")
    fig.colorbar(mesh, ax=axes, fraction=0.025, pad=0.02,
                 label="change of $\\hat v$ (1 at the updated state)")
    if save:
        fig.savefig(save)
    return fig


def figure_linear(table, save=None, episodes=(100, 1000, 4000)):
    """(a) three batch solutions for each feature map; (b) learning with a step
    size for the radial basis functions."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.2))
    for name, color in (("table", YELLOW), ("rbf", GREEN), ("quadratic", BLUE)):
        rows = table[name]
        axes[0].plot(episodes, [e["mc"] for e in rows], "o-", color=color, ms=3, lw=1.2,
                     label=f"{name}, $d$ = {rows[0]['d']}")
        axes[0].plot(episodes, [e["td"] for e in rows], "s--", color=color, ms=3, lw=1.2)
        axes[0].plot(episodes, [e["best"] for e in rows], ":", color=color, lw=1.0)
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlim(80, 30000)
    axes[0].set_xlabel("episodes in the data set")
    axes[0].set_ylabel("RMS error on the test states")
    axes[0].set_title("(a) Monte Carlo (solid), TD fixed point (dashed), best fit (dotted)",
                      fontsize=8)
    axes[0].legend(frameon=False, fontsize=7.5, loc="center right")
    episodes_axis = 50 * np.arange(41)
    for label, target, alpha, decay, color, ls in (
            ("Monte Carlo, $\\alpha=0.03$", "mc", 0.03, None, RED, "-"),
            ("Monte Carlo, decreasing $\\alpha$", "mc", 0.1, 50, RED, "--"),
            ("TD(0), $\\alpha=0.1$", "td", 0.1, None, BLUE, "-"),
            ("TD(0), decreasing $\\alpha$", "td", 0.5, 50, BLUE, "--")):
        e = sgd_prediction("rbf", target, alpha, decay)
        axes[1].plot(episodes_axis[1:], e[1:], color=color, ls=ls, lw=1.1, label=label)
        print(f"  rbf, {label.replace('$', '').replace(chr(92) + 'alpha', 'alpha'):32s}"
              f" after 500, 1000, 2000 episodes: {e[10]:.3f} {e[20]:.3f} {e[40]:.3f}")
    e2000 = limits("rbf", 2000)
    for key, color in (("mc", RED), ("td", BLUE)):
        axes[1].axhline(e2000[key], color=color, lw=0.7, ls=":")
    print(f"  rbf, batch references for the same 2000 episodes: Monte Carlo {e2000['mc']:.3f},"
          f" TD fixed point {e2000['td']:.3f}, best fit {e2000['best']:.3f}")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("episodes")
    axes[1].set_title("(b) normalized steps and batch references (dotted)", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


# ----------------------------------------------------------- 2. divergence
def figure_divergence(save=None):
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.0))
    for gamma, color in ((0.4, GREEN), (0.5, GREY), (0.9, RED)):
        axes[0].plot(two_state(gamma), color=color, lw=1.3, label=f"$\\gamma$ = {gamma}")
    axes[0].plot(two_state(0.9, on_policy=True), color=BLUE, lw=1.3, ls="--",
                 label="$\\gamma$ = 0.9, both states updated")
    axes[0].set_yscale("log"); axes[0].set_ylim(1e-10, 1e2)
    axes[0].set_xlabel("iterations (one or two updates)"); axes[0].set_ylabel("weight $w$")
    axes[0].set_title("(a) two states, one weight", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5)
    h = baird()
    for k in range(8):
        axes[1].plot(h[:, k], color=RED if k < 6 else (YELLOW if k == 6 else BLUE), lw=1.0,
                     label={0: "$w_1,\\dots,w_6$", 6: "$w_7$", 7: "$w_8$"}.get(k))
    axes[1].plot(baird(distribution="target")[:, 6], color=GREY, lw=1.0, ls="--",
                 label="$w_7$, data from the target policy")
    axes[1].set_xlabel("steps"); axes[1].set_ylabel("weights")
    axes[1].set_title("(b) Baird's counterexample, expected updates", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


# ------------------------------------------------- 3. a continuous force
def continuous_job(job):
    seed, updates = job
    model, history = train_gaussian(seed, Config(updates=updates), verbose=False)
    bank = initial_bank(256, TEST_BANK_SEED)
    return dict(history=history, weights=model.state_dict(),
                greedy=evaluate_gaussian(model, bank, True)["mean_return"],
                sampled=evaluate_gaussian(model, bank, False)["mean_return"])


def experiment_continuous(seeds=(7, 19, 42), updates=600, workers=2):
    return run_many(continuous_job, [(seed, updates) for seed in seeds], workers)


def continuous_references(numbers=(3, 5, 9, 17, 33)):
    """Returns on the test starts and on the validation starts."""
    test, validation = initial_bank(256, TEST_BANK_SEED), initial_bank(128, 12001)
    refs = {"LQR, any force": (lqr_return(test), lqr_return(validation)),
            "LQR, clipped": (lqr_return(test, 2.0), lqr_return(validation, 2.0))}
    grid = Grid()
    for n in numbers:
        refs[n] = (optimum_with_forces(n, test, grid),
                   optimum_with_forces(n, validation, grid))
    return refs


def figure_continuous(runs, refs, save=None, start=(1.2, 0.6)):
    """(a) learning curves; (b) the force along one episode."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.2))
    curves = []
    for run in runs:
        rows = [row for row in run["history"] if "validation_return" in row]
        t = np.array([row["transitions"] for row in rows])
        r = np.array([row["validation_return"] for row in rows])
        axes[0].plot(t[1:], -r[1:], color=BLUE, lw=0.6, alpha=0.5)
        curves.append(r)
    axes[0].plot(t[1:], -np.mean(curves, axis=0)[1:], color=BLUE, lw=1.6,
                 label="PPO, Gaussian policy (mean force)")
    finest = max(k for k in refs if isinstance(k, int))
    for key, label, ls in ((3, "grid DP with three forces", "--"),
                           (finest, f"grid DP with {finest} forces", "-"),
                           ("LQR, any force", "LQR without a bound on the force", ":")):
        axes[0].axhline(-refs[key][1], color=GREY, ls=ls, lw=0.9, label=label)
    axes[0].set_xscale("log"); axes[0].set_ylim(0.40, 0.75)
    axes[0].set_xlabel("transitions")
    axes[0].set_ylabel("mean cost $-G_0$, validation starts")
    axes[0].set_title("(a) training with a continuous force", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5)
    # (b) one episode from the same start with three controllers
    model = GaussianActorCritic()
    model.load_state_dict(runs[0]["weights"])
    bank = np.array([start], dtype=np.float32)
    trace = evaluate_gaussian(model, bank, trace=True)
    time = 0.1 * np.arange(HORIZON)
    grid = Grid()
    V = optimal_values(grid)
    gains, _ = lqr()
    x3, v3, xl, vl, f3, fl = start[0], start[1], start[0], start[1], [], []
    for t in range(HORIZON):
        f3.append(FORCES[action_values(grid, V[t + 1], np.array([x3]), np.array([v3])).argmax()])
        x3, v3, _ = step(x3, v3, f3[-1])
        fl.append(float(np.clip(-(gains[t, 0] * xl + gains[t, 1] * vl), -2, 2)))
        xl, vl, _ = step(xl, vl, fl[-1])
    axes[1].step(time, f3, where="post", color=GREY, lw=0.9, label="grid DP with three forces")
    axes[1].step(time, fl, where="post", color=RED, lw=1.2, label="LQR, clipped")
    axes[1].step(time, trace["f"][:, 0], where="post", color=BLUE, lw=1.2,
                 label="PPO, mean force")
    axes[1].set_xlim(0, 5)
    axes[1].set_xlabel("time"); axes[1].set_ylabel("force $f$")
    axes[1].set_title(f"(b) the force from the start $(x,v)=({start[0]},{start[1]})$",
                      fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


# ---------------------------------------------------------- 4. the qubit
def qubit_job(job):
    mode, seed, updates = job
    config = Config(n_episodes=256, updates=updates, hidden=64, lr=1e-3)
    model, history = train_qubit(seed, mode, config, verbose=False)
    e = evaluate_pulses(pulse_network_policy(model))
    down = np.tile([0.0, 0.0, -1.0], (4096, 1))
    return dict(mode=mode, seed=seed, updates=updates, weights=model.state_dict(),
                training=np.array([row["fidelity"] for row in history]),
                fidelity=e["fidelity"], pulses=e["pulses"], mean_return=e["mean_return"],
                all=e["all"],
                targets=e["targets"],
                inversion=evaluate_pulses(pulse_network_policy(model), targets=down)["fidelity"])


def experiment_qubit(seeds=(0, 1, 2), updates=300, long_run=1000, workers=2):
    jobs = [(mode, seed, updates) for mode in ("shaped", "terminal") for seed in seeds]
    if long_run:
        jobs.append(("shaped", seeds[0], long_run))
    return run_many(qubit_job, jobs, workers)


def print_qubit(runs):
    print("4096 random targets, mean fidelity, active pulses and mean return")
    for name, policy in (("no pulse", no_pulse_policy), ("random pulses", random_pulse_policy),
                         ("one step ahead", myopic_policy)):
        e = evaluate_pulses(policy)
        print(f"  {name:28s} {e['fidelity']:.4f} ({e['stderr']:.4f})   {e['pulses']:.1f}"
              f"   return {e['mean_return']:.4f}")
    for mode, updates in sorted({(r["mode"], r["updates"]) for r in runs}):
        group = [r for r in runs if (r["mode"], r["updates"]) == (mode, updates)]
        f = np.array([r["fidelity"] for r in group])
        print(f"  PPO, {mode:8s} {updates:4d} batches  {f.mean():.4f}  ("
              + ", ".join(f"{x:.4f}" for x in f) + f")   {np.mean([r['pulses'] for r in group]):.1f}"
              f"   return {np.mean([r['mean_return'] for r in group]):.4f}"
              f"   target |1>: {np.mean([r['inversion'] for r in group]):.4f}")
    down = np.tile([0.0, 0.0, -1.0], (4096, 1))
    print(f"  one step ahead, target |1>: {evaluate_pulses(myopic_policy, targets=down)['fidelity']:.4f}")


def figure_qubit(runs, save=None):
    """(a) infidelity during training; (b) infidelity against the polar
    angle of the target."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.2))
    myopic = evaluate_pulses(myopic_policy)
    smooth = lambda a: np.convolve(a, np.ones(10) / 10, mode="valid")
    for mode, color in (("shaped", BLUE), ("terminal", RED)):
        group = [r for r in runs if r["mode"] == mode and r["updates"] <= 300]
        for r in group:
            axes[0].plot(256 * np.arange(10, len(r["training"]) + 1), 1 - smooth(r["training"]),
                         color=color, lw=0.5, alpha=0.4)
        mean = np.mean([r["training"] for r in group], axis=0)
        axes[0].plot(256 * np.arange(10, len(mean) + 1), 1 - smooth(mean), color=color, lw=1.5,
                     label=f"PPO, {mode} reward")
    for r in runs:
        if r["updates"] > 300:
            axes[0].plot(256 * np.arange(10, len(r["training"]) + 1), 1 - smooth(r["training"]),
                         color=BLUE, lw=1.0, ls="--", label=f"PPO, shaped, {r['updates']} batches")
    axes[0].axhline(myopic["infidelity"], color=GREY, lw=0.9, label="one step ahead (with the model)")
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel("training episodes")
    axes[0].set_ylabel("infidelity $1-F$ of the sampled policy")
    axes[0].set_title("(a) training", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5)
    edges = np.linspace(0, np.pi, 13)
    centers = 0.5 * (edges[1:] + edges[:-1])
    best = max((r for r in runs if r["mode"] == "shaped"), key=lambda r: r["updates"])
    for name, e, color in (("one step ahead", myopic, GREY),
                           (f"PPO, shaped, {best['updates']} batches", best, BLUE)):
        theta = np.arccos(np.clip(e["targets"][:, 2], -1, 1))
        which = np.digitize(theta, edges[1:-1])
        axes[1].plot(np.degrees(centers), [1 - e["all"][which == k].mean() for k in range(12)],
                     "o-", ms=3, color=color, lw=1.2, label=name)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("polar angle of the target (degrees); the start is at 0")
    axes[1].set_ylabel("infidelity $1-F$")
    axes[1].set_title("(b) where on the sphere", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


if __name__ == "__main__":
    table = experiment_limits()
    print_limits(table)
    figure_features("week6_features.pdf")
    figure_linear(table, "week6_linear.pdf")
    figure_divergence("week6_divergence.pdf")
    refs = continuous_references()
    print("A continuous force: returns on the test starts and the validation starts")
    for key, (a, b) in refs.items():
        name = key if isinstance(key, str) else f"grid DP with {key:2d} forces"
        print(f"  {name:24s} {a:.3f}  {b:.3f}")
    runs = experiment_continuous()
    for name in ("greedy", "sampled"):
        r = np.array([run[name] for run in runs])
        print(f"  PPO, Gaussian policy, 600 batches, {name:8s} {r.mean():.3f}  ("
              + ", ".join(f"{x:.3f}" for x in r) + ")")
    for k in (20, 120, 600):
        r = [run["history"][k]["validation_return"] for run in runs]
        s = [run["history"][k]["sigma"] for run in runs]
        print(f"  after {k:3d} batches: validation {np.mean(r):.3f}, sigma {np.mean(s):.3f}")
    figure_continuous(runs, refs, "week6_continuous.pdf")
    qubit_runs = experiment_qubit()
    print_qubit(qubit_runs)
    figure_qubit(qubit_runs, "week6_qubit.pdf")

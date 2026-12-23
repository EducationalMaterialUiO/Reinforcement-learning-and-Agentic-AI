"""Experiments and figures of the week 9 lecture (FYS4425/9425, spring 2027).

Run:  python make_week9_figures.py
Runs all experiments (about one minute on two cores), writes week9_*.pdf
for the slides and prints the numbers quoted there.  The same functions are
used, verbatim, in week9.ipynb, there with smaller samples.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from circuits import breadth_first, q_learning, key
from pulses import (PLAIN, CORPSE, DELTA_MAX, gate_fidelity, infidelity, train_pulse, random_start,
                    direct_optimum, describe)
from qec import NOISE_LEVELS, run_decoder, train_decoder, table_row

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


# ------------------------------------------------------------ 1. circuits
def circuit_job(job):
    """Q-learning for one target state: (distance, length of the greedy circuit)."""
    target, distance, episodes, seed = job
    return distance, int(q_learning(target, episodes=episodes, seed=seed)[1][-1])


def experiment_circuits(per_distance=8, episodes=4000, workers=2, seed=0):
    """Q-learning for random targets at every distance from |000>.  Returns
    the breadth-first table and, per distance, the greedy circuit lengths."""
    table, states = breadth_first()
    rng = np.random.default_rng(seed)
    jobs = []
    for distance in range(1, 11):
        keys = [k for k in table if table[k][0] == distance]
        for i in rng.choice(len(keys), min(per_distance, len(keys)), replace=False):
            jobs.append((states[keys[i]], distance, episodes, len(jobs)))
    lengths = {d: [] for d in range(1, 11)}
    for distance, length in run_many(circuit_job, jobs, workers):
        lengths[distance].append(length)
    return table, lengths


def print_circuits(lengths):
    print("Q-learning by distance of the target: targets, optimal circuit found, a longer")
    print("circuit found, target not reached by the greedy policy")
    for d, found in lengths.items():
        found = np.array(found)
        print(f"  distance {d:2d}: {len(found):2d} {np.sum(found == d):2d} "
              f"{np.sum(found > d):2d} {np.sum(found == 0):2d}")


def figure_circuits(table, lengths, save=None):
    """(a) how many states need how many gates; (b) what Q-learning finds."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    counts = np.bincount([d for d, _, _ in table.values()])
    axes[0].bar(range(len(counts)), counts, color=BLUE, width=0.7)
    for d, c in enumerate(counts):
        axes[0].text(d, c + 6, str(c), ha="center", fontsize=7.5)
    axes[0].set_xlabel("gates in the shortest circuit from $|000\\rangle$")
    axes[0].set_ylabel("number of states")
    axes[0].set_title(f"(a) all {len(table)} reachable states, by breadth-first search", fontsize=9)
    distances = np.array(list(lengths))
    share = lambda test: np.array([np.mean([test(x, d) for x in lengths[d]]) for d in distances])
    optimal, longer = share(lambda x, d: x == d), share(lambda x, d: x > d)
    axes[1].bar(distances, optimal, color=BLUE, width=0.7, label="optimal circuit")
    axes[1].bar(distances, longer, bottom=optimal, color=YELLOW, width=0.7, label="longer circuit")
    axes[1].bar(distances, 1 - optimal - longer, bottom=optimal + longer, color=RED, width=0.7,
                label="target not reached")
    axes[1].set_xlabel("gates in the shortest circuit to the target")
    axes[1].set_ylabel("share of targets")
    axes[1].set_title("(b) tabular Q-learning, 4000 episodes per target", fontsize=9)
    axes[1].set_ylim(0, 1.18)
    axes[1].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axes[1].legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


# ------------------------------------------------------------ 2. pulses
def experiment_pulses(starts=12, updates=600):
    """Policy gradient with randomized detuning from random starting pulses.
    Returns the final pulses and the infidelity of mu during training."""
    pulses, curves = [], []
    for s in range(starts):
        mu, history = train_pulse("randomized", updates, start=random_start(s), seed=s)
        pulses.append(mu)
        curves.append([infidelity(random_start(s))] +
                      [infidelity(m) for m in history[9::10]])
    return np.array(pulses), np.array(curves)


def figure_pulses(pulses, curves, best=None, save=None):
    """(a) training from random starts; (b) infidelity against the detuning."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    final = np.array([infidelity(p) for p in pulses])
    updates = 10 * np.arange(curves.shape[1])
    for curve, value in zip(curves, final):
        axes[0].semilogy(updates, curve, color=BLUE if value < 0.005 else GREY,
                         lw=1.3 if value < 0.005 else 0.7)
    axes[0].axhline(infidelity(PLAIN), color=RED, lw=1.0, ls="--")
    axes[0].axhline(infidelity(CORPSE), color=GREEN, lw=1.0, ls="--")
    axes[0].text(updates[-1], infidelity(PLAIN) * 1.15, "plain pulse", color=RED, fontsize=7.5, ha="right")
    axes[0].text(updates[-1], infidelity(CORPSE) * 0.62, "CORPSE", color=GREEN, fontsize=7.5, ha="right")
    axes[0].set_xlabel("update (16 pulses each)")
    axes[0].set_ylabel("infidelity, averaged over detunings")
    axes[0].set_title(f"(a) policy gradient from {len(pulses)} random pulses", fontsize=9)
    delta = np.linspace(-0.45, 0.45, 181)
    learned = pulses[int(final.argmin())]
    curves_b = [("plain pulse", PLAIN, RED, "-"), ("CORPSE", CORPSE, GREEN, "-"),
                ("learned", learned, BLUE, "-")]
    if best is not None:
        curves_b.append(("direct search", best, GREY, "--"))
    for name, pulse, color, ls in curves_b:
        axes[1].semilogy(delta, 1 - gate_fidelity(pulse, delta)[0] + 1e-9, color=color, lw=1.4, ls=ls,
                         label=name)
    axes[1].axvspan(-DELTA_MAX, DELTA_MAX, color=GREY, alpha=0.1, lw=0)
    axes[1].set_ylim(1e-6, 3.0)
    axes[1].set_xlabel("detuning $\\delta$ (units of the Rabi frequency)")
    axes[1].set_ylabel("infidelity $1-F$")
    axes[1].set_title("(b) the gate at a given detuning (shaded: training range)", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, ncol=4, loc="upper center")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


# ------------------------------------------------------------ 3. simulator and device
def experiment_gap(learned, eps=0.05, updates=100, seeds=range(5), shots=10):
    """Fine-tuning on a device whose pulses are too strong by eps.  Returns
    the shots spent and the infidelity on the device, per seed, for a start
    from the simulator's pulse and for a start from the plain pulse."""
    out = {}
    for name, start, sigma in (("fine-tuned", learned, (0.05, 0.01)), ("from the plain pulse", PLAIN, (0.3, 0.03))):
        curves = []
        for s in seeds:
            history = train_pulse("device", updates, shots=shots, eps=eps, start=start, sigma=sigma, seed=s)[1]
            curves.append([infidelity(start, eps)] + [infidelity(m, eps) for m in history[4::5]])
        out[name] = np.array(curves)
    spent = np.r_[0, np.arange(5, updates + 1, 5)] * 16 * 6 * shots
    return spent, out


def figure_gap(learned, spent, curves, eps=0.05, save=None):
    """(a) the pulses on the device; (b) fine-tuning with measured rewards."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    delta = np.linspace(-0.45, 0.45, 181)
    for name, pulse, color in (("plain pulse", PLAIN, RED), ("CORPSE", CORPSE, GREEN), ("learned", learned, BLUE)):
        axes[0].semilogy(delta, 1 - gate_fidelity(pulse, delta)[0] + 1e-9, color=color, lw=0.8, ls=":")
        axes[0].semilogy(delta, 1 - gate_fidelity(pulse, delta, eps)[0] + 1e-9, color=color, lw=1.4, label=name)
    axes[0].axvspan(-DELTA_MAX, DELTA_MAX, color=GREY, alpha=0.1, lw=0)
    axes[0].set_ylim(1e-5, 3.0)
    axes[0].set_xlabel("detuning $\\delta$")
    axes[0].set_ylabel("infidelity $1-F$")
    axes[0].set_title("(a) simulator (dotted) and device, pulses 5% too strong", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center")
    for name, color in (("fine-tuned", BLUE), ("from the plain pulse", RED)):
        mean = curves[name].mean(axis=0)
        axes[1].fill_between(spent / 1000, curves[name].min(axis=0), curves[name].max(axis=0), color=color,
                             alpha=0.2, lw=0)
        axes[1].semilogy(spent / 1000, mean, color=color, lw=1.4, label=name)
    axes[1].axhline(infidelity(CORPSE, eps), color=GREEN, lw=1.0, ls="--")
    axes[1].text(spent[-1] / 1000, infidelity(CORPSE, eps) * 1.12, "CORPSE on the device", color=GREEN,
                 fontsize=7.5, ha="right")
    axes[1].set_xlabel("single-shot measurements on the device (thousands)")
    axes[1].set_ylabel("infidelity on the device")
    axes[1].set_title("(b) learning on the device, 10 shots per input state", fontsize=9)
    axes[1].set_ylim(1e-3, 0.4)
    axes[1].legend(frameon=False, fontsize=7.5, ncol=2, loc="upper center")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


# ------------------------------------------------------------ 4. error correction
def experiment_qec(rounds=(5, 10, 20, 30, 50, 80), q=0.05, runs=100_000):
    """Failure rates (percent) against the syndrome error and against the
    number of rounds, for the five decoders."""
    decoders = ("none", "lookup", "repeat", "filter", "learned")
    by_noise = {d: table_row(d, runs=runs) for d in decoders}
    table = train_decoder(2, q=q)
    by_rounds = {d: [100 * run_decoder(d, q=q, rounds=r, runs=runs, table=table)[0] for r in rounds]
                 for d in decoders}
    return rounds, by_noise, by_rounds


def figure_qec(rounds, by_noise, by_rounds, save=None):
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    style = {"none": (GREY, ":", "no correction"), "lookup": (RED, "-", "lookup, latest syndrome"),
             "repeat": (YELLOW, "-", "same syndrome twice"), "filter": (GREEN, "-", "Bayes filter (knows $p$, $q$)"),
             "learned": (BLUE, "-", "learned, last two syndromes")}
    for d, (color, ls, label) in style.items():
        axes[0].plot(NOISE_LEVELS, by_noise[d], color=color, ls=ls, lw=1.4, marker="o", ms=3, label=label)
        axes[1].plot(rounds, by_rounds[d], color=color, ls=ls, lw=1.4, marker="o", ms=3)
    axes[0].set_xlabel("probability $q$ of a wrong syndrome bit")
    axes[0].set_ylabel("logical failures after 30 rounds (%)")
    axes[0].set_title("(a) three-qubit code, flip probability $p=0.02$ per round", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5)
    axes[1].set_xlabel("rounds")
    axes[1].set_ylabel("logical failures (%)")
    axes[1].set_title("(b) $q=0.05$: failures against the number of rounds", fontsize=9)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


if __name__ == "__main__":
    table, lengths = experiment_circuits()
    print_circuits(lengths)
    figure_circuits(table, lengths, "week9_circuits.pdf")
    pulses, curves = experiment_pulses()
    final = np.array([infidelity(p) for p in pulses])
    learned = pulses[int(final.argmin())]
    print("Pulses from 12 random starts, infidelity:", " ".join(f"{x:.4f}" for x in np.sort(final)))
    print("  learned:", describe(learned), f"infidelity {final.min():.5f}")
    try:
        best = direct_optimum()[0]
    except ImportError:
        best = None
    figure_pulses(pulses, curves, best, "week9_pulses.pdf")
    spent, gap = experiment_gap(learned)
    for name, c in gap.items():
        print(f"On the device, {name}: " + ", ".join(
            f"{int(spent[i]) // 1000}k shots {c.mean(axis=0)[i]:.4f}" for i in (0, 2, 5, 10, 20)))
    figure_gap(learned, spent, gap, save="week9_gap.pdf")
    rounds, by_noise, by_rounds = experiment_qec()
    print("Failures (%) at q = 0.05 against the number of rounds", rounds)
    for d, row in by_rounds.items():
        print(f"  {d:8s}" + "".join(f"{x:7.2f}" for x in row))
    figure_qec(rounds, by_noise, by_rounds, "week9_qec.pdf")

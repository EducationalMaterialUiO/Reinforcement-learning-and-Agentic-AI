"""Designing an experiment: which measurement tells the hypotheses apart? (week 13)

A pi pulse on a qubit gives a population of 0.95 where 1 was expected.
Three hypotheses, each with its parameter fixed so that it explains the
0.95 exactly:

    detuning    the drive is off resonance:        Delta = 0.23 Omega
    amplitude   the pulse is too weak:             Omega -> 0.856 Omega
    readout     5% of the |1> are read as |0>:     P -> 0.95 P

A design is the duration T of a pulse, at most 3 pi / Omega (the coherence
time sets the limit), measured with 20 shots.  Repeating the pi pulse
cannot tell the hypotheses apart: they agree there by construction.  The expected information gain

    EIG(T) = H[hypothesis] - E_y H[hypothesis | y, T]

says which duration can.  Three ways to spend a budget of shots are
compared: repeat the pi pulse, sweep the duration, choose the duration with
the largest expected information gain for the current posterior.

The second part asks which of four pulses for an X gate is "the best" under
four different objectives (the pulses of week 9).

Run:  python design.py     (prints the numbers quoted on the slides;
                            needs pulses.py of week 9)
"""
from math import comb

import numpy as np

from pulses import PLAIN, CORPSE, DELTA_GRID, gate_fidelity

SHOTS = 20
DURATIONS = np.linspace(0.1, 3 * np.pi, 291)             # in units of 1/Omega
HYPOTHESES = ("detuning", "amplitude", "readout")


def detuning_for(target=0.95):
    """The detuning D for which a pi pulse gives the population `target`:
    sin^2(sqrt(1 + D^2) pi / 2) / (1 + D^2) = target, by bisection."""
    low, high = 0.0, 1.0
    for _ in range(60):
        D = 0.5 * (low + high)
        W = np.hypot(1.0, D)
        low, high = (D, high) if np.sin(W * np.pi / 2)**2 / W**2 > target else (low, D)
    return D


DETUNING = detuning_for()
AMPLITUDE = 1 - 2 * np.arcsin(np.sqrt(0.05)) / np.pi     # sin^2(a pi/2) = 0.95  ->  a = 0.856
READOUT = 0.95


def prediction(hypothesis, T):
    """Probability of reading |1> after a pulse of duration T (Omega = 1)."""
    T = np.asarray(T, float)
    if hypothesis == "detuning":
        W = np.hypot(1.0, DETUNING)
        return np.sin(W * T / 2)**2 / W**2
    if hypothesis == "amplitude":
        return np.sin(AMPLITUDE * T / 2)**2
    return READOUT * np.sin(T / 2)**2


def likelihoods(T, shots=SHOTS):
    """P(k ones | hypothesis, T) as an array [3, shots + 1]."""
    k = np.arange(shots + 1)
    binomial = np.array([comb(shots, int(i)) for i in k], float)
    p = np.clip(np.array([prediction(h, T) for h in HYPOTHESES]), 1e-12, 1 - 1e-12)[:, None]
    return binomial * p**k * (1 - p)**(shots - k)


def entropy(p):
    p = np.asarray(p, float)
    return float(-np.sum(p[p > 0] * np.log(p[p > 0])))


def information_gain(T, prior=(1 / 3, 1 / 3, 1 / 3), shots=SHOTS):
    """Expected reduction of the entropy of the hypothesis (nats), for one
    duration or an array of durations."""
    prior = np.asarray(prior, float)
    L = np.stack([likelihoods(t, shots) for t in np.atleast_1d(T)])      # [durations, 3, k]
    joint = prior[None, :, None] * L
    evidence = joint.sum(axis=1, keepdims=True)                          # P(k | T)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_posterior = np.where(joint > 0, np.log(joint / evidence), 0.0)
    gain = entropy(prior) + (joint * log_posterior).sum(axis=(1, 2))
    return gain if np.ndim(T) else float(gain[0])


def run_design(strategy, truth, batches=8, seed=0):
    """Posterior probability of the true hypothesis after every batch of
    20 shots, for the strategy 'repeat', 'sweep' or 'adaptive'."""
    rng = np.random.default_rng(seed)
    posterior = np.ones(3) / 3
    sweep = np.linspace(np.pi / 2, 3 * np.pi, batches)
    out = []
    for b in range(batches):
        if strategy == "repeat":
            T = np.pi
        elif strategy == "sweep":
            T = sweep[b]
        else:
            T = DURATIONS[int(np.argmax(information_gain(DURATIONS, posterior)))]
        k = rng.binomial(SHOTS, prediction(truth, T))
        posterior = posterior * likelihoods(T)[:, k]
        posterior /= posterior.sum()
        out.append(posterior[HYPOTHESES.index(truth)])
    return np.array(out)


def compare_designs(runs=100, batches=8):
    """Mean posterior of the truth [strategy][batch], over the three
    hypotheses as truth and `runs` repetitions each."""
    return {s: np.mean([run_design(s, truth, batches, seed) for truth in HYPOTHESES for seed in range(runs)],
                       axis=0) for s in ("repeat", "sweep", "adaptive")}


# ---- part 2: the objective decides which pulse is best
LEARNED = np.radians([60.3, 289.1, 60.1, -14.7, -165.5, -15.7])          # week 9
OPTIMUM = np.radians([59.9, 290.5, 410.9, 180.0, 0.0, 180.0])            # week 9
PULSES = {"plain": PLAIN, "CORPSE": CORPSE, "learned": LEARNED, "optimum": OPTIMUM}


def scores(pulse):
    """Mean and worst infidelity over the detuning range, the mean with
    pulses 5% too strong, and the total rotation angle in units of pi."""
    exact = 1 - gate_fidelity(pulse, DELTA_GRID)[0]
    strong = 1 - gate_fidelity(pulse, DELTA_GRID, 0.05)[0]
    mean = lambda f: float((f[:-1] + f[1:]).mean() / 2)
    return mean(exact), float(exact.max()), mean(strong), float(pulse[:3].sum() / np.pi)


OBJECTIVES = {"mean infidelity": lambda s: s[0], "worst case": lambda s: s[1],
              "mean, pulses 5% too strong": lambda s: s[2],
              "mean + 0.002 per pi of rotation": lambda s: s[0] + 0.002 * s[3],
              "mean + 0.03 per pi of rotation": lambda s: s[0] + 0.03 * s[3]}


if __name__ == "__main__":
    print("Predicted P1 at the pi pulse: " + ", ".join(f"{h} {float(prediction(h, np.pi)):.4f}" for h in HYPOTHESES))
    print(f"  with detuning {DETUNING:.4f}, amplitude factor {AMPLITUDE:.4f}, readout factor {READOUT}")
    gains = information_gain(DURATIONS)
    best = DURATIONS[gains.argmax()]
    print(f"Expected information gain of 20 shots (prior entropy ln 3 = {np.log(3):.3f} nats): at T = pi "
          f"{information_gain(np.pi):.4f}, at 2 pi {information_gain(2 * np.pi):.3f}, largest {gains.max():.3f} "
          f"at T = {best / np.pi:.2f} pi")
    print("  predictions there: " + ", ".join(f"{h} {float(prediction(h, best)):.3f}" for h in HYPOTHESES))
    results = compare_designs()
    print("Mean posterior probability of the true hypothesis after 1, 2, 4, 8 batches of 20 shots:")
    for strategy, curve in results.items():
        print(f"  {strategy:9s} " + "  ".join(f"{curve[i]:.3f}" for i in (0, 1, 3, 7)))
    print("Four pulses for an X gate: mean infidelity, worst case, mean with pulses 5% too strong, rotation / pi")
    table = {name: scores(pulse) for name, pulse in PULSES.items()}
    for name, s in table.items():
        print(f"  {name:8s} {s[0]:.5f}  {s[1]:.5f}  {s[2]:.5f}  {s[3]:.2f}")
    print("The best pulse by objective:")
    for name, objective in OBJECTIVES.items():
        ranking = sorted(table, key=lambda p: objective(table[p]))
        print(f"  {name:32s} {' < '.join(ranking)}")

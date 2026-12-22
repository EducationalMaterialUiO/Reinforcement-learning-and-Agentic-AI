"""Long trajectories, verifiers and committees: three small calculations (week 12).

1. A task needs T steps and each succeeds with probability p.  Without
   checks the task succeeds with probability p^T.

2. A verifier inspects every step.  It detects a failed step with
   probability d (and never rejects a good one).  A detected failure is
   tried again, up to R times.  An undetected failure ruins the task.

3. n agents answer the same yes/no question and the majority decides.  Each
   is right with probability q.  With probability rho they all share one
   draw (the same model, the same sources, the same mistake); otherwise
   they are independent.

Everything is exact; a simulation checks the formulas.

Run:  python reliability.py     (prints the numbers quoted on the slides)
"""
from math import comb

import numpy as np


def step_success(p, detect=0.0, retries=0):
    """Probability that one step ends well, with a verifier and retries."""
    return p * sum(((1 - p) * detect)**j for j in range(retries + 1))


def task_success(p, steps, detect=0.0, retries=0):
    return step_success(p, detect, retries)**steps


def expected_attempts(p, detect=0.0, retries=0):
    """Mean number of attempts per step (the cost of the retries)."""
    return sum(((1 - p) * detect)**j for j in range(retries + 1))


def simulate_task(p, steps, detect, retries, runs=200_000, seed=0):
    """Monte Carlo check of task_success."""
    rng = np.random.default_rng(seed)
    alive = np.ones(runs, dtype=bool)
    for _ in range(steps):
        done = np.zeros(runs, dtype=bool)
        open_ = alive.copy()
        for _ in range(retries + 1):
            good = rng.random(runs) < p
            caught = rng.random(runs) < detect
            done |= open_ & good
            open_ &= ~good & caught                       # a failure which was seen is tried again
        alive &= done
    return alive.mean()


def majority(n, q, rho=0.0):
    """Probability that the majority of n agents (n odd) is right."""
    independent = sum(comb(n, k) * q**k * (1 - q)**(n - k) for k in range(n // 2 + 1, n + 1))
    return rho * q + (1 - rho) * independent


def steps_for(p, target=0.5, detect=0.0, retries=0):
    """The longest task which still succeeds with probability `target`."""
    return int(np.floor(np.log(target) / np.log(step_success(p, detect, retries))))


if __name__ == "__main__":
    print("Success of a task of T steps, each right with probability p (no checks):")
    for p in (0.90, 0.95, 0.98, 0.995):
        print(f"  p = {p}: " + "  ".join(f"T = {T}: {task_success(p, T):.3f}" for T in (5, 10, 30, 100))
              + f"   half of the tasks succeed up to T = {steps_for(p)}")
    print("With a verifier (detects a failure with probability d) and up to 2 retries, p = 0.95, T = 30:")
    for d in (0.0, 0.5, 0.8, 0.95, 1.0):
        exact = task_success(0.95, 30, d, 2)
        print(f"  d = {d:4.2f}: {exact:.3f}  (simulated {simulate_task(0.95, 30, d, 2):.3f}),"
              f" attempts per step {expected_attempts(0.95, d, 2):.3f}, half up to T = {steps_for(0.95, 0.5, d, 2)}")
    print("Majority of n agents, each right with probability 0.7, share rho of common errors:")
    for rho in (0.0, 0.3, 0.6, 1.0):
        print(f"  rho = {rho}: " + "  ".join(f"n = {n}: {majority(n, 0.7, rho):.3f}" for n in (1, 3, 5, 9, 15)))

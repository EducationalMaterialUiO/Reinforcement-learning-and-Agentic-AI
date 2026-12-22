"""The ladder of the oscillator: all methods of weeks 1 to 8 side by side (week 11).

The damped oscillator with three forces was the running example of the
reinforcement-learning part.  Every method was measured on the same 256
test starts, so that the mean returns form one ladder.  The rungs which
need only NumPy are recomputed here (fixed rules, dynamic programming, the
linear-quadratic solution); those which need a trained network are quoted
from the week in which they were obtained.

Run:  python ladder.py     (prints the ladder; needs oscillator.py and
                            dp_oscillator.py of week 5)
"""
import numpy as np

from oscillator import TEST_BANK_SEED, POLICIES, initial_bank, evaluate
from dp_oscillator import Grid, optimal_values, greedy_policy, lqr

# (name, mean return, week, kind) of the results which came from training
RECORDED = [("PPO, 120 batches", -0.557, 3, "learned"),
            ("Q-learning, table of 21 x 21 states", -0.508, 4, "learned"),
            ("DQN, 120 batches", -0.498, 5, "learned"),
            ("ensemble of 5 Q-networks, 600 batches", -0.498, 8, "learned"),
            ("PPO, 600 batches", -0.492, 3, "learned"),
            ("PPO, continuous force", -0.459, 6, "learned"),
            ("optimum, continuous bounded force", -0.456, 6, "reference")]


def ladder(n=321):
    """All rungs as (name, mean return, week, kind), from worst to best.
    kind: 'rule' (no learning), 'learned', or 'reference' (uses the model)."""
    bank = initial_bank(256, TEST_BANK_SEED)
    rungs = list(RECORDED)
    names = {"Uniform random": "random forces", "No force": "no force",
             "Quantized feedback": "hand-written feedback"}
    for name, policy in POLICIES.items():
        rungs.append((names[name], evaluate(policy, bank)["mean_return"], 1, "rule"))
    grid = Grid(n)
    best = evaluate(greedy_policy(grid, optimal_values(grid)), bank)["mean_return"]
    rungs.append(("optimum, three forces (dynamic programming)", best, 2, "reference"))
    P0 = lqr()[1]
    rungs.append(("optimum, any force (linear-quadratic)", -np.einsum("ni,ij,nj->n", bank, P0, bank).mean(),
                  5, "reference"))
    return sorted(rungs, key=lambda r: r[1])


if __name__ == "__main__":
    print("Mean return on the 256 test starts (week in which the number was obtained)")
    for name, value, week, kind in ladder():
        print(f"  {value:7.3f}   {name:44s} week {week}   {kind}")

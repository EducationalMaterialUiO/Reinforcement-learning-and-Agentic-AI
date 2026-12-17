"""Monte Carlo, TD(0) and n-step TD prediction (week 4).

The task is prediction: estimate v_pi of the uniform random policy on the
slippery FrozenLake of week 2 from sampled experience only.  The exact
answer follows from the Bellman expectation equation, so the error of every
method can be measured.  All methods have the form

    V(S_t) <- V(S_t) + alpha [ target - V(S_t) ]

and differ in the target:

    Monte Carlo   G_t                                    (after the episode)
    TD(0)         R_{t+1} + gamma V(S_{t+1})             (after each step)
    n-step TD     R_{t+1} + ... + gamma^{n-1} R_{t+n} + gamma^n V(S_{t+n})

Run:  python td_prediction.py     (prints the numbers quoted on the slides)
"""
import numpy as np
import gymnasium as gym
from dp_frozenlake import model_arrays


class FastLake:
    """Samples transitions of FrozenLake from the arrays P[s, a, s'], R[s, a]
    of week 2.  The learning methods below never look at the arrays; the
    class only replaces env.step(), which is slow in a Python loop."""

    def __init__(self):
        env = gym.make("FrozenLake-v1", is_slippery=True)
        self.P, self.R, self.terminal = model_arrays(env)
        self.cumulative = np.cumsum(self.P, axis=2)
        self.starts = np.flatnonzero(~self.terminal)

    def exact_values(self, gamma=1.0):
        """v_pi of the uniform random policy from the linear system."""
        live = ~self.terminal
        P_pi, r_pi = self.P.mean(axis=1), self.R.mean(axis=1)
        v = np.zeros(len(r_pi))
        v[live] = np.linalg.solve(np.eye(live.sum()) - gamma * P_pi[np.ix_(live, live)],
                                  r_pi[live])
        return v

    def random_episode(self, rng):
        """One episode of the uniform random policy from a random cell.
        Returns S_0..S_{T-1}, R_1..R_T and the terminal state S_T."""
        s = int(rng.choice(self.starts))
        states, rewards = [], []
        while not self.terminal[s]:
            a = rng.integers(4)
            s_next = min(int(np.searchsorted(self.cumulative[s, a], rng.random())), 15)
            states.append(s)
            rewards.append(float(s_next == 15))        # reward 1 on reaching the goal
            s = s_next
        return states, rewards, s


def mc_update(V, episode, alpha, gamma=1.0):
    """Every-visit Monte Carlo with a constant step size, after the episode."""
    states, rewards, _ = episode
    g = 0.0
    for state, reward in zip(reversed(states), reversed(rewards)):
        g = reward + gamma * g
        V[state] += alpha * (g - V[state])


def td_update(V, episode, alpha, gamma=1.0):
    """TD(0): one update per transition, in the order of the episode.
    V of a terminal state is zero and is never changed."""
    states, rewards, last = episode
    for state, reward, successor in zip(states, rewards, states[1:] + [last]):
        delta = reward + gamma * V[successor] - V[state]     # the TD error
        V[state] += alpha * delta


def nstep_update(V, episode, alpha, n, gamma=1.0):
    """n-step TD: n rewards, then the estimate n steps ahead.
    n = 1 is TD(0); n longer than the episode is Monte Carlo."""
    states, rewards, last = episode
    T = len(states)
    successors = states[1:] + [last]
    for t in range(T):
        end = min(t + n, T)
        g = sum(gamma**(k - t) * rewards[k] for k in range(t, end))
        g += gamma**(end - t) * V[successors[end - 1]]       # zero if terminal
        V[states[t]] += alpha * (g - V[states[t]])


def learning_curve(lake, update, alpha, episodes=2000, runs=20, seed=0):
    """RMS error over the non-terminal states after each episode, averaged
    over independent runs."""
    v_exact, live = lake.exact_values(), ~lake.terminal
    errors = np.zeros((runs, episodes))
    for run in range(runs):
        rng = np.random.default_rng(seed + run)
        V = np.zeros(16)
        for episode in range(episodes):
            update(V, lake.random_episode(rng), alpha)
            errors[run, episode] = np.sqrt(np.mean((V - v_exact)[live]**2))
    return errors.mean(axis=0)


def nstep_scan(lake, ns=(1, 2, 4, 8, 1000), alphas=(0.01, 0.02, 0.05, 0.1, 0.2),
               episodes=500, runs=20):
    """Mean RMS error over the first episodes, for every n and step size."""
    table = np.zeros((len(ns), len(alphas)))
    for i, n in enumerate(ns):
        for j, alpha in enumerate(alphas):
            update = lambda V, episode, a, n=n: nstep_update(V, episode, a, n)
            table[i, j] = learning_curve(lake, update, alpha, episodes, runs).mean()
    return table


if __name__ == "__main__":
    lake = FastLake()
    v = lake.exact_values()
    print("Exact v_pi, uniform random policy (probability of reaching the goal):")
    print(v.reshape(4, 4).round(4))
    rng = np.random.default_rng(0)
    lengths = [len(lake.random_episode(rng)[0]) for _ in range(5000)]
    print(f"Mean episode length {np.mean(lengths):.1f} steps")
    print("RMS error after 50, 200, 500, 2000 episodes (20 runs):")
    for name, update, alphas in (("Monte Carlo", mc_update, (0.01, 0.02, 0.05)),
                                 ("TD(0)", td_update, (0.02, 0.05, 0.1))):
        for alpha in alphas:
            curve = learning_curve(lake, update, alpha)
            print(f"  {name:11s} alpha = {alpha:4.2f}:  "
                  + "  ".join(f"{curve[k]:.4f}" for k in (49, 199, 499, 1999)))
    ns, alphas = (1, 2, 4, 8, 1000), (0.01, 0.02, 0.05, 0.1, 0.2)
    table = nstep_scan(lake, ns, alphas)
    print("n-step TD: mean RMS error over the first 500 episodes (20 runs)")
    print("     n    " + "  ".join(f"a={a:4.2f}" for a in alphas) + "    best")
    for n, row in zip(ns, table):
        print(f"  {n:5d}   " + "  ".join(f"{e:6.4f}" for e in row) + f"   {row.min():.4f}")

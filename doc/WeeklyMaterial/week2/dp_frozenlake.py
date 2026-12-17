"""Dynamic programming with a stochastic model: FrozenLake (week 2).

Gymnasium stores the model of FrozenLake as lists of outcomes,

    env.unwrapped.P[s][a] = [(probability, next_state, reward, terminated), ...],

the implementation of p(s', r | s, a).  On the slippery lake the agent moves
in the chosen direction with probability 1/3 and to each of the two
perpendicular directions with probability 1/3.  An episode is cut after 100
steps, so the problem has a finite horizon and the optimal policy may depend
on the time which is left.

Run:  python dp_frozenlake.py
"""
import numpy as np
import gymnasium as gym


def model_arrays(env):
    """P[s, a, s'] and R[s, a] from the outcome lists of Gymnasium."""
    n_s, n_a = env.observation_space.n, env.action_space.n
    P, R = np.zeros((n_s, n_a, n_s)), np.zeros((n_s, n_a))
    terminal = np.zeros(n_s, dtype=bool)
    for s in range(n_s):
        for a in range(n_a):
            for prob, s_next, reward, done in env.unwrapped.P[s][a]:
                R[s, a] += prob * reward
                P[s, a, s_next] += prob
                if done:
                    terminal[s_next] = True
    P[terminal] = 0.0                # nothing happens after the episode ends
    R[terminal] = 0.0
    return P, R, terminal


def backward_recursion(P, R, horizon):
    """Finite-horizon Bellman optimality equation, gamma = 1.

    Q_t(s, a) = R(s, a) + sum_s' P(s, a, s') V_{t+1}(s'),  V_t = max_a Q_t.
    Returns V [H+1, S] and the time-dependent greedy policy [H, S].
    """
    V = np.zeros((horizon + 1, R.shape[0]))
    policy = np.zeros((horizon, R.shape[0]), dtype=int)
    for t in range(horizon - 1, -1, -1):
        q = R + P @ V[t + 1]
        V[t], policy[t] = q.max(axis=1), q.argmax(axis=1)
    return V, policy


def play(env, policy, episodes=2000, seed=0):
    """Fraction of episodes which reach the goal under policy[t, s]."""
    wins = 0.0
    for episode in range(episodes):
        s, _ = env.reset(seed=seed + episode)
        for t in range(policy.shape[0]):
            s, reward, terminated, truncated, _ = env.step(int(policy[t, s]))
            wins += reward
            if terminated or truncated:
                break
    return wins / episodes


if __name__ == "__main__":
    env = gym.make("FrozenLake-v1", is_slippery=True)
    H = env.spec.max_episode_steps
    P, R, terminal = model_arrays(env)
    print("env.P[14][2] =", env.unwrapped.P[14][2])
    V, policy = backward_recursion(P, R, H)
    print(f"Probability of reaching the goal from the start, H = {H}: {V[0, 0]:.4f}")
    for h in (10, 20, 50, 200, 1000):
        print(f"  with H = {h:4d}: {backward_recursion(P, R, h)[0][0, 0]:.4f}")
    arrows = np.array(list("←↓→↑"))
    print("Optimal first action in every state, 100 steps left:")
    print("\n".join("  " + " ".join(row) for row in arrows[policy[0]].reshape(4, 4)))
    print("... and with 2 steps left:")
    print("\n".join("  " + " ".join(row) for row in arrows[policy[H - 2]].reshape(4, 4)))
    rate = play(env, policy)
    print(f"2000 simulated episodes: success rate {rate:.3f}",
          f"(standard error {np.sqrt(rate * (1 - rate) / 2000):.3f})")
    uniform = np.zeros((H + 1, 16))
    for t in range(H - 1, -1, -1):                 # the uniform random policy
        uniform[t] = (R + P @ uniform[t + 1]).mean(axis=1)
    print(f"Uniform random policy: {uniform[0, 0]:.4f}")

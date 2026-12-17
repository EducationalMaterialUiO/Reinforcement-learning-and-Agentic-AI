"""Monte Carlo prediction and control (week 2).

Monte Carlo methods do not use the model p(s', r | s, a).  They estimate
values as averages of the returns of complete sampled episodes.

  1. Prediction on the oscillator: v_pi at one state for the uniform random
     policy, compared with the exact value from the Bellman equation.
  2. First-visit and every-visit prediction on FrozenLake.
  3. Control with an epsilon-soft policy on Blackjack.

Run:  python monte_carlo.py     (prints the numbers quoted on the slides)
"""
import numpy as np
import gymnasium as gym
from oscillator import rollout, random_policy


# ------------------------------------------------- 1. the oscillator
def mc_oscillator(n_episodes, x0=1.0, v0=0.0, seed=0):
    """Returns G_0 of n_episodes random-policy episodes from (x0, v0)."""
    ep = rollout(random_policy, np.full(n_episodes, x0), np.full(n_episodes, v0), seed)
    return ep["r"].sum(axis=0)


def running_mean(samples):
    """V_n = V_{n-1} + (G_n - V_{n-1}) / n for n = 1, 2, ..."""
    V, estimates = 0.0, np.empty(len(samples))
    for n, g in enumerate(samples, start=1):
        V += (g - V) / n
        estimates[n - 1] = V
    return estimates


# ------------------------------------------------- 2. FrozenLake
def mc_prediction(env, policy, episodes, gamma=1.0, first_visit=True, seed=0):
    """Tabular Monte Carlo prediction of v_pi for policy[s, a]."""
    rng = np.random.default_rng(seed)
    n_s, n_a = policy.shape
    V, count = np.zeros(n_s), np.zeros(n_s)
    for episode in range(episodes):
        s, _ = env.reset(seed=seed + episode)
        states, rewards, done = [], [], False
        while not done:
            a = rng.choice(n_a, p=policy[s])
            states.append(s)
            s, r, terminated, truncated, _ = env.step(int(a))
            rewards.append(r)
            done = terminated or truncated
        g = 0.0
        for t in reversed(range(len(states))):          # returns, backwards
            g = rewards[t] + gamma * g
            if first_visit and states[t] in states[:t]:
                continue                                # not the first visit
            count[states[t]] += 1
            V[states[t]] += (g - V[states[t]]) / count[states[t]]
    return V, count


# ------------------------------------------------- 3. Blackjack
def observation_to_state(observation):
    player_sum, dealer_card, usable_ace = observation
    return player_sum, dealer_card, int(usable_ace)


def mc_control_blackjack(env, episodes=500_000, epsilon=0.1, seed=0):
    """Every-visit Monte Carlo control with an epsilon-soft policy.

    policy[s][a] is the probability of action a (0 = stick, 1 = hit) in the
    state s = (player sum, dealer card, usable ace); q[s][a] estimates
    q_pi(s, a) and count[s][a] is the number of returns behind it.
    """
    rng = np.random.default_rng(seed)
    shape = (32, 11, 2, 2)
    policy = np.full(shape, 0.5)
    q, count = np.zeros(shape), np.zeros(shape)
    observation, _ = env.reset(seed=seed)
    for episode in range(episodes):
        observation, _ = env.reset()
        visited, done = [], False
        while not done:                                 # one complete game
            state = observation_to_state(observation)
            action = int(rng.random() < policy[state][1])
            visited.append((state, action))
            observation, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
        g = reward               # gamma = 1 and all earlier rewards are zero
        for state, action in visited:
            count[state][action] += 1.0
            q[state][action] += (g - q[state][action]) / count[state][action]
            best = np.argmax(q[state])                  # epsilon-greedy
            policy[state] = epsilon / 2.0
            policy[state][best] += 1.0 - epsilon
    return policy, q, count


def play_blackjack(env, choose, episodes=100_000, seed=1_000_000):
    """Mean reward and (win, draw, loss) rates of the rule choose(state)."""
    observation, _ = env.reset(seed=seed)
    rewards = np.empty(episodes)
    for episode in range(episodes):
        observation, _ = env.reset()
        done = False
        while not done:
            observation, reward, terminated, truncated, _ = env.step(
                choose(observation_to_state(observation)))
            done = terminated or truncated
        rewards[episode] = reward
    return rewards.mean(), [(rewards == r).mean() for r in (1, 0, -1)]


if __name__ == "__main__":
    import time
    from dp_oscillator import random_policy_value
    from dp_frozenlake import model_arrays

    P, c = random_policy_value()
    exact = -(P[0, 0] + c)
    g = mc_oscillator(100_000)
    print(f"Oscillator, uniform random policy from (1, 0): exact {exact:.4f}")
    print(f"  one return: standard deviation {g.std(ddof=1):.3f}")
    for n in (10, 100, 1000, 10_000, 100_000):
        print(f"  N = {n:6d}:  {g[:n].mean():8.4f}  +/- {g[:n].std(ddof=1) / np.sqrt(n):.4f}")

    env = gym.make("FrozenLake-v1", is_slippery=True)
    Pm, Rm, terminal = model_arrays(env)
    H = env.spec.max_episode_steps
    v = np.zeros(16)
    for t in range(H):                                  # exact, 100 steps
        v = (Rm + Pm @ v).mean(axis=1)
    uniform = np.full((16, 4), 0.25)
    print("FrozenLake, uniform random policy, v_pi(start) exact:", round(v[0], 5))
    for episodes in (1000, 10_000):
        for first in (True, False):
            V, count = mc_prediction(env, uniform, episodes, first_visit=first)
            err = np.abs(V - v)[~terminal].max()
            print(f"  {episodes:6d} episodes, {'first' if first else 'every'}-visit:"
                  f"  V(start) = {V[0]:.4f}  max error {err:.4f}  returns used {int(count.sum())}")

    env = gym.make("Blackjack-v1")
    start = time.time()
    policy, q, count = mc_control_blackjack(env)
    print(f"Blackjack: 500000 episodes in {time.time() - start:.0f} s")
    greedy = lambda s: int(np.argmax(q[s]))
    for name, rule in (("Monte Carlo control (greedy)", greedy),
                       ("stick on 20 or 21 only", lambda s: int(s[0] < 20)),
                       ("random", lambda s, r=np.random.default_rng(1): int(r.integers(2)))):
        mean, (win, draw, loss) = play_blackjack(env, rule)
        print(f"  {name:30s} mean reward {mean:+.4f}  win {win:.3f}  draw {draw:.3f}  loss {loss:.3f}")
    for s in ((20, 10, 0), (18, 10, 0), (13, 2, 0), (16, 10, 0), (12, 4, 0), (18, 9, 1), (18, 6, 1)):
        print(f"  state {s}: Q = [{q[s][0]:+.3f} {q[s][1]:+.3f}]  ->",
              "hit" if q[s][1] > q[s][0] else "stick", f"({int(count[s].sum())} visits)")
    np.savez("blackjack_q.npz", q=q, count=count)

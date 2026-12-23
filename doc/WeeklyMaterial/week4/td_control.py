"""Temporal-difference control: SARSA, Q-learning and Expected SARSA (week 4).

All three learn a table Q(s, a) from single transitions with

    Q(S_t, A_t) <- Q(S_t, A_t) + alpha [ target - Q(S_t, A_t) ]

and behave epsilon-greedily.  They differ in what they assume about the
next action:

    SARSA            R_{t+1} + gamma Q(S_{t+1}, A_{t+1})           the action taken
    Q-learning       R_{t+1} + gamma max_a Q(S_{t+1}, a)           the greedy action
    Expected SARSA   R_{t+1} + gamma sum_a pi(a|S_{t+1}) Q(S_{t+1}, a)

The example is CliffWalking of Gymnasium: a 4 x 12 grid, start in the lower
left corner, goal in the lower right, and a cliff in between.  Every step
costs 1; stepping into the cliff costs 100 and sends the agent back to the
start.

Run:  python td_control.py     (prints the numbers quoted on the slides)
"""
import numpy as np
import gymnasium as gym


def epsilon_greedy(Q, state, epsilon, rng):
    """A random action with probability epsilon, otherwise a greedy one
    (ties are broken at random)."""
    if rng.random() < epsilon:
        return int(rng.integers(Q.shape[1]))
    best = np.flatnonzero(Q[state] == Q[state].max())
    return int(rng.choice(best))


def td_control(env, method, episodes=500, alpha=0.5, gamma=1.0, epsilon=0.1, seed=0):
    """Tabular TD control.  Returns Q and the sum of rewards of every episode."""
    if method not in ("sarsa", "q-learning", "expected sarsa"):
        raise ValueError("Unknown control method")
    rng = np.random.default_rng(seed)
    n_actions = env.action_space.n
    Q = np.zeros((env.observation_space.n, n_actions))
    episode_rewards = np.zeros(episodes)
    for episode in range(episodes):
        state, _ = env.reset(seed=seed * 100_000 + episode)
        action = epsilon_greedy(Q, state, epsilon, rng)
        done = False
        while not done:
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_action = epsilon_greedy(Q, next_state, epsilon, rng)
            if terminated:
                future = 0.0                           # nothing after the goal
            elif method == "sarsa":
                future = Q[next_state, next_action]
            elif method == "q-learning":
                future = Q[next_state].max()
            elif method == "expected sarsa":
                probabilities = np.full(n_actions, epsilon / n_actions)
                probabilities[Q[next_state].argmax()] += 1 - epsilon
                future = probabilities @ Q[next_state]
            Q[state, action] += alpha * (reward + gamma * future - Q[state, action])
            state, action = next_state, next_action
            episode_rewards[episode] += reward
    return Q, episode_rewards


def greedy_path(env, Q, max_steps=100):
    """Follow the greedy policy from the start; returns the visited states
    and the sum of rewards."""
    state, _ = env.reset(seed=0)
    path, total = [state], 0.0
    for _ in range(max_steps):
        state, reward, terminated, truncated, _ = env.step(int(Q[state].argmax()))
        path.append(state)
        total += reward
        if terminated or truncated:
            break
    return path, total


def show_policy(Q, shape=(4, 12)):
    """The greedy action in every cell of the cliff world."""
    arrows = np.array(list("↑→↓←"))[Q.argmax(axis=1)].reshape(shape)
    arrows[3, 1:11] = "C"
    arrows[3, 11] = "G"
    return "\n".join("  " + " ".join(row) for row in arrows)


if __name__ == "__main__":
    env = gym.make("CliffWalking-v1")
    runs = 20
    for method in ("sarsa", "q-learning", "expected sarsa"):
        rewards = np.array([td_control(env, method, seed=run)[1] for run in range(runs)])
        Q, _ = td_control(env, method, seed=0)
        path, total = greedy_path(env, Q)
        print(f"{method}: mean reward per episode, episodes 401-500, {runs} runs:"
              f" {rewards[:, 400:].mean():.1f};  greedy path afterwards: {total:.0f}")
        print(show_policy(Q))

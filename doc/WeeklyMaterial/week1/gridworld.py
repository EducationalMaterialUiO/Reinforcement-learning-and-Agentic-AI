"""A 4 x 4 grid world written by hand, before we let Gymnasium do it (week 1).

The agent starts in the upper-left corner (S) and should reach the goal (G)
in the lower-right corner without stepping into a hole (H).  The class has
the two methods every environment has: reset() and step(action).
"""
import numpy as np


class SimpleGridWorld:
    actions = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}
    action_names = {0: "left", 1: "down", 2: "right", 3: "up"}

    def __init__(self, max_steps=20):
        self.grid = np.array([[0,  0, 0,  0],
                              [0, -1, 0, -1],
                              [0,  0, 0, -1],
                              [-1, 0, 0,  1]])     # -1 hole, 1 goal
        self.start, self.goal, self.max_steps = (0, 0), (3, 3), max_steps
        self.reset()

    def reset(self):
        self.position, self.steps = self.start, 0
        return self.position

    def step(self, action):
        d_row, d_col = self.actions[action]
        row = int(np.clip(self.position[0] + d_row, 0, self.grid.shape[0] - 1))
        col = int(np.clip(self.position[1] + d_col, 0, self.grid.shape[1] - 1))
        self.position = (row, col)
        self.steps += 1
        cell = self.grid[self.position]
        terminated = bool(cell != 0)               # a hole or the goal
        truncated = self.steps >= self.max_steps   # too many steps
        reward = {1: 1.0, -1: -1.0, 0: -0.02}[int(cell)]
        return self.position, reward, terminated, truncated


def run_episode(env, choose_action, gamma=1.0):
    """One episode with the rule choose_action(state, t).

    Returns the list of transitions (s, a, r, s') and the return G_0.
    """
    state, transitions, g, discount, t = env.reset(), [], 0.0, 1.0, 0
    while True:
        action = choose_action(state, t)
        next_state, reward, terminated, truncated = env.step(action)
        transitions.append((state, env.action_names[action], reward, next_state))
        g += discount * reward
        discount *= gamma
        state, t = next_state, t + 1
        if terminated or truncated:
            return transitions, g


if __name__ == "__main__":
    env = SimpleGridWorld()
    plan = [2, 2, 1, 1, 1, 2]                       # a fixed sequence of moves
    transitions, g = run_episode(env, lambda s, t: plan[t])
    for s, a, r, s2 in transitions:
        print(f"{s} --{a}--> {s2}, reward = {r}")
    print("Return:", round(g, 2))
    rng = np.random.default_rng(2027)
    returns = [run_episode(env, lambda s, t: rng.integers(4))[1] for _ in range(10_000)]
    print("Uniform random policy, 10000 episodes: mean return",
          round(float(np.mean(returns)), 3),
          " fraction reaching the goal", np.mean(np.array(returns) > 0))

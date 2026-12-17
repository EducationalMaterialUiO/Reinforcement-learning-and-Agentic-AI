"""A cooling schedule for a Lennard-Jones system: Monte Carlo against TD (week 4).

Sixteen particles in two dimensions interact through the Lennard-Jones
potential U(r) = 4 [r^-12 - r^-6] (reduced units, periodic boundaries) and
move by velocity Verlet.  The agent does not replace the dynamics.  It
chooses, 24 times, the target temperature of a weak thermostat from
{0.12, 0.30, 0.60, 1.00}; six integration steps follow each decision.  The
aim is a low potential energy per particle u at the end, with a small
penalty for strong interventions.

    terminal:  R_H = -u_H - cost of all interventions
    shaped:    R_{t+1} = u_t - u_{t+1} - cost of intervention t

The state seen by the agent is coarse: (decision step, temperature bin,
energy bin, previous action).  It is only approximately Markov.  The example
is from the week 3 notebook of the first version of the course.

Run:  python lj_annealing.py     (prints the numbers quoted on the slides)
"""
import numpy as np
from tabular import train_table, evaluate_rule


def lennard_jones_forces(positions, box, cutoff=2.5):
    """Forces and (shifted) potential energy with the minimum-image convention."""
    cutoff = min(cutoff, 0.5 * box)
    d = positions[:, None, :] - positions[None, :, :]
    d -= box * np.rint(d / box)
    r2 = np.sum(d**2, axis=-1)
    np.fill_diagonal(r2, np.inf)
    inv2 = np.where(r2 < cutoff**2, 1.0 / r2, 0.0)
    inv6 = inv2**3
    forces = np.sum((24.0 * (2.0 * inv6**2 - inv6) * inv2)[..., None] * d, axis=1)
    shift = 4.0 * (cutoff**-12 - cutoff**-6)
    energy = 0.5 * np.sum(np.where(inv2 > 0, 4.0 * (inv6**2 - inv6) - shift, 0.0))
    return forces, float(energy)


def temperature(velocities):
    """Instantaneous temperature in two dimensions (center of mass removed)."""
    n, dim = velocities.shape
    return np.sum(velocities**2) / (dim * n - dim)


class LennardJonesAnnealingEnv:
    def __init__(self, n_particles=16, density=0.65, initial_temperature=1.0,
                 targets=(0.12, 0.30, 0.60, 1.00), horizon=24, md_steps=6, dt=0.004,
                 strength=0.08, control_cost=0.01, reward_mode="shaped", seed=0):
        self.n, self.box = n_particles, np.sqrt(n_particles / density)
        self.initial_temperature, self.targets = initial_temperature, np.array(targets)
        self.n_actions, self.horizon, self.md_steps, self.dt = len(targets), horizon, md_steps, dt
        self.strength, self.control_cost, self.reward_mode = strength, control_cost, reward_mode
        self.rng = np.random.default_rng(seed)
        self.t_edges = np.array([0.12, 0.22, 0.35, 0.50, 0.70, 0.95, 1.30, 2.00])
        self.u_edges = np.array([-3.2, -2.8, -2.4, -2.0, -1.6, -1.2, -0.8, -0.4, 0.2])

    def reset(self):
        side = int(np.ceil(np.sqrt(self.n)))
        spacing = self.box / side
        lattice = np.array([[(i + 0.5) * spacing, (j + 0.5) * spacing]
                            for i in range(side) for j in range(side)])[:self.n]
        self.positions = (lattice + self.rng.normal(scale=0.035 * spacing,
                                                    size=lattice.shape)) % self.box
        v = self.rng.normal(size=(self.n, 2))
        v -= v.mean(axis=0)
        self.velocities = v * np.sqrt(self.initial_temperature / temperature(v))
        self.forces, self.energy = lennard_jones_forces(self.positions, self.box)
        self.step_index, self.previous, self.total_cost = 0, self.n_actions, 0.0
        return self.state()

    def u(self):
        return self.energy / self.n                    # potential energy per particle

    score = u                                          # the figure of merit

    def state(self):
        return (self.step_index, int(np.digitize(temperature(self.velocities), self.t_edges)),
                int(np.digitize(self.u(), self.u_edges)), self.previous)

    def verlet(self, target):
        """One velocity-Verlet step, followed by a weak rescaling of the
        velocities towards the target temperature."""
        self.velocities += 0.5 * self.dt * self.forces
        self.positions = (self.positions + self.dt * self.velocities) % self.box
        self.forces, self.energy = lennard_jones_forces(self.positions, self.box)
        self.velocities += 0.5 * self.dt * self.forces
        scale2 = 1.0 + self.strength * (target / temperature(self.velocities) - 1.0)
        self.velocities *= np.sqrt(np.clip(scale2, 0.81, 1.21))

    def step(self, action):
        target = self.targets[action]
        u_before = self.u()
        cost = self.control_cost * (target - temperature(self.velocities))**2
        for _ in range(self.md_steps):
            self.verlet(target)
        self.velocities -= self.velocities.mean(axis=0)
        self.step_index += 1
        self.previous = action
        self.total_cost += cost
        done = self.step_index >= self.horizon
        if self.reward_mode == "shaped":
            reward = u_before - self.u() - cost
        else:
            reward = -self.u() - self.total_cost if done else 0.0
        return self.state(), reward, done


if __name__ == "__main__":
    import time
    start = time.time()
    print("Final potential energy per particle of the greedy policy (100 episodes), 3 seeds")
    for name, method, mode in (("Monte Carlo, terminal reward", "mc", "terminal"),
                               ("SARSA, shaped reward", "sarsa", "shaped"),
                               ("Q-learning, shaped reward", "q-learning", "shaped")):
        scores, costs = [], []
        for seed in range(3):
            env = LennardJonesAnnealingEnv(reward_mode=mode, seed=10 + seed)
            Q, _ = train_table(env, method, episodes=800, decay=0.997, min_epsilon=0.03, seed=seed + 1)
            u, sd, _ = evaluate_rule(env, lambda s: int(np.argmax(Q[s])), episodes=100, seed=1000)
            scores.append(u)
        print(f"  {name:30s} u = {np.mean(scores):.4f} +/- {np.std(scores, ddof=1):.4f}")
    env = LennardJonesAnnealingEnv()
    print("Fixed target temperature (no learning):")
    for action, target in enumerate(env.targets):
        u, sd, g = evaluate_rule(env, lambda s, a=action: a, episodes=100, seed=1000)
        print(f"  T = {target:4.2f}:  u = {u:.4f} (std {sd:.4f})  return {g:.4f}")
    print(f"[{time.time() - start:.0f} s]")

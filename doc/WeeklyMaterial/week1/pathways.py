"""Three toy decision problems from the three application pathways (week 1).

Nothing is learned here.  Each example defines a state, a set of actions and
a reward, and compares a few hand-written policies.  The point is that the
three problems share one mathematical skeleton.

  1. Quantum technology:  prepare the qubit state |1> from |0> with pulses.
  2. Molecular dynamics:  steer a particle across the barrier of a double well.
  3. Robotics and control: keep an inverted pendulum upright in gusty wind.
"""
import numpy as np


# ------------------------------------------------------------ 1. a qubit
# |psi(theta)> = cos(theta/2)|0> + sin(theta/2)|1>; the target is theta = pi.
PULSES = {"small": np.pi / 12, "large": np.pi / 4, "stay": 0.0}
PULSE_COST = {"small": 0.02, "large": 0.10, "stay": 0.0}


def fidelity(theta, target=np.pi):
    return np.cos((theta - target) / 2) ** 2


def qubit_episode(policy, max_steps=8):
    """State: theta.  Action: a pulse.  Reward: gain in fidelity - pulse cost."""
    theta, thetas, rewards = 0.0, [0.0], []
    for t in range(max_steps):
        action = policy(theta, t)
        new_theta = min(theta + PULSES[action], np.pi)
        rewards.append(fidelity(new_theta) - fidelity(theta) - PULSE_COST[action])
        theta = new_theta
        thetas.append(theta)
    return np.array(thetas), np.array(rewards)


QUBIT_POLICIES = {
    "cautious": lambda theta, t: "small",
    "aggressive": lambda theta, t: "large" if theta < np.pi else "stay",
    "mixed": lambda theta, t: ("large" if theta < 0.75 * np.pi
                               else "small" if theta < np.pi else "stay"),
}


# ------------------------------------------------------- 2. a double well
# Overdamped Langevin dynamics in U(x) = (x^2 - 1)^2 with a control force.
def double_well_force(x):
    return -4 * x * (x**2 - 1)


def double_well_episode(policy, seed=4, dt=0.03, temperature=0.08,
                        max_steps=160, push=1.5, cost=0.01, exploitable=False):
    """State: x.  Action: push left (-1), nothing (0), push right (+1).
    Reward: progress towards x = 1 minus a force cost, +1 on arrival.

    With exploitable=True the bonus is paid at every step with x > 0.9 and
    the episode ends only at x > 0.95: a reward which pays for lingering.
    """
    rng = np.random.default_rng(seed)
    x, xs, rewards = -1.0, [-1.0], []
    for t in range(max_steps):
        action = policy(x, t)
        noise = np.sqrt(2 * temperature * dt) * rng.normal()
        new_x = float(np.clip(x + dt * (double_well_force(x) + push * action) + noise,
                              -1.8, 1.8))
        reward = abs(1 - x) - abs(1 - new_x) - cost * push * abs(action)
        arrived = new_x > 0.9
        if arrived:
            reward += 1.0                   # paid once: the episode ends here
        x = new_x
        xs.append(x)
        rewards.append(reward)
        if (new_x > 0.95) if exploitable else arrived:
            break
    return np.array(xs), np.array(rewards)


WELL_POLICIES = {
    "no control": lambda x, t: 0,
    "always push": lambda x, t: 1,
    "push until the barrier is crossed": lambda x, t: 1 if x < 0.0 else 0,
}


# ------------------------------------------------- 3. balancing in wind
def balance_episode(policy, seed=3, dt=0.04, duration=14.0, gravity=6.0,
                    damping=1.2, torque=8.0, wind_gain=2.2, max_angle=0.85):
    """State: angle theta and angular velocity omega.  Action: -1, 0, +1.
    Reward: -theta^2 - 0.05 omega^2 - 0.02 a^2; the episode ends at a fall."""
    rng = np.random.default_rng(seed)
    theta, omega, wind = 0.12, 0.0, 0.0
    thetas, rewards = [theta], []
    for t in range(int(duration / dt)):
        action = policy(theta, omega)
        wind = 0.92 * wind + 0.35 * rng.normal()
        omega += dt * (gravity * np.sin(theta) - damping * omega
                       + torque * action + wind_gain * wind)
        theta += dt * omega
        thetas.append(theta)
        rewards.append(-theta**2 - 0.05 * omega**2 - 0.02 * action**2)
        if abs(theta) > max_angle:
            break
    return np.array(thetas), np.array(rewards)


def stabilizing_policy(theta, omega):
    signal = theta + 0.35 * omega
    return -1 if signal > 0.04 else 1 if signal < -0.04 else 0


BALANCE_POLICIES = {"passive": lambda theta, omega: 0,
                    "feedback": stabilizing_policy}


if __name__ == "__main__":
    print("Qubit: final fidelity, return")
    for name, policy in QUBIT_POLICIES.items():
        thetas, rewards = qubit_episode(policy)
        print(f"  {name:11s} {fidelity(thetas[-1]):.3f}  {rewards.sum():+.3f}")
    print("Double well: final x, return, steps")
    for name, policy in WELL_POLICIES.items():
        xs, rewards = double_well_episode(policy)
        print(f"  {name:34s} {xs[-1]:+.2f}  {rewards.sum():+.3f}  {len(rewards)}")
    print("... with the bonus paid at every step with x > 0.9:")
    for name, policy in WELL_POLICIES.items():
        xs, rewards = double_well_episode(policy, exploitable=True)
        print(f"  {name:34s} {xs[-1]:+.2f}  {rewards.sum():+.3f}  {len(rewards)}")
    print("Balancing: time upright, return")
    for name, policy in BALANCE_POLICIES.items():
        thetas, rewards = balance_episode(policy)
        print(f"  {name:9s} {0.04 * len(rewards):5.2f}  {rewards.sum():+.2f}")

"""Mathematical and data-flow checks for the teaching example."""
import numpy as np
import torch
from ppo_oscillator import (Config, Oscillator, ActorCritic, returns_from_rewards,
                            collect_episodes, ppo_update, evaluate, initial_bank)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(123)
    c = Config(n_envs=4, horizon=8, epochs=1, minibatch=16)
    env = Oscillator(c, 3, 1)
    env.reset(np.array([[1., 0.]]*3))
    obs, reward, done = env.step(np.arange(3))
    np.testing.assert_allclose(env.v, [-.3, -.1, .1], atol=1e-7)
    np.testing.assert_allclose(env.x, [.97, .99, 1.01], atol=1e-7)
    np.testing.assert_allclose(reward, [-.10299, -.09811, -.11011], atol=1e-7)
    assert not done and obs.shape == (3, 3)
    for _ in range(7): obs, _, done = env.step(np.ones(3, dtype=int))
    assert done and np.all(obs[:, 2] == 0)
    try:
        env.step(np.ones(3, dtype=int))
        raise AssertionError('Post-terminal stepping should fail')
    except RuntimeError: pass
    print('PASS: hand-computed dynamics, rewards, clock and terminal boundary')

    r = torch.tensor([[-.1, 1.], [-.05, 2.], [-.02, 3.]])
    for gamma in [1., .7]:
        actual = returns_from_rewards(r, gamma)
        expected = torch.stack([sum(gamma**(k-t)*r[k] for k in range(t, 3)) for t in range(3)])
        torch.testing.assert_close(actual, expected)
    print('PASS: return recursion against direct sums, including the last step')

    ratio = torch.tensor([1.4, .6, .6, 1.4], requires_grad=True)
    advantage = torch.tensor([1., -1., 1., -1.])
    objective = torch.minimum(ratio*advantage, ratio.clamp(.8, 1.2)*advantage)
    objective.sum().backward()
    torch.testing.assert_close(objective, torch.tensor([1.2, -.8, .6, -1.4]))
    torch.testing.assert_close(ratio.grad, torch.tensor([0., 0., 1., -1.]))
    print('PASS: clipping values and gradient directions for both advantage signs')

    model = ActorCritic()
    assert sum(p.numel() for p in model.parameters()) == 1316
    batch = collect_episodes(model, Oscillator(c, c.n_envs, 5))
    assert batch['obs'].shape == (32, 3)
    assert all(not v.requires_grad for v in batch.values() if torch.is_tensor(v))
    old = {k: v.clone() for k, v in batch.items() if torch.is_tensor(v)}
    weights = [p.detach().clone() for p in model.parameters()]
    metrics = ppo_update(model, torch.optim.Adam(model.parameters(), lr=1e-3), batch, c)
    assert all(np.isfinite(v) for v in metrics.values())
    assert any(not torch.equal(p, w) for p, w in zip(model.parameters(), weights))
    for k, v in old.items(): torch.testing.assert_close(batch[k], v)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    print('PASS: detached frozen batch, finite gradients and actual weight update')

    state = torch.get_rng_state().clone()
    score1 = evaluate(model, c, initial_bank(8, 89))
    assert torch.equal(torch.get_rng_state(), state)
    score2 = evaluate(model, c, initial_bank(8, 89))
    assert score1 == score2
    assert not np.array_equal(initial_bank(8, 12001), initial_bank(8, 20261210))
    print('PASS: repeatable independent evaluation without changing training RNG')
    print('All five check groups passed.')


if __name__ == '__main__':
    main()

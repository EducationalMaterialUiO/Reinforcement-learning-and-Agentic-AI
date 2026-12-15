"""Minimal PPO-Clip for a dimensionless controlled oscillator.

Only PyTorch, NumPy and Matplotlib are required. No Gym or RL framework.
Full finite episodes, gamma=1, Monte Carlo returns; no hidden GAE/replay.
Run: python code/ppo_oscillator.py --out results/run_001 --seeds 7 19 42
Every output directory must be new. Training and evaluation use separate RNGs.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import hashlib
import json
import platform
import time

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


@dataclass
class Config:
    horizon: int = 80
    dt: float = 0.1
    damping: float = 0.15
    force: float = 2.0
    n_envs: int = 32
    hidden: int = 32
    updates: int = 120
    epochs: int = 4
    minibatch: int = 256
    lr: float = 3e-4
    clip_eps: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: float = 0.02
    gamma: float = 1.0


class Oscillator:
    """Vectorized finite-horizon task, with the clock included in observation.

    The semi-implicit Euler map below DEFINES the environment. All comparisons
    use this same map. No claim about continuum integration accuracy is made.
    States are fully observed; there is no process or measurement noise.
    All episodes terminate at horizon; no external truncation or early reset.
    """
    def __init__(self, config, n, seed):
        self.c = config
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self, initial=None):
        if initial is None:
            self.x = self.rng.uniform(-1.5, 1.5, self.n).astype(np.float32)
            self.v = self.rng.uniform(-1.0, 1.0, self.n).astype(np.float32)
        else:
            initial = np.asarray(initial, dtype=np.float32)
            assert initial.shape == (self.n, 2)
            self.x, self.v = initial[:, 0].copy(), initial[:, 1].copy()
        self.t = 0
        return self.observe()

    def observe(self):
        clock = np.full(self.n, 1 - self.t / self.c.horizon, np.float32)
        return np.stack((self.x / 1.5, self.v / 1.5, clock), axis=1)

    def step(self, action):
        if self.t >= self.c.horizon:
            raise RuntimeError("Episode ended; reset before stepping.")
        action = np.asarray(action)
        assert action.shape == (self.n,)
        assert np.all((action >= 0) & (action <= 2))
        assert np.all(action == action.astype(int))
        u = self.c.force * (action.astype(np.float32) - 1)
        self.v += self.c.dt * (-self.x - self.c.damping * self.v + u)
        self.x += self.c.dt * self.v
        reward = -self.c.dt * (self.x**2 + 0.1*self.v**2 + 0.02*u**2)
        self.t += 1
        terminated = self.t == self.c.horizon
        return self.observe(), reward.astype(np.float32), terminated


class ActorCritic(nn.Module):
    """Shared feedforward features; three policy logits and one scalar value."""
    def __init__(self, hidden=32):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(3, hidden), nn.Tanh(),
                                      nn.Linear(hidden, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, 3)
        self.critic = nn.Linear(hidden, 1)
        for layer in self.features:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.zeros_(self.actor.bias)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.zeros_(self.critic.bias)

    def forward(self, obs):
        h = self.features(obs)
        return Categorical(logits=self.actor(h)), self.critic(h).squeeze(-1)


def returns_from_rewards(rewards, gamma=1.0):
    """Time-major rewards [H,N]; final value is zero at a TRUE terminal state."""
    returns = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns


@torch.no_grad()
def collect_episodes(model, env):
    obs = env.reset()
    states, actions, logps, logits, values, rewards = [], [], [], [], [], []
    for _ in range(env.c.horizon):
        s = torch.as_tensor(obs)
        dist, value = model(s)
        action = dist.sample()
        states.append(s)
        actions.append(action)
        logps.append(dist.log_prob(action))
        logits.append(dist.logits)
        values.append(value)
        obs, reward, done = env.step(action.numpy())
        rewards.append(torch.as_tensor(reward))
    assert done
    reward = torch.stack(rewards)
    target = returns_from_rewards(reward, env.c.gamma)
    advantage = target - torch.stack(values)
    # The critic target stays in reward units. Only actor advantages are scaled.
    advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
    return dict(obs=torch.stack(states).flatten(0, 1),
                act=torch.stack(actions).flatten(),
                old_logp=torch.stack(logps).flatten(),
                old_logits=torch.stack(logits).flatten(0, 1),
                target=target.flatten(), adv=advantage.flatten(),
                episode_return=reward.sum(0).mean().item())


def ppo_update(model, optimizer, batch, config):
    """Fixed old log probabilities, targets and advantages throughout all epochs."""
    n = len(batch['act'])
    for epoch in range(config.epochs):
        order = torch.randperm(n)
        for idx in order.split(config.minibatch):
            dist, value = model(batch['obs'][idx])
            ratio = (dist.log_prob(batch['act'][idx]) - batch['old_logp'][idx]).exp()
            advantage = batch['adv'][idx]
            raw = ratio * advantage
            clipped = ratio.clamp(1-config.clip_eps, 1+config.clip_eps) * advantage
            actor_loss = -torch.minimum(raw, clipped).mean()
            value_loss = (value - batch['target'][idx]).square().mean()
            entropy = dist.entropy().mean()
            loss = actor_loss + config.value_coef*value_loss - config.entropy_coef*entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
        with torch.no_grad():
            dist, value = model(batch['obs'])
            old = Categorical(logits=batch['old_logits'])
            kl = torch.distributions.kl_divergence(old, dist).mean().item()
        # Stops subsequent epochs; does not undo the last epoch or impose a bound.
        if kl > config.target_kl:
            break
    with torch.no_grad():
        ratio = (dist.log_prob(batch['act']) - batch['old_logp']).exp()
        clip_fraction = ((ratio-1).abs() > config.clip_eps).float().mean().item()
        value_mse = (value - batch['target']).square().mean().item()
    return dict(kl=kl, clip_fraction=clip_fraction, value_mse=value_mse,
                entropy=dist.entropy().mean().item(), epochs_used=epoch+1)


def initial_bank(n, seed, x_scale=1.5, v_scale=1.0):
    rng = np.random.default_rng(seed)
    return np.column_stack((rng.uniform(-x_scale, x_scale, n),
                            rng.uniform(-v_scale, v_scale, n))).astype(np.float32)


@torch.no_grad()
def evaluate(model, config, initial, policy='stochastic', seed=9001, trace=False):
    """Separate initial bank and RNG; evaluating never changes training RNG state."""
    env = Oscillator(config, len(initial), seed)
    obs = env.reset(initial)
    rng = np.random.default_rng(seed)
    total = np.zeros(len(initial))
    xs, vs, us = [env.x.copy()], [env.v.copy()], []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for _ in range(config.horizon):
            if policy == 'random':
                action = rng.integers(0, 3, env.n)
            elif policy == 'zero':
                action = np.ones(env.n, dtype=int)
            elif policy == 'feedback':
                force = np.array([-config.force, 0, config.force])
                desired = -2*env.x - 2*env.v
                action = np.abs(desired[:, None] - force).argmin(axis=1)
            else:
                dist, _ = model(torch.as_tensor(obs))
                action = (dist.sample() if policy == 'stochastic'
                          else dist.probs.argmax(-1)).numpy()
            obs, reward, done = env.step(action)
            total += reward
            xs.append(env.x.copy()); vs.append(env.v.copy())
            us.append(config.force*(action-1))
    result = dict(mean_return=float(total.mean()),
                  std_return=float(total.std(ddof=1)) if len(total)>1 else 0.0,
                  return_per_episode=total.tolist(),
                  final_radius_mean=float(np.sqrt(env.x**2+env.v**2).mean()),
                  success_fraction=float(np.mean(np.sqrt(env.x**2+env.v**2)<0.1)))
    if trace:
        result.update(x=np.asarray(xs).tolist(), v=np.asarray(vs).tolist(),
                      u=np.asarray(us).tolist())
    return result


def train(seed, config, out_dir):
    assert config.gamma == 1.0, 'This teaching objective uses finite-horizon gamma=1.'
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    env = Oscillator(config, config.n_envs, seed+1000)
    model = ActorCritic(config.hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    validation = initial_bank(128, 12001)
    history = []
    initial_score = evaluate(model, config, validation)['mean_return']
    history.append(dict(update=0, interactions=0, validation_return=initial_score))
    start = time.perf_counter()
    for update in range(1, config.updates+1):
        batch = collect_episodes(model, env)
        row = ppo_update(model, optimizer, batch, config)
        row.update(update=update, interactions=update*config.horizon*config.n_envs,
                   training_return=batch['episode_return'])
        if update % 5 == 0 or update == config.updates:
            row['validation_return'] = evaluate(model, config, validation)['mean_return']
        history.append(row)
        if update % 20 == 0 or update == config.updates:
            print(f"seed={seed} update={update} validation={row.get('validation_return', float('nan')):.3f}", flush=True)
    elapsed = time.perf_counter()-start
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir/f'policy_seed_{seed}.pt')
    # Test set is used only after the final scheduled update; no best-seed selection.
    test = initial_bank(256, 20261210)
    scores = {policy: evaluate(model, config, test, policy)
              for policy in ['stochastic', 'greedy', 'random', 'zero', 'feedback']}
    result = dict(seed=seed, elapsed_seconds=elapsed, config=asdict(config),
                  parameter_count=sum(p.numel() for p in model.parameters()),
                  history=history, test=scores)
    (out_dir/f'seed_{seed}.json').write_text(json.dumps(result, indent=2))
    return model, result


def make_figures(results, model, config, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':12, 'axes.spines.top':False,
                         'axes.spines.right':False, 'savefig.bbox':'tight'})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = ['#166b91','#b85d23','#6b4c9a']
    fig, ax = plt.subplots(figsize=(8.6,4.4))
    for i, result in enumerate(results):
        rows = [r for r in result['history'] if 'validation_return' in r]
        ax.plot([r['interactions'] for r in rows], [r['validation_return'] for r in rows],
                label=f"PPO seed {result['seed']}", color=colors[i%len(colors)])
    bank = initial_bank(128,12001)
    for mode,label,c in [('random','Uniform random','#999999'),('zero','No force','#bb7777'),
                          ('feedback','Quantized feedback','#252525')]:
        val=evaluate(model,config,bank,mode)['mean_return']
        ax.axhline(val,ls='--',lw=1.2,label=label,color=c)
    ax.set(xlabel='Training environment transitions',ylabel='Mean validation return (higher is better)')
    ax.legend(fontsize=9,ncol=2);ax.grid(alpha=.18)
    fig.savefig(out_dir/'learning_curves.pdf');plt.close(fig)

    fig,axs=plt.subplots(1,2,figsize=(10,4))
    times=np.arange(config.horizon+1)*config.dt
    for mode,label,col in [('stochastic','PPO sampled',colors[0]),('feedback','Feedback','#252525'),('zero','No force','#b85d23')]:
        tr=evaluate(model,config,[[1.2,0.6]],mode,seed=73,trace=True)
        axs[0].plot(times,np.asarray(tr['x'])[:,0],label=label,color=col)
        axs[1].plot(times,np.asarray(tr['v'])[:,0],label=label,color=col)
    for ax,ylabel in zip(axs,['Position x','Velocity v']):
        ax.set(xlabel='Dimensionless time',ylabel=ylabel);ax.grid(alpha=.18)
    axs[0].legend(fontsize=10)
    fig.tight_layout();fig.savefig(out_dir/'trajectories.pdf');plt.close(fig)

    from matplotlib.colors import ListedColormap
    x=np.linspace(-1.5,1.5,141);v=np.linspace(-1.5,1.5,141)
    xx,vv=np.meshgrid(x,v)
    obs=np.column_stack([xx.ravel()/1.5,vv.ravel()/1.5,np.ones(xx.size)]).astype(np.float32)
    with torch.no_grad():
        dist,_=model(torch.as_tensor(obs));p=dist.probs.numpy()
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    cmap=ListedColormap(['#4575b4','#f7f7f7','#d95f02'])
    im=axs[0].imshow(p.argmax(1).reshape(xx.shape),origin='lower',extent=[-1.5,1.5,-1.5,1.5],cmap=cmap,vmin=-.5,vmax=2.5,aspect='auto')
    cb=fig.colorbar(im,ax=axs[0],ticks=[0,1,2]);cb.ax.set_yticklabels(['-2','0','+2']);cb.set_label('Greedy force')
    im=axs[1].imshow(p.max(1).reshape(xx.shape),origin='lower',extent=[-1.5,1.5,-1.5,1.5],vmin=1/3,vmax=1,cmap='viridis',aspect='auto')
    fig.colorbar(im,ax=axs[1],label='Largest action probability')
    for ax in axs:ax.set(xlabel='Position x',ylabel='Velocity v')
    fig.tight_layout();fig.savefig(out_dir/'policy_map.pdf');plt.close(fig)

    r=np.linspace(.3,1.7,301)
    fig,axs=plt.subplots(1,2,figsize=(9,3.6))
    for ax,a in zip(axs,[1,-1]):
        ax.plot(r,r*a,'--',color='#888888',label='Unclipped')
        ax.plot(r,np.minimum(r*a,np.clip(r,.8,1.2)*a),color='#166b91',lw=2,label='PPO-Clip')
        for b in [.8,1.2]:ax.axvline(b,color='#aaaaaa',lw=.8)
        ax.set(title=f'Advantage = {a:+d}',xlabel='Probability ratio',ylabel='Surrogate term')
        ax.legend(fontsize=9);ax.grid(alpha=.15)
    fig.tight_layout();fig.savefig(out_dir/'ppo_clipping.pdf');plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--seeds',type=int,nargs='+',default=[7,19,42])
    parser.add_argument('--updates',type=int,default=120)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    config=Config(updates=args.updates)
    results=[]; first_model=None
    for seed in args.seeds:
        model,result=train(seed,config,args.out)
        results.append(result)
        if first_model is None:first_model=model
    make_figures(results,first_model,config,args.out/'figures')
    summary={mode:{'means':[r['test'][mode]['mean_return'] for r in results],
                   'mean':float(np.mean([r['test'][mode]['mean_return'] for r in results]))}
             for mode in results[0]['test']}
    metadata=dict(config=asdict(config),seeds=args.seeds,python=platform.python_version(),
                  torch=torch.__version__,numpy=np.__version__,platform=platform.platform(),
                  device='cpu',threads=1,validation_bank_seed=12001,test_bank_seed=20261210,
                  validation_episodes=128,test_episodes=256,
                  checkpoint='Final scheduled update for every seed',
                  plotted_policy_seed=args.seeds[0],summary=summary,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()

"""Build a self-contained notebook from the exact demonstration source."""
from pathlib import Path
import ast
import json
import uuid

root = Path(__file__).resolve().parents[1]
source = (root/'code/ppo_oscillator.py').read_text()
lines = source.splitlines(keepends=True)
tree = ast.parse(source)
definitions = {node.name: ''.join(lines[min([node.lineno]+[d.lineno for d in getattr(node,'decorator_list',[])])-1:node.end_lineno])
               for node in tree.body if isinstance(node,(ast.ClassDef,ast.FunctionDef))}
imports = '\n'.join(ast.get_source_segment(source,n) for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom)))
cells=[]
def md(text):
    cells.append(dict(cell_type='markdown',id=uuid.uuid4().hex[:8],metadata={},source=text.splitlines(keepends=True)))
def code(text):
    cells.append(dict(cell_type='code',id=uuid.uuid4().hex[:8],metadata={},source=text.splitlines(keepends=True),execution_count=None,outputs=[]))
def defs(*names):
    code('\n\n'.join(definitions[n] for n in names))

md(r'''# FYS4425/9425: From a feedforward network to PPO

This notebook assumes familiarity with feedforward networks, backpropagation and Adam.
We control a dimensionless damped oscillator with three possible forces. All functions
are included below, copied directly from `code/ppo_oscillator.py`; no RL framework,
Gymnasium environment, downloaded dataset or network service is required.

The task has 80 decisions and **gamma = 1**. We use complete Monte Carlo returns,
not GAE. The included output was produced by executing the cells in order in a fresh
Python process. A new execution creates a new result directory.

Install PyTorch, NumPy and Matplotlib in your notebook's environment before starting.
The slide results used Python 3.12.12, PyTorch 2.7.0, NumPy 2.3.5 and Matplotlib 3.10.8.
''')
code(imports+'\nimport matplotlib.pyplot as plt\nfrom datetime import datetime\nimport uuid\ntorch.set_num_threads(1)\nprint("PyTorch", torch.__version__, "NumPy", np.__version__)')
md(r'''## 1. The environment defines the scientific task

State: $S_t=(x_t,v_t,1-t/H)$. The network receives $(x_t/1.5,v_t/1.5,1-t/H)$.
Action indices $a=0,1,2$ map to forces $u=2(a-1)$.

$$v_{t+1}=v_t+0.1(-x_t-0.15v_t+u_t),\qquad x_{t+1}=x_t+0.1v_{t+1}.$$
$$R_{t+1}=-0.1(x_{t+1}^2+0.1v_{t+1}^2+0.02u_t^2).$$

The discrete update defines the task. There is no process or observation noise.
The horizon is a true task end, so its future value is zero. The remaining time
is observed to make this finite-horizon formulation Markov.
''')
defs('Config','Oscillator')
code('''c = Config()
env = Oscillator(c, n=3, seed=1)
env.reset(np.array([[1.0, 0.0]]*3))
obs, rewards, terminated = env.step(np.arange(3))
print("force     next x    next v     reward")
for i in range(3):
    print(f"{2*(i-1):5d}     {env.x[i]:6.3f}    {env.v[i]:6.3f}    {rewards[i]:.5f}")
np.testing.assert_allclose(rewards, [-.10299, -.09811, -.11011], atol=1e-7)
''')
md(r'''## 2. A familiar neural network with two outputs

The shared feature network has two 32-unit tanh layers. The actor produces three
logits; `Categorical` converts them into a probability distribution over forces.
The critic outputs one scalar estimate of future return. There are 1316 parameters.

The sampled action is not differentiated. We later differentiate its log probability.
''')
defs('ActorCritic','returns_from_rewards')
code('''torch.manual_seed(7)
model = ActorCritic()
dist, value = model(torch.tensor([[1.0/1.5, 0.0, 1.0]]))
print("Parameters:", sum(p.numel() for p in model.parameters()))
print("Probabilities:", dist.probs.detach().numpy())
print("Sample action:", dist.sample().item())
print("Initial critic estimate:", value.item())
print("Returns:", returns_from_rewards(torch.tensor([[-.1], [-.05], [-.02]])).flatten())
''')
md(r'''## 3. Collect experience and construct fixed training targets

For a full episode, $G_t=R_{t+1}+G_{t+1}$, with $G_H=0$.
The raw advantage is $G_t-V_{\rm old}(S_t)$; we standardize it for the actor only.
The critic's targets remain in the original reward units.

Collect under `no_grad()`. Keep actions, old log probabilities, advantages and
targets fixed throughout all minibatches and epochs. Never resample the actions
when evaluating their new log probabilities.
''')
defs('collect_episodes','ppo_update')
md(r'''## 4. PPO reuses the batch through a clipped surrogate

$$\rho_t=\exp[\log\pi_\theta(A_t\mid S_t)-\log\pi_{\rm old}(A_t\mid S_t)]$$
$$L^{\rm clip}=\widehat{\mathbb E}_t\min\left(\rho_t\widehat A_t,
\operatorname{clip}(\rho_t,0.8,1.2)\widehat A_t\right).$$

We minimize $-L^{\rm clip}+0.5\,\mathrm{MSE}(V,G)-0.01\,\mathcal H(\pi)$.
Clipping changes the incentive in the loss; it is not a hard constraint on KL
divergence or a guarantee of improved reward. We additionally monitor exact
categorical KL on the old states after each epoch.

The following helpers train the policy and evaluate it against random actions,
no force, and a quantized feedback rule using the same action set and objective.
''')
defs('initial_bank','evaluate','train','make_figures')
md('''## 5. Train a complete run

The default below matches one of the slide runs. Change `updates` to 20 for a
quick demonstration, but expect a weaker policy. The full slide comparison uses
three independent seeds (7, 19 and 42), each trained for 120 updates.

Training calls use independent initial conditions. Validation uses 128 fixed
starts. Test evaluation uses a different bank of 256 starts after the final
scheduled update, with no selection of the best checkpoint or best seed.
''')
code('''config = Config(updates=120)
run_dir = Path("ppo_notebook_runs") / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6])
run_dir.mkdir(parents=True, exist_ok=False)
model, result = train(seed=7, config=config, out_dir=run_dir)
print("Result directory:", run_dir)
print("Training transitions:", config.updates*config.horizon*config.n_envs)
''')
md(r'''## 6. Evaluate physical outcomes as well as reward

The final radius is $\sqrt{x_H^2+v_H^2}$. A separate success diagnostic is the
fraction with radius below 0.1; it does not determine the training reward.
This is a deterministic simulator experiment, not actual hardware execution.
The feedback gains are hand-chosen rather than optimized.
''')
code('''print("Policy          mean return    mean radius    radius<0.1")
for name, scores in result['test'].items():
    print(f"{name:14s} {scores['mean_return']:11.4f} {scores['final_radius_mean']:13.4f} {scores['success_fraction']:13.3f}")
rows = [r for r in result['history'] if 'validation_return' in r]
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot([r['interactions'] for r in rows], [r['validation_return'] for r in rows], label='PPO seed 7')
validation = initial_bank(128, 12001)
for mode in ['random', 'zero', 'feedback']:
    ax.axhline(evaluate(model, config, validation, mode)['mean_return'], linestyle='--', label=mode)
ax.set(xlabel='Training environment transitions', ylabel='Mean validation return')
ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); plt.show()
''')
code('''fig, ax = plt.subplots(figsize=(8, 4))
for mode in ['stochastic', 'feedback', 'zero']:
    trace = evaluate(model, config, [[1.2, .6]], mode, seed=73, trace=True)
    ax.plot(np.arange(config.horizon+1)*config.dt, np.array(trace['x'])[:,0], label=mode)
ax.set(xlabel='Dimensionless time', ylabel='Position x', title='One fixed illustrative initial condition')
ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); plt.show()
''')
md(r'''## 7. The bridge to agentic AI

Our trained MLP is a narrow RL agent: it observes, chooses a force, and acts.
A scientific tool agent can instead choose `measure_decay`, `fit_damping`,
`test_controller`, or `save_report`. Its observations include tool results and
its memory records previous experiments. This proposed extension is not an LLM
experiment performed by this notebook.

An execution loop can change observations and memory while keeping model weights
fixed. RL training additionally updates the policy from evaluated trajectories.
Tool use does not, by itself, imply reinforcement learning.

### Exercises

1. Change the force penalty in `Oscillator.step` and retrain; state the new objective.
2. Remove velocity from the observation. Why is a feedforward controller now missing information?
3. Evaluate a fixed trained policy at a different damping coefficient without retraining.
4. Implement GAE and verify that lambda=1 gives the full-return advantage at a true terminal state.
5. Propose an observable, independently checked reward for selecting scientific tools.

### References

- Schulman et al., [PPO](https://arxiv.org/abs/1707.06347) (2017).
- Schulman et al., [GAE](https://arxiv.org/abs/1506.02438) (ICLR 2016).
- PyTorch, [Probability distributions](https://docs.pytorch.org/docs/stable/distributions.html).
- Yao et al., [ReAct](https://arxiv.org/abs/2210.03629) (ICLR 2023).
''')
nb=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
        language_info=dict(name='python',version='3.12.12'),source_module='code/ppo_oscillator.py'),nbformat=4,nbformat_minor=5)
out=root/'notebooks/PPO_oscillator_input.ipynb'
out.write_text(json.dumps(nb,indent=1))
print(out)

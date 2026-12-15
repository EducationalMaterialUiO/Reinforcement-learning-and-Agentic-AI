# Teaching guide

The intended audience knows neural networks but may never have trained a controller. The main narrative is: specify a scientific task, turn network outputs into actions, collect experience, construct a differentiable objective, inspect physical behaviour, then generalize the interaction loop to scientific tools.

## Suggested pacing for the expanded 92-slide deck

Use the full deck as four sessions of approximately 45–60 minutes, allowing time for questions and hand calculations. It is also a reference deck from which an introductory lecture can be selected.

| Session | Revised slides | Focus |
|---|---|---|
| 1 | 1–24 | Course overview, RL vocabulary, oscillator, state and horizon, reward and one-step arithmetic |
| 2 | 25–45 | Actor and critic, logits, sampling, returns, expected objective, policy gradient and baseline |
| 3 | 46–63 | Probability ratios, advantage standardization, PPO clipping, losses, batches and code |
| 4 | 64–84 | Evaluation, trajectories, policy maps, scientific agents and laboratory work |
| Supplement | 85–92 | Baseline identity, discounting, GAE, termination, KL, applications and references |

For a 60-minute overarching introduction, a suggested 29-slide route is **1–7, 10–11, 14, 18–19, 24–27, 29–33, 37, 42, 57, 68–69, 72, 77–78**. Treat it as a selective overview and leave the full PPO derivation for the next lecture. The last two slides explicitly connect the oscillator to scientific agents. If the policy-map figure is shown, include its explanation on slides 72–75 together rather than displaying a map without context.

The document `slide_revision_map.md` maps every original slide number to its new location. Original slide 3 remains slide 3; original slides 30, 31 and 32 are now 66–68, 69–71 and 72–75 respectively.

For a live demonstration, open the executed notebook first so that useful plots are visible even if a local software installation takes time. Then rerun the training cell. Twenty updates are enough to show improvement in the recorded setup; use 120 to match the complete experiment. CPU times depend on the machine and library versions.

## Explanations to emphasize

### From a supervised network to an actor

The layers and backpropagation are familiar. The network's three outputs are logits, not predicted physical coordinates or supervised labels. A categorical distribution samples an action. The environment returns a scalar reward and the next observation. Initially the logits are close to zero, so all three forces are explored.

The critic is a regression head estimating future return. It does not supply or change the reward. The reward is an explicit part of the scientific task.

### Why an oscillator?

Position and velocity are familiar physical variables. A static input-output rule can nevertheless solve a sequential task because each action changes the future state presented to the same network. The clock is included because this is a finite-horizon task: an action with one step remaining can have a different value from the same action early in the episode.

All calculations use the stated discrete update. The lesson does not test continuum integration accuracy. Mechanical energy is not the reward: the objective penalizes position, velocity and forcing with specified weights.

### Where the gradient comes from

Do not attempt to differentiate through `dist.sample()` or through the NumPy simulator. The score-function identity differentiates the log probability of the sampled decision. A return measures its downstream consequence. Subtracting an action-independent state baseline leaves the expected score-function gradient unchanged while often reducing variance.

The illustrative sign example on slides 42–43 uses raw advantages. Slide 47 then explains centering and scaling across the batch. The following PPO equations use the standardized advantage, written with a tilde, to agree with the code. That practical finite-batch transformation is not itself the exact baseline identity. The old critic values, advantages, returns and log probabilities are detached and fixed during the PPO update.

The actor and critic have separate heads but shared hidden layers. Thus the actor parameters and critic parameters overlap in the shared representation. Both loss terms can change those features.

### What makes this PPO?

The old policy collects a batch. Several minibatch optimization passes use that same batch. The likelihood ratio compares the probability of each stored action under the current policy with its probability under the old policy. The clipped minimum removes the incentive for an excessive favourable probability change, with the plateau on different sides for positive and negative advantages.

Clipping is not a hard constraint on the probability ratio or KL divergence. Shared parameters, other samples, entropy and critic updates can all change probabilities. The optional KL check stops later epochs, but does not undo an epoch already completed. The old-state action ratio is a local surrogate, not an exact importance correction of every shifted trajectory distribution.

The example uses full Monte Carlo returns so that students can see every target without first learning TD or GAE. It is still PPO-Clip. GAE is a useful subsequent exercise and connects directly to the existing MC/TD and deep-RL material.

### Reading the results responsibly

The learning curves use a separate bank of 128 validation starts. The held-out comparison uses 256 different starts only after the final scheduled update. All three seeds appear in the figures and aggregate. The plotted trajectory and policy map use seed 7, chosen as the first listed seed rather than the best-performing one.

The table's ± values are sample standard deviations of three seed-level mean returns. They are neither confidence intervals nor standard deviations across individual episodes. Each stochastic policy is evaluated using a fixed independent action RNG, so the experiment does not exhaustively quantify action-sampling uncertainty.

The feedback rule rounds the requested force `−2*x − 2*v` to the nearest available force. It shares the same action set, observations, objective and horizon with PPO, but its gains are not tuned. The results establish learning and improvement over these particular baselines, not a general superiority over control theory.

### Connecting to agentic AI

Use “agent” operationally: a system chooses actions, observes their consequences and pursues an objective over multiple steps. A scientific action might be a simulation, parameter fit or measurement request rather than a force. Its observations include tool results; its memory records previous experiments and unresolved questions.

Separate two loops on the board. In execution, observations and memory change while network weights may remain fixed. In training, trajectories and evaluated outcomes drive parameter updates. A language-model agent can use tools without learning by PPO during execution. A fixed workflow can also call tools; adaptive selection of the next step is the relevant distinction for the proposed agent example.

PPO could train a small policy that selects among a finite menu of tools if repeated tasks, action probabilities and reliable rewards are available. Training a full language model is a much larger undertaking and is not demonstrated here. Under partial observation, a recurrent policy, a state estimator or a Bayesian belief may be needed; merely placing more text in context does not establish a sufficient Markov state.

## Exercise answers and extensions

1. **One step from (1,0).** For forces −2, 0, +2, the next velocities are −0.3, −0.1, +0.1 and positions 0.97, 0.99, 1.01. Rewards are −0.10299, −0.09811, −0.11011. Zero force wins immediately. The preferred multi-step decision also depends on subsequent movement, forcing and remaining time; the one-step calculation does not prove which complete policy is best.
2. **Gradients and frozen quantities.** New log probabilities, new critic values and entropy require gradients. Stored observations and action indices are data; old log probabilities, old values, returns and advantages do not require gradients. If the denominator is recomputed as the current policy, the ratio stops representing a fixed old-policy reference. If one resamples actions, the return is attached to the wrong action.
3. **Increase force cost.** Change the coefficient in `Oscillator.step`, retrain under the new task and evaluate all baselines with that same coefficient. Less forcing is a plausible outcome, not a guaranteed monotonic property of every learned trajectory. Do not compare numerical returns across different reward functions as though they measured the same objective.
4. **Hide velocity.** Two physical states with the same position can require different forces. Update both the observation construction and network input size if removing a feature. A single position observation is insufficient; several observations can help estimate velocity. A recurrent network or explicit filter is a natural extension. Retrain after changing the policy's input.
5. **Change damping.** Evaluate the existing checkpoint under several damping values, retaining the original reward and test bank. Separate robustness without retraining from adaptation with retraining. If damping is unknown and fixed per episode, it becomes a latent parameter and previous transitions may help infer it.
6. **GAE.** With zero terminal value, summing TD residuals at lambda=1 telescopes to `G_t − V_old(S_t)`. Check this identity numerically before comparing learning curves. A genuine sampling cutoff requires a bootstrap value from the final observed state, never from a reset state.
7. **Tool-agent reward.** One possible design scores controller cost on an independent validation bank, subtracts measurement/simulation costs and imposes explicit failure penalties. A generated report claiming success is not an independent outcome measurement. Keep final evaluation separate from the data used to choose the controller.

For all extensions, create a fresh output directory, preserve parameters and seeds, and distinguish changes to the learning method from changes to the scientific task.

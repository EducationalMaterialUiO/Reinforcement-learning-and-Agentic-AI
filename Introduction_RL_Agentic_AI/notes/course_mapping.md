# Connection to the supplied FYS4425 course

Reviewed course location: `/Users/mhjensen/Teaching/FYS4425`. The source inventory records hashes as of preparation on 10 December 2026. The original course files were read, not modified or copied into this package.

Several supplied PDF titles use the older course code FYS4411. This new lecture consistently uses the requested FYS4425/9425 designation.

| Existing material | Connection in the new lecture |
|---|---|
| README schedule; Week 1 notebook; Lecture 1, “From Predictions to Actions” | Prediction versus action, environment feedback, rewards and scientific examples (slides 1–9) |
| Weeks 2–3 notebooks; MC/TD and policy material | Return, value, advantage and policy-gradient formulation (12–18); later GAE supplement (44) |
| Weeks 4–5 notebooks; Lecture 4, “Intro to deep RL”; Lecture 5, “Function Approximation” | Feedforward actor–critic, PyTorch and PPO (10–11, 19–28) |
| Weeks 6–7 notebooks | Uncertain parameters, state information and Bayesian beliefs (37, 47) |
| Weeks 8–9 notebooks | Physical control, quantum applications and other scientific uses (5–9, 31–33, 47) |
| Lecture 10, “RL summary and intro to Agents” | Bridge from the RL loop to tool-selection decisions (34–38) |
| Week 11 notebook; Lecture 11, “Intro to Agentic AI” | Execution versus training; memory and tool observations (34–37) |
| Week 12 notebook; Lecture 12, “AI Tools for Scientific Discovery” | Scientific tool example and independently verified outcomes (36, 38–39) |
| Week 13 notebook; Lecture 13, “Designing and Building AI Agents” | Budgets, termination, scientific validation and whole-task evaluation (36–39) |

The oscillator implementation, hand calculation, network, three-run experiment and plots are new worked teaching material. The existing weekly material provides the course structure and wider conceptual background. The supplied notebooks were inspected as course sources, not rerun as part of this package's validation.

## External primary references

- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), 2017: clipped objective and actor–critic loss.
- Schulman et al., [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438), ICLR 2016: TD-residual and lambda-return connection in the supplement.
- [PyTorch distribution documentation](https://docs.pytorch.org/docs/stable/distributions.html): categorical sampling, log probabilities and entropy; implementation tested with PyTorch 2.7.0.
- [OpenAI Spinning Up: PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html): practical PPO-Clip explanation and KL monitoring.
- Yao et al., [ReAct](https://arxiv.org/abs/2210.03629), ICLR 2023: language-model interaction with external environments and tools.
- Anthropic, [Building Effective Agents](https://www.anthropic.com/research/building-effective-agents), 2024: practical distinction between workflows and agents.
- Sutton and Barto, *Reinforcement Learning: An Introduction*, second edition, 2018, available in the course Literature folder: general background and further reading.

The papers and documentation above were consulted directly. The scientific tool-agent example is an educational proposal, not a replication of the cited agent experiments.

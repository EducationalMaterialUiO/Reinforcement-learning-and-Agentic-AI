# Slide revision map

The expanded deck has 92 slides. Original slides 2–32 are expanded below. The later agentic-AI material and supplements remain after the expanded introduction.

| Original slide | Revised slides | Topics |
|---|---|---|
| 1 | 1 |  |
| 2 | 2 | An overview, with one example followed all the way through |
| 3 | 3 | Where this introduction fits in the course |
| 4 | 4–9 | From prediction to decisions with consequences; The agent, environment and policy; The symbols describe one interaction step; What does a stochastic policy mean?; States, observations and the Markov property; The basic ingredients form a decision problem |
| 5 | 10–12 | The external force is a decision variable; What does ``at rest near the origin'' mean?; Constant forcing, periodic forcing and braking differ |
| 6 | 13 | Two loops: act now, learn between batches |
| 7 | 14–18 | Time step, horizon and clock are different quantities; Why choose 80 decisions?; The simulator advances velocity, then position; How does an episode start and end?; Why must the state include velocity and time remaining? |
| 8 | 19–22 | Reward is the negative cost of one step; Why square position, velocity and force?; Why multiply the cost by the time step?; Changing the reward changes what ``good control'' means |
| 9 | 23–24 | One action worked out line by line; Compare all three immediate outcomes |
| 10 | 25–28 | One feedforward network, two different questions; Why does the actor produce three logits?; Why does the critic produce only one value?; How shared features feed the two output heads |
| 11 | 29–31 | An action index is just a label for a force; Softmax turns three scores into three probabilities; Sampling and choosing the largest probability differ |
| 12 | 32–33 | Reward describes one step; return describes what follows; Compute returns backwards after an episode |
| 13 | 34–35 | The objective averages over many possible episodes; What do sampled episodes tell us? |
| 14 | 36 | Where this method sits in reinforcement learning |
| 15 | 37–39 | The actor learns by changing action probabilities; Why does a log probability appear?; For a trajectory, differentiate only the policy factors |
| 16 | 40–41 | The critic supplies a reference level for each state; Why subtracting a state baseline is legitimate |
| 17 | 42–43 | A negative return can still be better than expected; A numerical look at one actor-gradient contribution |
| 18 | 44–45 | Training the critic is a regression problem; Which quantities stay fixed during an update? |
| 19 | 46–48 | Why does PPO compare old and current probabilities?; The implementation standardizes actor advantages; The probability ratio defines a local objective |
| 20 | 49–51 | Clipping removes the incentive for overly large changes; Positive advantage: stop rewarding a large increase; Negative advantage: stop rewarding a large decrease |
| 21 | 52–53 | Read the clipping graph for positive advantage; Read the clipping graph for negative advantage |
| 22 | 54–56 | Entropy encourages continued exploration; Combine the actor and critic objectives into one loss; Three different controls on the update |
| 23 | 57–58 | Collect one batch of experience; Use the batch, then collect fresh experience |
| 24 | 59 | The simulator code follows the three equations |
| 25 | 60 | The actor and critic are ordinary PyTorch layers |
| 26 | 61 | Record a decision while the policy is frozen |
| 27 | 62 | The PPO code implements the two competing terms |
| 28 | 63 | What exactly produced the reported results? |
| 29 | 64–65 | How to read a learning curve; The learning curves show improvement during training |
| 30 | 66–68 | Which policies are being compared?; What do the two performance columns measure?; Interpret the held-out test comparison |
| 31 | 69–71 | One trajectory: follow position as physical time passes; The velocity plot tells us whether motion has settled; The applied force changes throughout the episode |
| 32 | 72–75 | A policy map asks what the network would do at each state; First map: colour identifies the most likely force; Second map: colour shows how concentrated the policy is; Read the network's outputs at three marked points |
| 33 | 76 | What this example establishes, and what to test next |
| 34 | 77 | The same interaction language extends to scientific agents |
| 35 | 78 | Acting with feedback and learning weights are different loops |
| 36 | 79 | A concrete extension: choosing scientific tools |
| 37 | 80 | Partial observation changes the information problem |
| 38 | 81 | How reinforcement learning and agentic AI can help each other |
| 39 | 82 | Evaluate the complete scientific task |
| 40 | 83 | A short classroom exercise and a laboratory extension |
| 41 | 84 | Run and modify the example |
| 42 | 85 | Supplement: the baseline identity |
| 43 | 86 | Supplement: be precise about the discount convention |
| 44 | 87 | Supplement: from Monte Carlo returns to TD and GAE |
| 45 | 88 | Supplement: a task end is different from a sampling cutoff |
| 46 | 89 | Supplement: monitoring the size of a policy update |
| 47 | 90 | Supplement: moving toward physical-science applications |
| 48 | 91 | Supplement: checks behind the demonstration |
| 49 | 92 | Reading and links |

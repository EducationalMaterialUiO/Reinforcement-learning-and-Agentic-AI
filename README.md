# Reinforcement Learning and AI Agents for the Physical Sciences

This repository contains information about the course FYS4425/9425 at
the University of Oslo, Norway (Computational Physics II:
Reinforcement Learning and AI Agents for the Physical Sciences),
spanning from weekly plans to lecture material and various reading
assignments. The official course page is at
https://www.uio.no/studier/emner/matnat/fys/FYS4425/.

The first part of the course deals with reinforcement learning (RL)
and includes topics like Markov decision processes, value functions
and the Bellman equations, dynamic programming, Monte Carlo and
temporal-difference learning, deep reinforcement learning with
value-based, policy-gradient and actor-critic methods, and Bayesian
reinforcement learning, with applications in quantum technology,
molecular dynamics and control.  The second part is about AI
agents. These are systems built around language models which work with
simulations, data and scientific software. Throughout we emphasize
physical principles, the design of the reward, and reproducibility,
and we compare with established numerical methods.

The schedule below is tentative and will be adapted to the scientific
interests of the participants.  The course can also be used as a
self-study course. You can attend either in person or via zoom. All
lectures will be recorded.

### Lecture slides, weekly material, notebooks and literature
- [Weekly material](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/tree/main/doc/WeeklyMaterial) (slides in PDF format, the LaTeX source of the slides with its figures, Jupyter notebook and programs for each week), see also schedule below
- [Lecture book](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/LectureNotes/Lecturebook.pdf), Machine Learning and the Physical Sciences. Part V (chapters 19-23) covers this course, see the reading recommendations for each week below
- [Introduction to reinforcement learning and agentic AI](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/tree/main/doc/LectureNotes/Introduction_RL_Agentic_AI) (slides, codes and notebook for the controlled oscillator and proximal policy optimization)
- [Literature](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/tree/main/doc/Literature)

### Textbooks used:
- Sutton and Barto, Reinforcement Learning: An Introduction, second edition, see https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf
- Zhiqing Xiao, Reinforcement Learning: Theory and Python Implementation
- For AI agents for science, these lectures are excellent, see https://agents4science.github.io/Class/curriculum.html

### Time: Lectures each Wednesday at 215pm-4pm CET and lab and exercise sessions each Friday at 1015am-12pm CET
- Lectures and lab sessions are in seminar room Ø434 (FØ434) in the Physics building, Department of Physics
- First lecture Wednesday January 20, 2027, last lecture Wednesday May 19, 2027. First lab session Friday January 22, 2027, last lab session Friday May 21, 2027


## Practicalities

- The course is assessed through two projects. Each project counts 50% of the final grade. There is no final exam
- Project 1 is on deep and Bayesian reinforcement learning for variational Monte Carlo, with deadline March 31, 2027, see the [project folder](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/tree/main/doc/Projects). Project 2 will be announced later, with deadline June 1, 2027.
- The lab and exercise sessions are used for the notebook and the exercises of the week, and for work on the projects
- For the use of large language models in the projects, see the [LLM usage declaration guidelines](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/LLM_Usage_Declaration_Guidelines.md)
- Recommended previous knowledge: FYS-STK4155 Applied Data Analysis and Machine Learning, or similar knowledge of neural networks, backpropagation and gradient descent
- All info at the GitHub address https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI

## Topics covered (tentative plan)

### Reinforcement learning
- Markov decision processes, policies, returns and value functions
- Bellman equations and dynamic programming
- Monte Carlo and temporal-difference learning, SARSA and Q-learning
- Function approximation and deep reinforcement learning: deep Q-networks, policy gradients, actor-critic methods and proximal policy optimization
- Bayesian reinforcement learning: exploration, belief states and uncertainty
- Applications to selected themes by participants. These could be in quantum technology, molecular dynamics, and robotics and control, just to mention some few examples of areas of applications.

### AI agents
- From reinforcement learning to agentic AI: language models, compound systems, tools and memory
- AI tools for scientific discovery: experiment design, domain-specific foundation models and validation
- Designing, building and evaluating AI agents, including multi-agent systems
- Responsible use of AI agents: safety, scientific integrity and governance

## Week 1, Wednesday January 20, 2027. Presentation of the Course, and from Predictions to Actions
  - Presentation of the course, practicalities and a suggested structure for the semester
  - Why reinforcement learning: decisions with consequences, and how a neural network becomes a policy
  - The running example of the first three weeks: a damped oscillator which is pushed by a controller
  - The formal framework: the agent-environment loop, the transition-reward kernel, the Markov property, trajectories, returns, the objective and the value functions
  - Environments in code (a grid world written by hand, and Gymnasium), and the same framework in quantum technology, molecular dynamics, and robotics and control
  - Lab session Friday January 22: getting started with the software, the notebook and the exercises of week 1, and ideas for the projects
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week1/week1.pdf), [LaTeX source of the slides](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week1/week1.tex), [Jupyter notebook](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week1/week1.ipynb) and [programs](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/tree/main/doc/WeeklyMaterial/week1)
  - _Reading recommendation_: the [lecture book](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/LectureNotes/Lecturebook.pdf), chapter 19 (Foundations of Reinforcement Learning), and Sutton and Barto, chapters 1 and 3

## Week 2, Wednesday January 27, 2027. Learning Values and Policies: Bellman Equations, Dynamic Programming and Monte Carlo Learning
  - Bellman expectation equations as self-consistency relations, and as a linear system
  - Optimal value functions, the Bellman optimality equations, policy improvement and generalized policy iteration
  - Dynamic programming with a known model: policy evaluation, policy iteration and value iteration, with a grid world and FrozenLake as examples
  - The oscillator by dynamic programming on a grid, how close the grid policy is to the optimum, and the references from classical control theory (the linear-quadratic regulator)
  - Monte Carlo learning from sampled episodes: prediction, first-visit and every-visit estimates, control with exploration, and Blackjack
  - Lab session Friday January 29: the notebook and the exercises of week 2
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week2/week2.pdf), [LaTeX source of the slides](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week2/week2.tex), [Jupyter notebook](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week2/week2.ipynb) and [programs](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/tree/main/doc/WeeklyMaterial/week2)
  - _Reading recommendation_: the [lecture book](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/LectureNotes/Lecturebook.pdf), chapter 19 (Foundations of Reinforcement Learning), and Sutton and Barto, chapters 3-5

## Week 3, Wednesday February 3, 2027. A Neural Network as Policy: Policy Gradients and Proximal Policy Optimization
  - From tables to a neural network: an actor which chooses among the three forces of the oscillator, and a critic which estimates the value
  - The policy gradient: why the log probability appears, and why a baseline can be subtracted
  - Proximal policy optimization (PPO): the probability ratio, the clipped objective, and the complete training loop in PyTorch
  - Three methods with the same experience budget: the policy gradient without and with a baseline, and PPO
  - How to read the results: learning curves, diagnostics, held-out tests, and the comparison with the grid reference of week 2
  - A first look at scientific agents: acting with feedback and learning weights are different loops
  - Lab session Friday February 5: the notebook and the exercises of week 3
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week3/week3.pdf), [LaTeX source of the slides](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week3/week3.tex), [Jupyter notebook](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week3/week3.ipynb) and [programs](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/tree/main/doc/WeeklyMaterial/week3)
  - _Reading recommendation_: the [lecture book](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/LectureNotes/Lecturebook.pdf), chapter 20 (Policy Gradient Methods), the [introduction to reinforcement learning and agentic AI](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/tree/main/doc/LectureNotes/Introduction_RL_Agentic_AI), Sutton and Barto, chapter 13, and Schulman et al, [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)

## Week 4, Wednesday February 10, 2027. Monte Carlo and Temporal-Difference Learning
  - Temporal-difference prediction: one-step bootstrapping, TD(0) against Monte Carlo, and n-step methods in between
  - SARSA, Q-learning and Expected SARSA: on-policy and off-policy temporal-difference control, with the cliff as example
  - Applications: the oscillator with a table (control), a qubit driven by noisy pulses (quantum control), and a cooling schedule for a Lennard-Jones system (molecular dynamics)
  - Terminal and shaped rewards, and why learned policies must be compared with simple fixed rules
  - Temporal-difference errors in the network of week 3: generalized advantage estimates
  - Why tabular methods break and why neural networks enter
  - Lab session Friday February 12: the notebook and the exercises of week 4, and work on project 1
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week4/week4.pdf), [LaTeX source of the slides](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week4/week4.tex), [Jupyter notebook](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week4/week4.ipynb) and [programs](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/tree/main/doc/WeeklyMaterial/week4)
  - _Reading recommendation_: the [lecture book](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/LectureNotes/Lecturebook.pdf), chapters 19 and 20 (Foundations of Reinforcement Learning, and Policy Gradient Methods), and Sutton and Barto, chapters 5 and 6

## Week 5, Wednesday February 17, 2027. Introduction to Deep Reinforcement Learning
  - Why deep reinforcement learning: what replaces the table, and why this is not supervised learning
  - A value function as a neural network: Monte Carlo targets, temporal-difference targets and the semi-gradient, tested against the exact value function of the oscillator
  - Deep Q-learning: deep Q-networks, the replay buffer and the target network, and what the two are worth (a short replay memory, and a target which is copied after every update)
  - What a Q-network believes and what its policy gets; the action gap and Double DQN
  - Where the deep methods sit: deep Q-networks, actor-critic methods and proximal policy optimization
  - Lab session Friday February 19: the notebook and the exercises of week 5, and work on project 1
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week5/week5.pdf), [LaTeX source of the slides](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week5/week5.tex), [Jupyter notebook](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week5/week5.ipynb) and [programs](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/tree/main/doc/WeeklyMaterial/week5)
  - _Reading recommendation_: the [lecture book](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/LectureNotes/Lecturebook.pdf), chapter 21 (Deep Reinforcement Learning), and Sutton and Barto, chapters 9 and 10

## Week 6, Wednesday February 24, 2027. Function Approximation in Reinforcement Learning
  - Linear function approximation: features, generalization and discrimination
  - Where the methods end up: the best fit, the Monte Carlo solution and the temporal-difference fixed point (least-squares TD)
  - When bootstrapping diverges: Baird's counterexample and the deadly triad
  - Policies for continuous actions: a Gaussian policy and proximal policy optimization for the oscillator with a continuous force, compared with grid references and the clipped linear-quadratic regulator
  - Quantum state preparation as an application of deep reinforcement learning: one policy network for all target states of a qubit; reinforcement learning and optimal control
  - Lab session Friday February 26: the notebook and the exercises of week 6, and work on project 1
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week6/week6.pdf), [LaTeX source of the slides](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week6/week6.tex), [Jupyter notebook](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week6/week6.ipynb) and [programs](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/tree/main/doc/WeeklyMaterial/week6)
  - _Reading recommendation_: the [lecture book](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/LectureNotes/Lecturebook.pdf), chapter 21 (Deep Reinforcement Learning), and Sutton and Barto, chapters 9, 11 and 13

## Week 7, Wednesday March 3, 2027. Bayesian Statistics and Reinforcement Learning I
  - Bayesian inference inside reinforcement learning: priors, posteriors, and epistemic and aleatoric uncertainty
  - The multi-armed bandit and regret: greedy and epsilon-greedy rules, upper confidence bounds and Thompson sampling, and the Lai-Robbins bound
  - A bandit from the laboratory: the calibration of a pulse for a qubit, with a physical model shared by all pulse lengths
  - Uncertainty in the transitions: Dirichlet posteriors and posterior sampling for a Markov decision process
  - Lab session Friday March 5: the notebook and the exercises of week 7, and work on project 1
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week7/week7.pdf), [LaTeX source of the slides](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week7/week7.tex), [Jupyter notebook](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week7/week7.ipynb) and [programs](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/tree/main/doc/WeeklyMaterial/week7)
  - _Reading recommendation_: the [lecture book](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/LectureNotes/Lecturebook.pdf), chapter 22 (Bayesian Reinforcement Learning and Applications in the Physical Sciences), Sutton and Barto, chapter 2, and Russo et al., A Tutorial on Thompson Sampling

## Week 8, Wednesday March 10, 2027. Bayesian Statistics and Reinforcement Learning II
  - The Bayes-adaptive viewpoint: belief states, the value of information, and Bayesian planning solved exactly for a small bandit
  - Why exact Bayesian reinforcement learning is computationally hard, and posterior mean, posterior sampling and optimism as approximations
  - Exploration or caution with an uncertain action
  - Uncertainty for networks: an ensemble of deep Q-networks and the calibration of its disagreement
  - Applications in quantum engineering, molecular dynamics and robotics
  - Lab session Friday March 12: the notebook and the exercises of week 8, and work on project 1
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week8/week8.pdf), [LaTeX source of the slides](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week8/week8.tex), [Jupyter notebook](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week8/week8.ipynb) and [programs](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/tree/main/doc/WeeklyMaterial/week8)
  - _Reading recommendation_: the [lecture book](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/LectureNotes/Lecturebook.pdf), chapter 22 (Bayesian Reinforcement Learning and Applications in the Physical Sciences), and Ghavamzadeh et al., Bayesian Reinforcement Learning: A Survey

## Week 9, Wednesday March 17, 2027. Reinforcement Learning for Quantum Applications
  - The quantum device as the environment: quantum protocols as states, observations, actions, rewards and episodes
  - Circuit design as a search problem with an exact reference, and what Q-learning finds
  - Gate design with rewards estimated from measurements: robust pulses, and the step from simulator to device
  - Feedback and quantum error correction as a partially observed decision problem, and a learned decoder
  - Metrology, classical reinforcement learning for quantum systems and quantum-enhanced reinforcement learning, and a checklist for a project
  - Lab session Friday March 19: work on finalizing project 1
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week9/week9.pdf), [LaTeX source of the slides](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week9/week9.tex), [Jupyter notebook](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week9/week9.ipynb) and [programs](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/tree/main/doc/WeeklyMaterial/week9)
  - _Reading recommendation_: the [lecture book](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/LectureNotes/Lecturebook.pdf), chapter 22 (Bayesian Reinforcement Learning and Applications in the Physical Sciences), and Bukov and Marquardt, Reinforcement Learning for Quantum Technology, arXiv:2601.18953

## Wednesday March 24 and Friday March 26, 2027. Easter break, no classes

## Week 10, Wednesday March 31, 2027. Other Applications of Reinforcement Learning
  - Reinforcement learning as a method for controlled experimentation: when a scientific problem is (and is not) a reinforcement-learning problem
  - Control of a partial differential equation: surrogate models, physics-informed networks, constraints and safety filters
  - Molecules: adaptive sampling, and estimates which stay correct when the agent chooses the data
  - Robotics and control: from simulation to reality, residual learning and evidence from hardware
  - Learning from records: off-policy evaluation, offline reinforcement learning and hidden causes
  - A survey of applications, scientific frontiers, and a checklist for proposing a project
  - Deadline for project 1 is March 31
  - Lab session Friday April 2: the notebook and the exercises of week 10
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week10/week10.pdf), [LaTeX source of the slides](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week10/week10.tex), [Jupyter notebook](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week10/week10.ipynb) and [programs](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/tree/main/doc/WeeklyMaterial/week10)
  - _Reading recommendation_: the [lecture book](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/LectureNotes/Lecturebook.pdf), chapter 22 (Bayesian Reinforcement Learning and Applications in the Physical Sciences)

## Week 11, Wednesday April 7, 2027. Summary of Reinforcement Learning, and from Reinforcement Learning to Agentic AI
  - Summary of the reinforcement-learning part of the course: one loop, one equation, the methods as answers to a few questions, and all methods for the oscillator on one scale
  - How the notions of reinforcement learning reappear in agentic AI: state, observation, action, feedback, policy, value and evaluation
  - A tool call as an action with a value of information, and why an agent needs a calibrated model
  - An agent loop with tools, schemas, memory and a stopping rule, and retrieved knowledge which may be out of date
  - Foundation models, tools, memory, retrieval and execution, and why scientific applications need them
  - Tests as feedback, evaluation and trust
  - Lab session Friday April 9: the notebook and the exercises of week 11, and discussion of project 2
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week11/week11.pdf), [LaTeX source of the slides](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week11/week11.tex), [Jupyter notebook](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week11/week11.ipynb) and [programs](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/tree/main/doc/WeeklyMaterial/week11)
  - _Reading recommendation_: the [lecture book](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/LectureNotes/Lecturebook.pdf), chapters 22 and 23 (Bayesian Reinforcement Learning and Applications in the Physical Sciences, and From Reinforcement Learning to AI Agents)

## Week 12, Wednesday April 14, 2027. Introduction to Agentic AI
  - Language models: autoregressive modelling, transformer attention and post-training
  - Foundation models, compound workflows, agents based on language models, and multi-agent systems
  - The agent loop: observations, internal state, objectives, actions, feedback and stopping conditions
  - Retrieval, tool use, memory, planning, verification and human approval as architectural components
  - A small transformer trained on a language with known entropy: lookup in context, attention maps, long contexts and contradictory evidence
  - A model inside a system: retrieval, evidence which is missing or out of date, and a retry rule; long trajectories, verifiers, and committees with shared errors
  - Lab session Friday April 16: the notebook and the exercises of week 12, and work on project 2
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week12/week12.pdf), [LaTeX source of the slides](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week12/week12.tex), [Jupyter notebook](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week12/week12.ipynb) and [programs](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/tree/main/doc/WeeklyMaterial/week12)
  - _Reading recommendation_: the [lecture book](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/LectureNotes/Lecturebook.pdf), chapter 23 (From Reinforcement Learning to AI Agents)

## Week 13, Wednesday April 21, 2027. AI Tools for Scientific Discovery
  - Using a language model or a coding agent to formulate, implement and document a scientific experiment
  - Assumptions, controls, observables, uncertainty, validation tests and stopping conditions
  - General-purpose language models, domain-specific foundation models, and agents built around them
  - Validation plans which detect conceptual, numerical, statistical and operational failure
  - Which measurement tells hypotheses apart: the expected information gain for three explanations of an imperfect pulse
  - A ladder of tests for generated code (a driven qubit and eight faulty implementations), and the objective of a robust design as a scientific choice
  - A foundation model in miniature: what pretraining transfers, error bars outside the training data, and a screening cascade
  - Lab session Friday April 23: the notebook and the exercises of week 13, and work on project 2
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week13/week13.pdf), [LaTeX source of the slides](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week13/week13.tex), [Jupyter notebook](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week13/week13.ipynb) and [programs](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/tree/main/doc/WeeklyMaterial/week13)
  - _Reading recommendation_: the [lecture book](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/LectureNotes/Lecturebook.pdf), chapter 23 (From Reinforcement Learning to AI Agents)

## Week 14, Wednesday April 28, 2027. Designing and Building AI Agents
  - A single model call, a deterministic workflow, a single agent or a multi-agent system: how to choose
  - Agent state, actions, observations, tools, budgets, approval gates and stopping conditions
  - Workflow and agent loops with typed interfaces and explicit control flow, and multi-agent roles and communication
  - Evaluation of complete trajectories: correctness, cost, latency, safety and reproducibility
  - A titration bench as the example of the week: one call, a workflow and a bounded agent on the same task, and the frontier of cost and quality
  - The harness of an agent: tool contracts, validation, idempotent retries and stopping rules, each measured by switching it off
  - A supervisor and its workers: a ledger with ownership, the bound on the speedup, and verification before release
  - Lab session Friday April 30: the notebook and the exercises of week 14, and work on project 2
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week14/week14.pdf), [LaTeX source of the slides](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week14/week14.tex), [Jupyter notebook](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week14/week14.ipynb) and [programs](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/tree/main/doc/WeeklyMaterial/week14)
  - _Reading recommendation_: the [lecture book](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/LectureNotes/Lecturebook.pdf), chapter 23 (From Reinforcement Learning to AI Agents), and Anthropic, [Building Effective Agents](https://www.anthropic.com/research/building-effective-agents)

## Week 15, Wednesday May 5, 2027. Reinforcement Learning for Language Models, and One Task for Three Agents
  - The course in three notions (learning to act; representing and processing information; planning, acting and evaluating), and policies which depend on a history
  - A language model as a policy over tokens: pretraining as imitation, a reward model learned from pairwise preferences, and fine-tuning by a policy gradient with a penalty
  - What happens when a learned reward is optimized without a trust region
  - One instruction in words for the oscillator, solved by a reinforcement-learning agent, a model-based agent, and a scientific agent which uses both as tools and verifies what they deliver
  - Lab session Friday May 7: the notebook and the exercises of week 15, and work on project 2
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week15/week15.pdf), [LaTeX source of the slides](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week15/week15.tex), [Jupyter notebook](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week15/week15.ipynb) and [programs](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/tree/main/doc/WeeklyMaterial/week15)
  - _Reading recommendation_: the [lecture book](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/LectureNotes/Lecturebook.pdf), chapter 23 (From Reinforcement Learning to AI Agents), Christiano et al., [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741), and Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)

## Week 16, Wednesday May 12, 2027. Responsible Agents and the Agentic Future, and Summary of the Course
  - Limitations of the model against risks created by tools, memory, orchestration and deployment: agency as an amplifier, the risk of a trajectory and of scale
  - Threat models for agent trajectories, and layered controls: least privilege, sandboxing, approval gates, provenance, monitoring and evaluation. Example: seven attacks on the agent of week 14 and the layers which stop them
  - Scientific validation which remains external to the proposing agent
  - Claims about future agents: measurements, extrapolations, assumptions and value judgments. Example: a forecast on data whose future is known
  - Summary of the course: sixteen weeks in sixteen results, the lessons which recurred, and the learning outcomes
  - Lab session Friday May 14: work on project 2
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week16/week16.pdf), [LaTeX source of the slides](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week16/week16.tex), [Jupyter notebook](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/WeeklyMaterial/week16/week16.ipynb) and [programs](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/tree/main/doc/WeeklyMaterial/week16)
  - _Reading recommendation_: the [lecture book](https://github.com/EducationalMaterialUiO/Reinforcement-learning-and-Agentic-AI/blob/main/doc/LectureNotes/Lecturebook.pdf), chapter 23 (From Reinforcement Learning to AI Agents)

## Week 17, Wednesday May 19, 2027. Discussion of Projects
  - Discussion of and work on project 2
  - Lab session Friday May 21: work on project 2

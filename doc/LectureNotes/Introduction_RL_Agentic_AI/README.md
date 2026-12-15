# FYS4425/9425: Reinforcement learning and agentic AI

An introductory Beamer lecture for MSc and PhD students in the physical sciences who know feedforward networks, backpropagation and gradient descent. Prepared for Morten Hjorth-Jensen, University of Oslo. Expanded on 12 December 2026 in response to the detailed review of original slides 2–32.

The lecture follows one complete example: a small PyTorch network learns to control a damped oscillator using PPO-Clip. It then connects the observation–action–feedback loop to scientific agents that choose tools, and distinguishes execution with fixed weights from reinforcement-learning training.

## Contents

| File or folder | Purpose |
|---|---|
| `main.pdf` | 92 slides: 84 core slides, seven supplements and references |
| `main.tex` | Complete editable 16:9 Beamer source, including explanatory code excerpts |
| `references.bib` | Primary references and documentation links |
| `notebooks/PPO_oscillator.ipynb` | Self-contained notebook with actual executed outputs and plots |
| `notebooks/PPO_oscillator_input.ipynb` | Preserved notebook before execution |
| `code/ppo_oscillator.py` | Complete environment, network, PPO, evaluation and plotting |
| `code/check_example.py` | Numerical and data-flow checks |
| `results/20261210_main/` | Three training histories, final weights, per-episode test returns and version metadata |
| `figures/` | Vector PDF figures used in the slides |
| `notes/teaching_guide.md` | Pacing, explanations and exercise answers |
| `notes/slide_revision_map.md` | Original-to-revised slide numbers for all 49 original slides |
| `notes/revision_20261212.md` | How each requested refinement was addressed |
| `code/make_expanded_figures.py` | Recreate the additional figures from the saved seed-7 network |
| `notes/course_mapping.md` | Connections to the existing FYS4425 material |
| `notes/validation.md` | Validation method and observed results |
| `notes/source_inventory.json` | Paths and hashes of the course sources reviewed |
| `manifest.sha256` | SHA-256 hashes of packaged files |

## Teaching route

The expanded deck supports four sessions of approximately 45–60 minutes, or selective use as an overview plus later reference material. The teaching guide includes a 60-minute overview route. The mathematical supplements can be omitted on a first pass.

Original slides 2–32 now occupy slides 2–75. The later agentic-AI material and supplements are retained as slides 76–92. The force is denoted by `f` throughout the revised slides. The original executed notebook and training program are retained unchanged for reproducibility; the legacy local variable `u` in those files denotes the same applied force. No controller has been retrained for this presentation revision.

The physical system is deliberately simple: there is a meaningful classical baseline and students can calculate an environment step by hand. The example illustrates how PPO works; it does not establish an advantage over optimized classical control.

## Run the example

The core program needs Python, PyTorch, NumPy and Matplotlib. The recorded runs used Python 3.12.12, PyTorch 2.7.0, NumPy 2.3.5 and Matplotlib 3.10.8, on CPU with one PyTorch thread. The pinned `requirements.txt` records those versions. Use a Python 3.12 environment for that exact combination.

```bash
python -m pip install -r requirements.txt
python code/check_example.py
python code/ppo_oscillator.py --out results/my_first_run --seeds 7 19 42
```

Run commands from the extracted package directory. Every CLI output directory must be new, to preserve previous experiments. A shorter demonstration can use `--updates 20`, but its results will differ from the slides. GPU/MPS execution is not used or benchmarked.

Open `notebooks/PPO_oscillator.ipynb` in your usual Jupyter environment. The notebook is self-contained and can also be downloaded separately. It runs seed 7 for 120 updates and creates a uniquely named result directory relative to the notebook working directory. Jupyter itself is optional infrastructure and is not included in the pinned core requirements. For example, install `jupyterlab` in the same Python environment if needed.

To rebuild the notebook from the script, use `python code/build_notebook.py`. The supplied lightweight runner, `python code/execute_notebook_cells.py`, executes its pure-Python cells in a fresh process and captures stdout and Matplotlib figures without requiring a Jupyter kernel. The supplied executed notebook was produced this way; its execution metadata records that method. It has no magics or external service calls.

## Compile the slides

Install a LaTeX distribution with Beamer, TikZ, listings and Latin Modern, then run:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The supplied PDF was built with TeX Live 2026. All figures and code excerpts are local, so compilation requires no network or shell escape. `references.bib` is provided for reuse; the final reading slide contains explicit linked entries and does not require BibTeX processing. Edit `main.tex` directly. The three `expanded_*.tex` files retain the replacement blocks grouped by original slide number for reference; they are not additional compilation inputs.

To regenerate only the additional teaching figures without training:

```bash
python code/make_expanded_figures.py
```

The force/velocity plots and policy maps use the retained seed-7 checkpoint. The new point-probability table is saved in `results/policy_map_points.json` and `results/policy_map_points.tex`.

## Precisely what PPO does here

- Fully observed, deterministic, dimensionless oscillator; discrete semi-implicit Euler dynamics define the task.
- Three forces: −2, 0, +2. The observation contains scaled position, velocity and remaining time.
- An 80-step true finite horizon, time step 0.1, and an undiscounted accumulated control cost.
- A shared 3–32–32 tanh network with three actor logits and one critic value: 1316 parameters.
- Full-episode Monte Carlo returns, a detached critic baseline, standardized actor advantages, and PPO's clipped surrogate. There is no GAE or replay buffer in this introductory implementation.
- All three final training checkpoints are reported; no selection of the best seed or validation checkpoint.

Mean held-out returns were −0.563 for sampled PPO, −0.575 for greedy PPO, −0.689 for the fixed quantized feedback rule, −2.760 for no force, and −6.224 for random actions. Higher is better. The PPO values average three seed-level means on the same 256 test starts. The feedback gains were hand-chosen, not optimized. The raw data support recomputation of the table.

The scientific tool-agent example in the slides is a proposed extension. No LLM was trained or evaluated, and no physical hardware experiment was performed.

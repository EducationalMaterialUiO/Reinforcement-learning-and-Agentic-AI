# Expanded-deck validation — 12 December 2026

The revised 92-slide PDF compiles without overfull boxes or unresolved references. All pages were rendered and reviewed. The five numerical check groups and the full package consistency/checkpoint checks were rerun successfully. The retained training program, executed notebook, checkpoints and reported test statistics are unchanged. Added figures were generated from the saved seed-7 model, with actual point probabilities retained as JSON and a LaTeX table. See `revision_20261212.md` for the detailed revision record.

The following record describes the original experiment and original 49-slide document. Its historical slide count is not the revised count.

# Validation record — 10 December 2026

## Numerical implementation

The five check groups in `code/check_example.py` passed:

1. Semi-implicit oscillator update, the hand-calculated reward table, observed clock, true terminal boundary and rejection of a post-terminal step.
2. Return recursion against direct summation, including the final step and a non-unit discount used only in this check.
3. PPO clipped-objective values and gradients on both sides of the interval for both advantage signs.
4. Detached rollout tensors, unchanged old data during optimization, finite gradients, an actual weight change and the stated parameter count.
5. Repeatable evaluation that preserves the training Torch RNG and uses separate validation/test initial-state banks.

## Training and evaluation

Three independent seeds, 7, 19 and 42, each completed 120 updates of 32 full 80-step episodes: 307200 training transitions per seed, 921600 in total. All final checkpoints were retained. No checkpoint or seed was selected by validation or test performance.

The saved checkpoints were loaded into new model instances and all five policy comparisons were recomputed. Every per-episode return agreed with its stored result within the check tolerance. Aggregate means agreed with the raw JSON and table values.

| Policy | Mean test return | SD of three seed-level means |
|---|---:|---:|
| PPO sampled | −0.562701931 | 0.008962491 |
| PPO greedy | −0.574826761 | 0.024129813 |
| Fixed quantized feedback | −0.688642955 | Not applicable |
| No force | −2.760397132 | Not applicable |
| Uniform random | −6.224335872 | Not applicable |

Each comparison uses the same 256 test starts. Baseline values are identical across training runs because they do not use learned weights and their evaluation inputs/RNG are fixed. Repeating those baseline values does not constitute three independent baseline experiments. The ± values on the slides concern training-seed variation, not confidence intervals. No tuned classical controller was evaluated.

The validation bank contains 128 starts (NumPy seed 12001); the final test bank contains 256 starts (seed 20261210). Evaluation uses its own action RNG (seed 9001), and the fixed illustrated trajectory uses action seed 73. Training environment RNGs use the training seed plus 1000. Configuration and exact library versions are recorded in `results/20261210_main/metadata.json`.

## Notebook and source consistency

Both notebooks passed `nbformat.validate`. The executed notebook contains ten completed code cells, no error outputs and two actual Matplotlib PNG outputs. Its ten embedded class/function definitions have the same abstract syntax trees as the standalone source, excluding the CLI-only `main`. Input and executed notebook cell sources agree, and the execution record contains the input notebook's SHA-256 hash.

The notebook was run sequentially in a fresh Python 3.12.12 process using the included transparent runner, rather than through a Jupyter kernel. It uses ordinary Python cells without notebook magics. Its independent 120-update seed-7 training run reproduced every final test return of the standalone seed-7 run. The notebook's result JSON and weights are retained under `notebooks/ppo_notebook_runs/`.

The package check also verifies the standalone source hash against the hash saved with the experiment. `code/check_package.py` performs these consistency and checkpoint checks. Small numerical differences can arise on other platforms or library versions; the recorded CPU environment is the reproducibility reference.

## Slides and figures

The 49-page PDF was compiled with `latexmk`/pdfLaTeX (TeX Live 2026), using no shell escape. Final compilation had no overfull boxes, unresolved references or package warnings. A few underfull table-cell boxes remain typographic diagnostics only. Every slide was rendered and visually reviewed; revised diagrams, tables and plot captions were inspected again after editing.

Learning curves and policy plots were generated from the retained runs. The hand-step table was checked numerically. The code excerpts are read directly from the tested Python file by LaTeX, preventing manual transcription differences. The clipping plot is an analytic illustration, and the three-reward return table is explicitly illustrative rather than measured data.

## Scope

This is an ideal deterministic simulation with sampled policy actions. It is not a hardware experiment or an LLM-agent benchmark. These checks establish internal numerical and document consistency; they do not establish optimal control, robustness under changed physics, or statistically comprehensive performance guarantees.

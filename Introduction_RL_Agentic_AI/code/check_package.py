"""Check source/notebook agreement and recompute published checkpoint scores."""
from pathlib import Path
import ast
import hashlib
import json
import numpy as np
import torch
from ppo_oscillator import Config, ActorCritic, initial_bank, evaluate

root = Path(__file__).resolve().parents[1]
source = root / 'code/ppo_oscillator.py'
tree = ast.parse(source.read_text())
expected = {n.name: ast.dump(n, include_attributes=False) for n in tree.body
            if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name != 'main'}
input_path = root / 'notebooks/PPO_oscillator_input.ipynb'
input_nb = json.loads(input_path.read_text())
executed_nb = json.loads((root / 'notebooks/PPO_oscillator.ipynb').read_text())
for nb in (input_nb, executed_nb):
    code = '\n\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
    actual = {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(code).body
              if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    assert actual == expected
assert [c['source'] for c in input_nb['cells']] == [c['source'] for c in executed_nb['cells']]
assert executed_nb['metadata']['execution']['source_sha256'] == hashlib.sha256(input_path.read_bytes()).hexdigest()
code_cells = [c for c in executed_nb['cells'] if c['cell_type'] == 'code']
assert [c['execution_count'] for c in code_cells] == list(range(1, len(code_cells) + 1))
assert not any(o['output_type'] == 'error' for c in code_cells for o in c['outputs'])
images = sum('image/png' in o.get('data', {}) for c in code_cells for o in c['outputs'])
assert images == 2
print(f'PASS: {len(expected)} embedded definitions agree with source; {len(code_cells)} executed cells and {images} plots')

run = root / 'results/20261210_main'
metadata = json.loads((run / 'metadata.json').read_text())
assert metadata['source_sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()
torch.set_num_threads(1)
config = Config(**metadata['config'])
means = {}
for seed in metadata['seeds']:
    result = json.loads((run / f'seed_{seed}.json').read_text())
    model = ActorCritic(config.hidden)
    model.load_state_dict(torch.load(run / f'policy_seed_{seed}.pt', map_location='cpu', weights_only=True))
    assert result['history'][-1]['interactions'] == 307200
    for name, saved in result['test'].items():
        new = evaluate(model, config, initial_bank(256, metadata['test_bank_seed']), name)
        np.testing.assert_allclose(new['return_per_episode'], saved['return_per_episode'], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.mean(saved['return_per_episode']), saved['mean_return'], atol=1e-12)
        means.setdefault(name, []).append(saved['mean_return'])
    print(f'PASS: checkpoint {seed} reproduces all five test-policy results')
for name, vals in means.items():
    np.testing.assert_allclose(vals, metadata['summary'][name]['means'], atol=1e-12)
    np.testing.assert_allclose(np.mean(vals), metadata['summary'][name]['mean'], atol=1e-12)
    spread = np.std(vals, ddof=1)
    print(f'{name}: mean={np.mean(vals):.9f}; seed SD={spread:.9f}')

notebook_results = list((root/'notebooks/ppo_notebook_runs').glob('*/seed_7.json'))
assert len(notebook_results) == 1
notebook_result = json.loads(notebook_results[0].read_text())
original = json.loads((run/'seed_7.json').read_text())
for name in original['test']:
    np.testing.assert_allclose(notebook_result['test'][name]['return_per_episode'], original['test'][name]['return_per_episode'], atol=1e-12)
print('PASS: independent notebook training reproduces seed 7 test returns')
print('All package consistency checks passed.')

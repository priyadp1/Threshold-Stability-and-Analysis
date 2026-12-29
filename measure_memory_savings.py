import csv
import json
from functools import lru_cache
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT_FILE = ROOT / 'memory_savings.csv'
DATASETS = [
    'abalone',
    'adult',
    'bank',
    'bike',
    'churn',
    'compas',
    'diamonds',
    'heloc',
    'pol',
    'shopping',
    'student',
]
ALGORITHMS = [  
    ('Greedy', 'algo_1_greedy'),
    ('Binary search', 'algo_1_binary_search'),
    ('Hybrid', 'algo_1_hybrid'),
]
RUN_INPUT_DIRS = {  
    'standard_arborenum': 'standard_arborenum_results',
    'anytime_arborenum': 'anytime_arborenum_results',
    'standard_arborenum_opt': 'standard_arborenum_results_opt',
    'anytime_arborenum_opt': 'anytime_arborenum_results_opt',
    'praxis': 'praxis_results',
}
RUNS = list(RUN_INPUT_DIRS)
CERTIFICATES = ['band', 'profile', 'exact']

# Nodes are assumed to be stored in preorder, so no child pointers are needed.
NODE_TYPE_BYTES = 1  # uint8 tag: continuous split, fixed binary split or leaf
FEATURE_BYTES = 4    # int32 feature id
THRESHOLD_BYTES = 8  # float64 threshold
LEAF_BYTES = 4       # int32 prediction


@lru_cache(maxsize=None)  # the same export is checked for every algorithm and certificate
def load_exported_ids(input_file):
    payload = json.loads(input_file.read_text())
    tree_indices = [tree['tree_index'] for tree in payload['trees']]
    exported_ids = frozenset(tree_indices)
    if len(exported_ids) != len(tree_indices):
        raise ValueError(f'Duplicate exported tree IDs in {input_file}')
    if len(exported_ids) != payload['n_exported_trees']:
        raise ValueError(f'Exported tree count mismatch in {input_file}')
    if len(exported_ids) != payload['n_total_trees'] or not payload.get('complete_enumeration_export', False):
        raise ValueError(f'Incomplete enumeration export in {input_file}')
    return exported_ids


def structure_of(node):
    """Everything trees with the same structure_id must share: all but the continuous thresholds."""
    if 'prediction' in node:
        return ('L', node['prediction'])
    fixed = None if node['continuous'] else tuple(node['threshold_range'])
    return ('N', node['feature_index'], fixed, structure_of(node['left']), structure_of(node['right']))


def count_nodes(node):
    if 'prediction' in node:
        return 0, 0, 1
    left, right = count_nodes(node['left']), count_nodes(node['right'])
    here = (1, 0, 0) if node['continuous'] else (0, 1, 0)
    return tuple(a + b + c for a, b, c in zip(here, left, right))


def measure(result, expected_ids):
    meta = result['metadata']
    structures = {}  # structure_id -> [node counts, covered tree ids, number of interval trees]
    shapes = {}      # structure_id -> structure
    for box in result['boxes']:
        sid = box['structure_id']
        if sid not in structures:
            structures[sid] = [count_nodes(box['tree']), set(), 0]
            shapes[sid] = structure_of(box['tree'])
        elif structure_of(box['tree']) != shapes[sid]:
            raise ValueError(f'Interval trees with structure_id {sid} have different structures')
        structures[sid][1].update(box['covered_exported_tree_indices'])  # set: boxes may overlap
        structures[sid][2] += 1

    all_ids = set().union(*(ids for _, ids, _ in structures.values()))
    if all_ids != expected_ids:
        raise ValueError(f'Coverage mismatch: {len(expected_ids - all_ids)} missing trees, '
                         f'{len(all_ids - expected_ids)} unexpected trees')
    n_trees = len(all_ids)
    if n_trees != meta['n_exported_trees']:
        raise ValueError('Compression metadata does not match original export')
    # Each tree has one structure; otherwise its "before" size would be counted twice.
    if sum(len(ids) for _, ids, _ in structures.values()) != n_trees:
        raise ValueError('Some trees are covered under more than one structure')

    if len(set(shapes.values())) != len(shapes):
        raise ValueError('The same structure appears under more than one structure_id')

    full_before = full_after = shared_before = shared_after = 0
    for (n_cont, n_fixed, n_leaves), ids, n_boxes in structures.values():
        # Everything except the thresholds of continuous splits.
        skeleton = ((n_cont + n_fixed + n_leaves) * NODE_TYPE_BYTES + n_cont * FEATURE_BYTES
                    + n_fixed * (FEATURE_BYTES + THRESHOLD_BYTES) + n_leaves * LEAF_BYTES)
        point = n_cont * THRESHOLD_BYTES         # one threshold per continuous split
        interval = n_cont * 2 * THRESHOLD_BYTES  # lower and upper endpoint
        full_before += len(ids) * (skeleton + point)
        full_after += n_boxes * (skeleton + interval)
        shared_before += skeleton + len(ids) * point
        shared_after += skeleton + n_boxes * interval

    def saved(before, after):
        return 100 * (1 - after / before)

    return {'n_trees': n_trees, 'n_interval_trees': len(result['boxes']), 'n_structures': len(structures),
            'full_before_bytes': full_before, 'full_after_bytes': full_after,
            'full_saved_pct': saved(full_before, full_after),
            'shared_before_bytes': shared_before, 'shared_after_bytes': shared_after,
            'shared_saved_pct': saved(shared_before, shared_after)}


def human(n):
    for unit in ('B', 'KiB', 'MiB'):
        if n < 1024:
            return f'{n:.0f} {unit}' if unit == 'B' else f'{n:.1f} {unit}'
        n /= 1024
    return f'{n:.1f} GiB'


def find_result_files():
    found, missing = {}, []
    for run, cert, dataset, (label, folder) in product(RUNS, CERTIFICATES, DATASETS, ALGORITHMS):
        directory = ROOT / folder / dataset / run
        files = list(directory.glob(f'interval_trees_*{cert}.json'))
        if len(files) > 1:
            raise ValueError(f'Several {cert} results in {directory}')
        if files:
            found[run, cert, dataset, label] = files[0]
        else:
            missing.append(f'{directory.relative_to(ROOT)} ({cert})')
    expected = len(RUNS) * len(CERTIFICATES) * len(DATASETS) * len(ALGORITHMS)
    if missing or len(found) != expected:
        raise FileNotFoundError(f'Found {len(found)} of {expected} configurations. Missing:\n  '
                                + '\n  '.join(missing))
    print(f'Found all {expected} configurations')
    return found


def measure_saved(result_file, dataset, run):
    input_file = ROOT / RUN_INPUT_DIRS[run] / dataset / 'interval_inputs' / 'interval_inputs.json'
    try:
        return measure(json.loads(result_file.read_text()), load_exported_ids(input_file))
    except ValueError as e:
        raise ValueError(f'{result_file}: {e}') from e


def main():
    result_files = find_result_files()
    rows = []
    for run in RUNS:
        for cert in CERTIFICATES:
            print(f'\n=== {run} | {cert} certificate ===')
            print(f'{"dataset":12s}{"algorithm":15s}{"trees":>8s}{"intervals":>10s}'
                  f'{"full: before -> after":>28s}{"saved":>9s}{"shared: before -> after":>28s}{"saved":>9s}')
            for dataset in DATASETS:
                for label, _ in ALGORITHMS:
                    m = measure_saved(result_files[run, cert, dataset, label], dataset, run)
                    rows.append({'run': run, 'dataset': dataset, 'algorithm': label, 'certificate': cert, **m})
                    full = f'{human(m["full_before_bytes"])} -> {human(m["full_after_bytes"])}'
                    shared = f'{human(m["shared_before_bytes"])} -> {human(m["shared_after_bytes"])}'
                    print(f'{dataset:12s}{label:15s}{m["n_trees"]:8d}{m["n_interval_trees"]:10d}'
                          f'{full:>28s}{m["full_saved_pct"]:8.1f}%{shared:>28s}{m["shared_saved_pct"]:8.1f}%')

    with OUTPUT_FILE.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'\nSaved {len(rows)} rows to {OUTPUT_FILE}')


if __name__ == '__main__':
    main()

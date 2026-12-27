import csv
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd

from algorithm_1_greedy import RESULTS_ROOTS, CertificateEngine

HERE = Path(__file__).resolve().parent
OUTPUT_ROOT = HERE / 'box_overlap'
TOL = 1e-8
ALGORITHMS = ['greedy', 'optimal', 'hybrid', 'binary_search']
RUNS = list(RESULTS_ROOTS)
CERTIFICATES = ['band', 'profile', 'exact']
WRITE_TABLES = True
MAX_TABLE_CELLS = 400
# True also lists, in each cell, the boxes that contain it (e.g. '✓ 0,2').
SHOW_BOX_IDS = True


def box_bounds(tree):
    if 'prediction' in tree:
        return ()
    own = (tuple(tree['candidate_indices']),) if tree['continuous'] else ()
    return own + box_bounds(tree['left']) + box_bounds(tree['right'])


def continuous_nodes(tree):
    if 'prediction' in tree:
        return []
    own = [(tree['feature'], tree['feature_index'])] if tree['continuous'] else []
    return own + continuous_nodes(tree['left']) + continuous_nodes(tree['right'])


def signature(tree):
    if 'prediction' in tree:
        return ('L', tree['prediction'])
    fixed = None if tree['continuous'] else tree['threshold_range'][0]
    return ('N', tree['feature_index'], fixed, signature(tree['left']), signature(tree['right']))


def n_cells(box):
    return math.prod(b - a + 1 for a, b in box)


def intersect(A, B):
    out = tuple((max(a, c), min(b, d)) for (a, b), (c, d) in zip(A, B))
    return out if all(a <= b for a, b in out) else None


def bounding_box(boxes):
    return tuple((min(a for a, _ in dim), max(b for _, b in dim)) for dim in zip(*boxes))


def overlapping_pairs(boxes):
    if len(boxes) < 2:
        return []
    arr = np.array(boxes, dtype=np.int64).reshape(len(boxes), -1, 2)
    lo, hi = arr[:, :, 0], arr[:, :, 1]
    pairs = []
    for i in range(len(boxes) - 1):
        hit = np.all((lo[i + 1:] <= hi[i]) & (hi[i + 1:] >= lo[i]), axis=1)
        for j in (np.flatnonzero(hit) + i + 1).tolist():
            pairs.append((i, j, intersect(boxes[i], boxes[j])))
    return pairs


def union_cells(boxes):
    boxes = list(set(boxes))
    if not boxes:
        return 0
    if len(boxes) == 1:
        return n_cells(boxes[0])
    # Between consecutive cut points of the first axis, the set of boxes present does not change.
    cuts = sorted({c for b in boxes for c in (b[0][0], b[0][1] + 1)})
    total, seen = 0, {}
    for a, b in zip(cuts, cuts[1:]):
        active = frozenset(box[1:] for box in boxes if box[0][0] <= a <= box[0][1])
        if active not in seen:
            seen[active] = union_cells(active)
        total += (b - a) * seen[active]
    return total


def analyze(entries):
    boxes = [box_bounds(e['tree']) for e in entries]
    ids = [set(e['covered_exported_tree_indices']) for e in entries]
    total, union = sum(map(n_cells, boxes)), union_cells(boxes)
    pairs = [{'box_i': i, 'box_j': j, 'shared_box': shared, 'shared_cells': n_cells(shared),
              'shared_exported_trees': len(ids[i] & ids[j]),
              'jaccard': n_cells(shared) / (n_cells(boxes[i]) + n_cells(boxes[j]) - n_cells(shared))}
             for i, j, shared in overlapping_pairs(boxes)]
    return {'boxes': boxes, 'pairs': pairs, 'sum_cells': total, 'union_cells': union,
            # A cell in m boxes contributes m - 1, as in the ILP's redundant_coverage.
            'redundant_cells': total - union,
            'redundant_exported_trees': sum(map(len, ids)) - len(set().union(*ids)),
            'bounding_cells': n_cells(bounding_box(boxes))}


@lru_cache(maxsize=1)
def load_training(inputs):
    X = pd.read_csv(inputs / 'X_train.csv').to_numpy(dtype=float)
    y = pd.read_csv(inputs / 'y_train.csv').iloc[:, 0].to_numpy(dtype=int)
    return X, y


class StatusTable:

    def __init__(self, inputs, metadata):
        self.X, self.y = load_training(inputs)
        self.meta = metadata

    def lines(self, tree, boxes):
        nodes, bound = continuous_nodes(tree), bounding_box(boxes)
        varying = [d for d, (a, b) in enumerate(bound) if b > a]
        if len(varying) > 2:
            return [f'  (no table: {len(varying)} thresholds vary)']
        if not varying:
            return []
        if n_cells(bound) > MAX_TABLE_CELLS:
            return [f'  (no table: {n_cells(bound)} cells)']
        grids = {f: np.unique(self.X[:, f]) for _, f in nodes}
        engine = CertificateEngine(signature(tree), grids, self.X, self.y, self.meta['gamma'])

        def label(d, k):
            g = grids[nodes[d][1]]
            return f'[{g[k]:g}, {g[k + 1]:g})'

        def cell(point):
            objective = engine.certificate(tuple((k, k) for k in point), 'exact')
            if objective > self.meta['theta'] + TOL:
                return '×'
            mark = '⋆' if objective <= self.meta['best_exported_objective'] + TOL else '✓'
            if not SHOW_BOX_IDS:
                return mark
            inside = [str(i) for i, box in enumerate(boxes) if all(a <= k <= b for k, (a, b) in zip(point, box))]
            return f"{mark} {','.join(inside)}".rstrip()

        # Later node on the columns; rows run from high to low, as in Table 1.
        row_d, col_d = varying if len(varying) == 2 else (None, varying[0])
        cols = range(bound[col_d][0], bound[col_d][1] + 1)
        rows = [None] if row_d is None else range(bound[row_d][1], bound[row_d][0] - 1, -1)
        corner = nodes[col_d][0] if row_d is None else f'{nodes[row_d][0]} \\ {nodes[col_d][0]}'
        table = [[corner] + [label(col_d, c) for c in cols]]
        for r in rows:
            line = ['' if r is None else label(row_d, r)]
            for c in cols:
                point = [a for a, _ in bound]
                point[col_d] = c
                if r is not None:
                    point[row_d] = r
                line.append(cell(point))
            table.append(line)
        widths = [max(map(len, column)) for column in zip(*table)]
        return [('  ' + '  '.join(s.ljust(w) for s, w in zip(line, widths))).rstrip() for line in table]


PAIR_FIELDS = ['structure_id', 'box_i', 'box_j', 'shared_box', 'shared_cells', 'shared_exported_trees', 'jaccard']


def process(path, algo, dataset, run, cert):
    data = json.loads(path.read_text())
    structures = defaultdict(list)
    for entry in data['boxes']:
        structures[entry['structure_id']].append(entry)

    inputs = RESULTS_ROOTS[run][0] / dataset / 'interval_inputs'
    has_inputs = (inputs / 'X_train.csv').exists() and (inputs / 'y_train.csv').exists()
    totals, pair_rows, report = defaultdict(int), [], []
    for sid, entries in structures.items():
        r = analyze(entries)
        for key in ('sum_cells', 'union_cells', 'redundant_cells', 'redundant_exported_trees'):
            totals[key] += r[key]
        if not r['pairs']:
            continue
        totals['structures_with_overlap'] += 1
        pair_rows.extend({'structure_id': sid, **pair} for pair in r['pairs'])
        names = [name for name, _ in continuous_nodes(entries[0]['tree'])]
        report.append(f"Structure {sid} (thresholds: {', '.join(names)})")
        report.append(f"  {len(entries)} boxes, sizes sum to {r['sum_cells']}, union {r['union_cells']}, "
                      f"redundant {r['redundant_cells']}; bounding box {r['bounding_cells']}")
        if WRITE_TABLES and has_inputs:
            report.extend(StatusTable(inputs, data['metadata']).lines(entries[0]['tree'], r['boxes']))
        report.append('')

    out = OUTPUT_ROOT / algo / dataset / run
    out.mkdir(parents=True, exist_ok=True)
    with (out / f'overlap_pairs_{cert}.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=PAIR_FIELDS)
        writer.writeheader()
        writer.writerows(pair_rows)
    (out / f'overlap_report_{cert}.txt').write_text('\n'.join(report) or 'No overlapping boxes\n', encoding='utf-8')

    return {'algorithm': algo, 'dataset': dataset, 'run': run, 'certificate': cert,
            'n_boxes': len(data['boxes']), 'n_structures': len(structures),
            'structures_with_overlap': totals['structures_with_overlap'], 'overlapping_pairs': len(pair_rows),
            'sum_cells': totals['sum_cells'], 'union_cells': totals['union_cells'],
            'redundant_cells': totals['redundant_cells'],
            'redundant_exported_trees': totals['redundant_exported_trees']}


def main():
    datasets = sorted({p.name for algo in ALGORITHMS for p in (HERE / f'algo_1_{algo}').glob('*') if p.is_dir()})
    rows = []
    for algo in ALGORITHMS:
        for dataset in datasets:
            for run in RUNS:
                for cert in CERTIFICATES:
                    name = f'{algo}/{dataset}/{run}/{cert}'
                    paths = list((HERE / f'algo_1_{algo}' / dataset / run).glob(f'interval_trees*_{cert}.json'))
                    if not paths:
                        print(f'[{name}] skipping, no results')
                        continue
                    try:
                        row = process(paths[0], algo, dataset, run, cert)
                    except Exception as e:
                        print(f'[{name}] failed: {e}')
                        continue
                    rows.append(row)
                    print(f"[{name}] {row['n_boxes']} boxes | {row['overlapping_pairs']} overlapping pairs | "
                          f"{row['redundant_cells']} redundant cells", flush=True)
    if rows:
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(OUTPUT_ROOT / 'summary.csv', index=False)
        print('Saved', OUTPUT_ROOT / 'summary.csv')


if __name__ == '__main__':
    main()

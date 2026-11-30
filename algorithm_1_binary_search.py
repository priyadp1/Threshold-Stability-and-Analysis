import csv
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from algorithm_1_greedy import describe_tree, find_mapping
from algorithm_1_hybrid import solve_structure as hybrid_solve_structure
from algorithm_1_optimal import (
    ILP_TIME_LIMIT_SECONDS, MAX_CANDIDATES_PER_STRUCTURE, TOL, covered_mask, load_problem,
)


def effective_dimensionality(V):
    if V.shape[1] == 0:
        return np.zeros(0, dtype=np.int64)
    return np.flatnonzero(np.ptp(V, axis=0))


def farthest_endpoint(engine, V, method, theta):
    varying = effective_dimensionality(V)
    if len(varying) != 1:
        raise ValueError(f'farthest_endpoint needs d_eff = 1, got {len(varying)}')
    dim = int(varying[0])
    values = np.unique(V[:, dim])
    n = len(values)
    base = [(int(v), int(v)) for v in V[0]]
    n_queries = 0

    def make_box(i, j):
        box = list(base)
        box[dim] = (int(values[i]), int(values[j]))
        return tuple(box)

    def passes(box):
        nonlocal n_queries
        n_queries += 1
        return engine.passes(box, method, theta)

    boxes = []
    i = 0
    while i < n:
        if not passes(make_box(i, i)):
            raise ValueError('Uncertified singleton: exported tree fails its own certificate')
        # Shortcut: if the whole remaining range passes, take it (1 query instead of log n).
        if i < n - 1 and passes(make_box(i, n - 1)):
            best = n - 1
        else:
            # Monotone certificate: feasible endpoints form a prefix [i, best], so binary search it.
            lo, hi, best = i + 1, n - 2, i
            while lo <= hi:
                mid = (lo + hi) // 2
                if passes(make_box(i, mid)):
                    best, lo = mid, mid + 1
                else:
                    hi = mid - 1
        boxes.append(make_box(i, best))
        i = best + 1
    return boxes, n_queries


def solve_structure(engine, sig, trees, V, P, method, args):
    t0 = time.perf_counter()
    d_eff = len(effective_dimensionality(V))
    if d_eff == 0:
        box = tuple((int(v), int(v)) for v in V[0])
        if not engine.passes(box, method, P.theta):
            raise ValueError('Uncertified singleton: exported tree fails its own certificate')
        boxes, n_queries = [box], 1
        stats = dict(strategy='single_box', proven_optimal=True, k_proven_optimal=True, n_queries=n_queries)
    elif d_eff == 1:
        boxes, n_queries = farthest_endpoint(engine, V, method, P.theta)
        stats = dict(strategy='binary_search', proven_optimal=True, k_proven_optimal=True, n_queries=n_queries)
    else:
        # Uses hybrid's fast path: seed lower bound to skip enumeration, vectorized enumeration otherwise.
        pool, cands, selected, st = hybrid_solve_structure(engine, sig, trees, V, P, method, args)
        boxes = [pool[j] for j in selected]
        stats = dict(strategy='hybrid', hybrid_source=st['source'], proven_optimal=st['proven_optimal'],
                     k_proven_optimal=st['k_proven_optimal'],
                     n_queries=0, n_pool=st['n_pool'], ilp_seconds=st['ilp_seconds'])
    masks = [covered_mask(V, B) for B in boxes]
    overlap = int(sum(m.sum() for m in masks)) - len(V)
    if d_eff <= 1 and overlap != 0:
        raise AssertionError(f'd_eff={d_eff} cover has redundant coverage {overlap}')
    stats.update(d_eff=d_eff, k=len(boxes), overlap=overlap, seconds=time.perf_counter() - t0)
    return boxes, masks, stats


def run(args):
    P = load_problem(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for method in args.methods:
        start = time.perf_counter()
        boxes, coverage = [], set()
        strategies = {'single_box': 0, 'binary_search': 0, 'hybrid': 0}
        k_by = {'single_box': 0, 'binary_search': 0, 'hybrid': 0}
        seconds_by = {'single_box': 0.0, 'binary_search': 0.0, 'hybrid': 0.0}
        overlap_total, n_queries, n_pool, ilp_seconds, max_d_eff = 0, 0, 0, 0.0, 0
        proven_optimal, k_proven_optimal = True, True
        for gi, (sig, trees) in enumerate(P.groups.items()):
            engine = P.engines[sig]
            V = np.array([t['indices'] for t in trees], dtype=np.int64).reshape(len(trees), len(trees[0]['indices']))
            selected, masks, st = solve_structure(engine, sig, trees, V, P, method, args)
            s = st['strategy']
            strategies[s] += 1
            k_by[s] += st['k']
            seconds_by[s] += st['seconds']
            overlap_total += st['overlap']
            n_queries += st['n_queries']
            n_pool += st.get('n_pool', 0)
            ilp_seconds += st.get('ilp_seconds', 0.0)
            max_d_eff = max(max_d_eff, st['d_eff'])
            proven_optimal &= st['proven_optimal']
            k_proven_optimal &= st['k_proven_optimal']

            for B, mask in zip(selected, masks):
                # The requested certificate itself, not the cheaper one that admitted the box.
                cert = engine.certificate(B, method)
                if cert > P.theta + TOL:
                    raise AssertionError('Uncertified output')
                covered_ids = [trees[i]['tree_index'] for i in np.flatnonzero(mask)]
                coverage.update(covered_ids)
                boxes.append({'structure_id': gi, 'certificate': method, 'certificate_value': cert,
                              'threshold': P.theta, 'family_size': math.prod(b - a + 1 for a, b in B),
                              'd_eff': st['d_eff'], 'selected_by': st.get('hybrid_source', s),
                              'covered_exported_tree_indices': covered_ids,
                              'tree': describe_tree(sig, iter(B), P.grids, P.columns)})
            engine.clear_memo()  # keep memory to one structure; per-box results stay cached
        expected = {t['tree_index'] for t in P.records}
        if coverage != expected:
            raise AssertionError(f'Coverage incomplete: {len(expected - coverage)} trees missing')
        elapsed = time.perf_counter() - start
        n_records = len(P.records)
        summary.append({'dataset': args.dataset, 'certificate': method, 'solver': 'dacc',
                        'n_training': len(P.y), 'n_features': P.X.shape[1],
                        'n_total_trees': P.source['n_total_trees'], 'n_exported_trees': n_records,
                        'n_structures': len(P.groups), 'max_d_eff': max_d_eff,
                        'structures_d0': strategies['single_box'],
                        'structures_d1': strategies['binary_search'],
                        'structures_d2plus': strategies['hybrid'],
                        'n_interval_trees': len(boxes),
                        'interval_trees_d0': k_by['single_box'],
                        'interval_trees_d1': k_by['binary_search'],
                        'interval_trees_d2plus': k_by['hybrid'],
                        'redundant_coverage': overlap_total,
                        'compression_ratio': round(n_records / len(boxes), 6),
                        'covered_trees': len(coverage), 'coverage_fraction': len(coverage) / n_records,
                        'all_boxes_certified': True,
                        'proven_optimal': proven_optimal,
                        'k_proven_optimal': k_proven_optimal,
                        'binary_search_queries': n_queries,
                        'hybrid_candidate_intervals': n_pool,
                        'single_box_seconds': round(seconds_by['single_box'], 5),
                        'binary_search_seconds': round(seconds_by['binary_search'], 5),
                        'hybrid_seconds': round(seconds_by['hybrid'], 5),
                        'ilp_seconds': round(ilp_seconds, 5),
                        'runtime_seconds': round(elapsed, 5),
                        'gamma': P.gamma, 'best_exported_objective': P.best, 'theta': P.theta,
                        'theta_source': P.theta_source,
                        'complete_export': P.source.get('complete_enumeration_export', False)})
        (out / f'interval_trees_dacc_{method}.json').write_text(
            json.dumps({'metadata': summary[-1], 'boxes': boxes}, indent=2))
        flag = '' if proven_optimal else ' [NOT proven optimal]'
        print(f'{method:8s} {len(boxes):4d} interval trees | {n_records / len(boxes):.3f}x | '
              f'overlap {overlap_total} | structures d0/d1/d2+ = {strategies["single_box"]}/'
              f'{strategies["binary_search"]}/{strategies["hybrid"]} | {n_queries} 1-D queries | '
              f'time {elapsed:.2f}s | coverage {len(coverage)}/{n_records}{flag}')
    with (out / 'algorithm1_dacc_summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    (out / 'algorithm1_dacc_summary.json').write_text(json.dumps(summary, indent=2))
    print('Saved results to', out)
    return summary


HERE = Path(__file__).resolve().parent
# Results go to algo_1_binary_search/<dataset>/<run label>/; per-run combined CSVs to algo_1_binary_search/.
OUTPUT_ROOT = HERE / 'algo_1_binary_search'
METHODS = ['band', 'profile', 'exact']
# Skip a dataset when its summary already has every method; set False to force a rerun.
SKIP_EXISTING = True
SUMMARY_FILE = 'algorithm1_dacc_summary.json'
# run label (output folder name) -> (input results root, theta overrides, theta_from_max_exported)
RESULTS_ROOTS = {
    'standard_arborenum': (HERE / 'standard_arborenum_results', {}, False),
    'anytime_arborenum': (HERE / 'anytime_arborenum_results', {}, True),
    'standard_arborenum_opt': (HERE / 'standard_arborenum_results_opt', {}, False),
    'anytime_arborenum_opt': (HERE / 'anytime_arborenum_results_opt', {}, True),
    'praxis': (HERE / 'praxis_results', {}, False),
}


def run_root(label, root, theta_overrides, theta_from_max_exported):
    if not root.is_dir():
        print(f'[{label}] skipping, {root} does not exist')
        return
    all_rows = []
    root_start = time.perf_counter()
    for dataset_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        name = dataset_dir.name
        inputs = dataset_dir / 'interval_inputs'
        args = SimpleNamespace(
            trees=inputs / 'interval_inputs.json',
            X=inputs / 'X_train.csv',
            y=inputs / 'y_train.csv',
            mapping=find_mapping(dataset_dir),
            out=OUTPUT_ROOT / name / label,
            dataset=name,
            theta=theta_overrides.get(name),
            theta_from_max_exported=theta_from_max_exported,
            methods=METHODS,
            max_candidates=MAX_CANDIDATES_PER_STRUCTURE,
            time_limit=ILP_TIME_LIMIT_SECONDS,
        )
        existing = args.out / SUMMARY_FILE
        if SKIP_EXISTING and existing.exists():
            prev = json.loads(existing.read_text())
            if {r['certificate'] for r in prev} >= set(METHODS):
                print(f'[{label}/{name}] skipping, results already in {existing}')
                all_rows.extend({'run': label, **row} for row in prev)
                continue
        missing = [str(f.relative_to(root)) for f in (args.trees, args.X, args.y, args.mapping) if not f.exists()]
        if missing:
            print(f'[{label}/{name}] skipping, missing: {", ".join(missing)}')
            continue
        print(f'[{label}/{name}] running Algorithm 1 (DACC)')
        t0 = time.perf_counter()
        try:
            all_rows.extend({'run': label, **row} for row in run(args))
            print(f'[{label}/{name}] done in {time.perf_counter() - t0:.2f}s')
        except Exception as e:
            print(f'[{label}/{name}] failed after {time.perf_counter() - t0:.2f}s: {e}')
    if all_rows:
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        combined = OUTPUT_ROOT / f'{label}_all_results.csv'
        with combined.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0])); writer.writeheader(); writer.writerows(all_rows)
        print('Saved combined results to', combined)
    print(f'[{label}] total time {time.perf_counter() - root_start:.2f}s')


def main():
    start = time.perf_counter()
    for label, (root, theta_overrides, theta_from_max_exported) in RESULTS_ROOTS.items():
        run_root(label, root, theta_overrides, theta_from_max_exported)
    print(f'Algorithm 1 (DACC) total time {time.perf_counter() - start:.2f}s')


if __name__ == '__main__':
    main()

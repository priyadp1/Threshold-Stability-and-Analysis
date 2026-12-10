import csv
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from algorithm_1_greedy import describe_tree, find_mapping, structure_feature_nodes_from_sig
from algorithm_1_optimal import TOL, covered_mask, load_problem


def inside(V, lo, hi):
    return np.all((V >= lo) & (V <= hi), axis=1)


def greedy_structure_boxes(engine, sig, trees, grids, objectives, method, theta):
    V = np.array([t['indices'] for t in trees], dtype=np.int64).reshape(len(trees), -1)
    n, k = V.shape
    projection = tuple((int(V[:, d].min()), int(V[:, d].max())) for d in range(k))
    if engine.certificate(projection, method) <= theta + 1e-8:
        return [projection], [0]
    feats = structure_feature_nodes_from_sig(sig)
    # b = U[hi+1] must exist, so hi <= len(U) - 2.
    hi_limit = [len(grids[f]) - 1 for f in feats]
    order = sorted(range(n), key=lambda i: (objectives[trees[i]['tree_index']], trees[i]['tree_index']))
    remaining = np.ones(n, dtype=bool)
    candidates, seeds = [], []
    pos = 0
    while remaining.any():
        while not remaining[order[pos]]:
            pos += 1
        seed = order[pos]
        Vr = V[remaining]
        B = tuple((int(v), int(v)) for v in V[seed])
        while True:
            options = []
            for d, (lo, hi) in enumerate(B):
                for direction in (-1, 1):
                    new = (lo-1, hi) if direction == -1 else (lo, hi+1)
                    if new[0] < 0 or new[1] >= hi_limit[d]:
                        continue
                    proposal = B[:d] + (new,) + B[d+1:]
                    cert = engine.certificate(proposal, method)
                    if cert <= theta + 1e-8:
                        plo = np.fromiter((a for a, _ in proposal), dtype=np.int64, count=k)
                        phi = np.fromiter((b for _, b in proposal), dtype=np.int64, count=k)
                        gained = int(np.count_nonzero(inside(Vr, plo, phi)))
                        options.append((-gained, cert, d, direction, proposal))
            if not options:
                break
            options.sort()
            B = options[0][-1]
        candidates.append(B)
        seeds.append(seed)
        covered = remaining & covered_mask(V, B)
        if not covered.any():
            raise AssertionError('Greedy box failed to cover its seed')
        remaining &= ~covered
    return candidates, seeds


def seeds_pairwise_incompatible(engine, V, seeds, method, theta):
    S = V[seeds]
    for a in range(len(S)):
        for b in range(a + 1, len(S)):
            join = tuple((int(x), int(y)) for x, y in zip(np.minimum(S[a], S[b]), np.maximum(S[a], S[b])))
            if engine.passes(join, method, theta):
                return False
    return True



def solve_structure(engine, sig, trees, V, P, method, args):
    t0 = time.perf_counter()
    greedy, seeds = greedy_structure_boxes(engine, sig, trees, P.grids, P.objectives, method, P.theta)
    pool = list(dict.fromkeys(greedy))
    greedy_seconds = time.perf_counter() - t0
    cands = {B: covered_mask(V, B) for B in pool}
    overlap = int(sum(m.sum() for m in cands.values())) - len(V)
    stats = {'k': len(pool), 'overlap': overlap, 'greedy_seconds': greedy_seconds, 'bound_seconds': 0.0}

    if len(pool) == 1:
        # One certified box covers everything: K* = 1, overlap 0, nothing to improve.
        stats.update(source='greedy_trivial', proven_optimal=True, k_proven_optimal=True)
        return pool, cands, [0], stats

    # Pairwise-incompatible seeds need one box each, so greedy's K is a proven lower bound.
    t0 = time.perf_counter()
    k_proven = seeds_pairwise_incompatible(engine, V, seeds, method, P.theta)
    stats['bound_seconds'] = time.perf_counter() - t0
    if k_proven:
        stats.update(source='greedy_k_optimal', proven_optimal=overlap == 0, k_proven_optimal=True)
    else:
        stats.update(source='greedy_unproven', proven_optimal=False, k_proven_optimal=False)
    return pool, cands, list(range(len(pool))), stats


def run(args):
    P = load_problem(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for method in args.methods:
        start = time.perf_counter()
        boxes, coverage = [], set()
        totals = dict(k=0, overlap=0, greedy_seconds=0.0, bound_seconds=0.0)
        sources = {'greedy_trivial': 0, 'greedy_k_optimal': 0, 'greedy_unproven': 0}
        proven_optimal, k_proven_optimal = True, True
        for gi, (sig, trees) in enumerate(P.groups.items()):
            engine = P.engines[sig]
            V = np.array([t['indices'] for t in trees], dtype=np.int64).reshape(len(trees), -1)
            pool, cands, selected, st = solve_structure(engine, sig, trees, V, P, method, args)
            for key in totals:
                totals[key] += st[key]
            sources[st['source']] += 1
            proven_optimal &= st['proven_optimal']
            k_proven_optimal &= st['k_proven_optimal']

            for j in selected:
                B = pool[j]
                cert = engine.certificate(B, method)
                if cert > P.theta + TOL:
                    raise AssertionError('Uncertified output')
                covered_ids = [trees[i]['tree_index'] for i in np.flatnonzero(cands[B])]
                coverage.update(covered_ids)
                boxes.append({'structure_id': gi, 'certificate': method, 'certificate_value': cert,
                              'threshold': P.theta, 'family_size': math.prod(b - a + 1 for a, b in B),
                              'selected_by': st['source'],
                              'covered_exported_tree_indices': covered_ids,
                              'tree': describe_tree(sig, iter(B), P.grids, P.columns)})
            engine.clear_memo()  # keep memory to one structure; per-box results stay cached
        expected = {t['tree_index'] for t in P.records}
        if coverage != expected:
            raise AssertionError(f'Coverage incomplete: {len(expected - coverage)} trees missing')
        elapsed = time.perf_counter() - start
        n_records = len(P.records)
        summary.append({'dataset': args.dataset, 'certificate': method, 'solver': 'hybrid_greedy',
                        'n_training': len(P.y), 'n_features': P.X.shape[1],
                        'n_total_trees': P.source['n_total_trees'], 'n_exported_trees': n_records,
                        'n_structures': len(P.groups),
                        'n_interval_trees': len(boxes),
                        'redundant_coverage': totals['overlap'],
                        'compression_ratio': round(n_records / len(boxes), 6),
                        'structures_trivial': sources['greedy_trivial'],
                        'structures_greedy_k_optimal': sources['greedy_k_optimal'],
                        'structures_greedy_unproven': sources['greedy_unproven'],
                        'covered_trees': len(coverage), 'coverage_fraction': len(coverage) / n_records,
                        'all_boxes_certified': True,
                        'proven_optimal': proven_optimal,
                        'k_proven_optimal': k_proven_optimal,
                        'greedy_seconds': round(totals['greedy_seconds'], 5),
                        'bound_seconds': round(totals['bound_seconds'], 5),
                        'runtime_seconds': round(elapsed, 5),
                        'gamma': P.gamma, 'best_exported_objective': P.best, 'theta': P.theta,
                        'theta_source': P.theta_source,
                        'complete_export': P.source.get('complete_enumeration_export', False)})
        (out / f'interval_trees_hybrid_{method}.json').write_text(
            json.dumps({'metadata': summary[-1], 'boxes': boxes}, indent=2))
        flag = '' if proven_optimal else ' [NOT proven optimal]'
        print(f'{method:8s} {len(boxes):4d} interval trees | '
              f'{n_records / len(boxes):.3f}x | overlap {totals["overlap"]} | '
              f'K proven by bound {sources["greedy_k_optimal"]}, unproven {sources["greedy_unproven"]} | '
              f'time {elapsed:.2f}s | coverage {len(coverage)}/{n_records}{flag}')
    with (out / 'algorithm1_hybrid_summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    (out / 'algorithm1_hybrid_summary.json').write_text(json.dumps(summary, indent=2))
    print('Saved results to', out)
    return summary


HERE = Path(__file__).resolve().parent
# Results go to algo_1_hybrid/<dataset>/<run label>/; per-run combined CSVs to algo_1_hybrid/.
OUTPUT_ROOT = HERE / 'algo_1_hybrid'
METHODS = ['band', 'profile', 'exact']
# Skip a dataset when its summary already has every method; set False to force a rerun.
SKIP_EXISTING = True
SUMMARY_FILE = 'algorithm1_hybrid_summary.json'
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
        print(f'[{label}/{name}] running Algorithm 1 (hybrid)')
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
    print(f'Algorithm 1 (hybrid) total time {time.perf_counter() - start:.2f}s')


if __name__ == '__main__':
    main()

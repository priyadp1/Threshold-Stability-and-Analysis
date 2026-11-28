import csv
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from algorithm_1_greedy import describe_tree, find_mapping, structure_feature_nodes_from_sig
from algorithm_1_optimal import (
    ILP_TIME_LIMIT_SECONDS, MAX_CANDIDATES_PER_STRUCTURE, TOL, covered_mask, enumerate_candidates,
    load_problem, solve_lexicographic,
)


def greedy_structure_boxes(engine, sig, trees, grids, objectives, method, theta):
    vectors = [t['indices'] for t in trees]
    k = len(vectors[0])
    projection = tuple((min(v[d] for v in vectors), max(v[d] for v in vectors)) for d in range(k))
    if engine.certificate(projection, method) <= theta + 1e-8:
        return [projection]
    feats = structure_feature_nodes_from_sig(sig)
    candidates = []
    remaining = set(range(len(trees)))
    while remaining:
        seed = min(remaining, key=lambda i: (objectives[trees[i]['tree_index']], trees[i]['tree_index']))
        B = tuple((v, v) for v in vectors[seed])
        while True:
            options = []
            for d, (lo, hi) in enumerate(B):
                for direction in (-1, 1):
                    new = (lo-1, hi) if direction == -1 else (lo, hi+1)
                    # b = U[hi+1] must exist, so hi <= len(U) - 2.
                    if new[0] < 0 or new[1] >= len(grids[feats[d]]) - 1:
                        continue
                    proposal = B[:d] + (new,) + B[d+1:]
                    cert = engine.certificate(proposal, method)
                    if cert <= theta + 1e-8:
                        gained = sum(all(a <= v[j] <= b for j, (a, b) in enumerate(proposal))
                                     for i, v in enumerate(vectors) if i in remaining)
                        options.append((-gained, cert, d, direction, proposal))
            if not options:
                break
            options.sort()
            B = options[0][-1]
        candidates.append(B)
        covered = {i for i in remaining if all(a <= vectors[i][d] <= b for d, (a, b) in enumerate(B))}
        if not covered:
            raise AssertionError('Greedy box failed to cover its seed')
        remaining -= covered
    return candidates


def solve_structure(engine, sig, trees, V, P, method, args):
    t0 = time.perf_counter()
    greedy = greedy_structure_boxes(engine, sig, trees, P.grids, P.objectives, method, P.theta)
    greedy_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    cands, complete = enumerate_candidates(engine, V, method, P.theta, args.max_candidates)
    n_enumerated = len(cands)
    n_greedy_added = 0
    for B in greedy:
        if B not in cands:
            cands[B] = covered_mask(V, B)
            n_greedy_added += 1
    cand_seconds = time.perf_counter() - t0

    pool = list(cands)
    index = {B: j for j, B in enumerate(pool)}
    greedy_sel = [index[B] for B in dict.fromkeys(greedy)]
    n = len(V)
    greedy_overlap = int(sum(cands[pool[j]].sum() for j in greedy_sel)) - n
    stats = {'greedy_k': len(greedy_sel), 'n_enumerated': n_enumerated, 'n_greedy_added': n_greedy_added,
             'n_pool': len(pool), 'enumeration_complete': complete, 'ilp_seconds': 0.0,
             'greedy_seconds': greedy_seconds, 'cand_seconds': cand_seconds}

    if len(greedy_sel) == 1:
        # One certified box covers everything: K* = 1, overlap 0, nothing to improve.
        stats.update(source='greedy_trivial', proven_optimal=True, k=1, overlap=0)
        return pool, cands, greedy_sel, stats

    A = np.column_stack([cands[B] for B in pool])
    try:
        selected, k_ilp, overlap_ilp, info = solve_lexicographic(A, args.time_limit)
        stats['ilp_seconds'] = info['ilp_seconds']
        ilp_optimal = info['proven_optimal']
    except RuntimeError as e:
        print(f'    ILP failed ({e}); using greedy')
        selected, k_ilp, overlap_ilp, ilp_optimal = None, math.inf, math.inf, False

    if selected is not None and (k_ilp, overlap_ilp) <= (len(greedy_sel), greedy_overlap):
        source = 'ilp_improved' if k_ilp < len(greedy_sel) else 'ilp_tie'
        stats.update(source=source, proven_optimal=complete and ilp_optimal, k=k_ilp, overlap=overlap_ilp)
        return pool, cands, list(selected), stats
    # Greedy is in the pool, so an optimal ILP can never land here; only a time-limited/failed one.
    stats.update(source='greedy_fallback', proven_optimal=False, k=len(greedy_sel), overlap=greedy_overlap)
    return pool, cands, greedy_sel, stats


def run(args):
    P = load_problem(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for method in args.methods:
        start = time.perf_counter()
        boxes, coverage = [], set()
        totals = dict(k=0, overlap=0, greedy_k=0, n_enumerated=0, n_greedy_added=0, n_pool=0,
                      ilp_seconds=0.0, greedy_seconds=0.0, cand_seconds=0.0)
        sources = {'greedy_trivial': 0, 'ilp_improved': 0, 'ilp_tie': 0, 'greedy_fallback': 0}
        enumeration_complete, proven_optimal = True, True
        for gi, (sig, trees) in enumerate(P.groups.items()):
            engine = P.engines[sig]
            V = np.array([t['indices'] for t in trees], dtype=np.int64).reshape(len(trees), -1)
            pool, cands, selected, st = solve_structure(engine, sig, trees, V, P, method, args)
            if st['k'] > st['greedy_k']:
                raise AssertionError('Hybrid used more boxes than greedy')
            for key in totals:
                totals[key] += st[key]
            sources[st['source']] += 1
            enumeration_complete &= st['enumeration_complete']
            proven_optimal &= st['proven_optimal']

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
        summary.append({'dataset': args.dataset, 'certificate': method, 'solver': 'hybrid_greedy_ilp',
                        'n_training': len(P.y), 'n_features': P.X.shape[1],
                        'n_total_trees': P.source['n_total_trees'], 'n_exported_trees': n_records,
                        'n_structures': len(P.groups),
                        'n_enumerated_candidates': totals['n_enumerated'],
                        'n_greedy_candidates_added': totals['n_greedy_added'],
                        'n_candidate_intervals': totals['n_pool'],
                        'n_interval_trees': len(boxes), 'n_greedy_interval_trees': totals['greedy_k'],
                        'boxes_saved_vs_greedy': totals['greedy_k'] - len(boxes),
                        'redundant_coverage': totals['overlap'],
                        'compression_ratio': round(n_records / len(boxes), 6),
                        'greedy_compression_ratio': round(n_records / totals['greedy_k'], 6),
                        'structures_trivial': sources['greedy_trivial'],
                        'structures_ilp_improved': sources['ilp_improved'],
                        'structures_ilp_tie': sources['ilp_tie'],
                        'structures_greedy_fallback': sources['greedy_fallback'],
                        'covered_trees': len(coverage), 'coverage_fraction': len(coverage) / n_records,
                        'all_boxes_certified': True,
                        'candidate_enumeration_complete': enumeration_complete,
                        'proven_optimal': proven_optimal,
                        'greedy_seconds': round(totals['greedy_seconds'], 5),
                        'candidate_seconds': round(totals['cand_seconds'], 5),
                        'ilp_seconds': round(totals['ilp_seconds'], 5),
                        'runtime_seconds': round(elapsed, 5),
                        'gamma': P.gamma, 'best_exported_objective': P.best, 'theta': P.theta,
                        'theta_source': P.theta_source,
                        'complete_export': P.source.get('complete_enumeration_export', False)})
        (out / f'interval_trees_hybrid_{method}.json').write_text(
            json.dumps({'metadata': summary[-1], 'boxes': boxes}, indent=2))
        flag = '' if proven_optimal else ' [NOT proven optimal]'
        print(f'{method:8s} {len(boxes):4d} interval trees (greedy {totals["greedy_k"]}) | '
              f'{n_records / len(boxes):.3f}x | overlap {totals["overlap"]} | '
              f'{totals["n_pool"]} candidates (+{totals["n_greedy_added"]} from greedy) | '
              f'improved {sources["ilp_improved"]}, fallback {sources["greedy_fallback"]} | '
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

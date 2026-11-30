import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix
from algorithm_1_greedy import (
    TOL, CertificateEngine, canonical_signature, coords, decode_tree, describe_tree, find_mapping,
    make_grid, parse_mapping, split_index, structure_feature_nodes,
)

MAX_CANDIDATES_PER_STRUCTURE = 50_000
ILP_TIME_LIMIT_SECONDS = 600.0


class BoxSet:
    def __init__(self, d):
        self.lo = np.empty((64, d), dtype=np.int64)
        self.hi = np.empty((64, d), dtype=np.int64)
        self.n = 0

    def add(self, lo, hi):
        if self.n == len(self.lo):
            self.lo = np.concatenate([self.lo, np.empty_like(self.lo)])
            self.hi = np.concatenate([self.hi, np.empty_like(self.hi)])
        self.lo[self.n], self.hi[self.n] = lo, hi
        self.n += 1

    def any_inside(self, lo, hi):
        n = self.n
        return n > 0 and bool(np.any(np.all(self.lo[:n] >= lo, axis=1) & np.all(self.hi[:n] <= hi, axis=1)))


def load_problem(args):
    source = json.loads(Path(args.trees).read_text())
    Xdf = pd.read_csv(args.X)
    ydf = pd.read_csv(args.y)
    if len(ydf.columns) != 1:
        raise ValueError('y_train.csv must have exactly one column')
    X = Xdf.to_numpy(dtype=float)
    y = ydf.iloc[:, 0].to_numpy(dtype=int)
    if len(X) != len(y) or not np.isfinite(X).all() or not set(np.unique(y)) <= {0, 1}:
        raise ValueError('Invalid X/y: require same row count, finite X and binary y')
    if list(Xdf.columns) != source['feature_names']:
        raise ValueError('Training feature order differs from interval_inputs.json')
    mapping, continuous = parse_mapping(args.mapping, list(Xdf.columns), X)
    grids = make_grid(X, continuous)
    gamma = int(math.floor(float(source['parameters']['lambda_reg']) * len(y) + 0.5))
    eps = float(source['parameters']['rashomon_mult'])
    records = source['trees']
    if not records:
        raise ValueError('No trees in export')
    if len({r['tree_index'] for r in records}) != len(records):
        raise ValueError('Duplicate tree indices')
    groups = defaultdict(list)
    for rec in records:
        tree = decode_tree(rec, mapping, continuous)
        sig = canonical_signature(tree)
        indices = tuple(split_index(grids[f], c) for f, c in zip(structure_feature_nodes(tree), coords(tree)))
        groups[sig].append({'tree_index': rec['tree_index'], 'indices': indices})

    engines, objectives = {}, {}
    for sig, trees in groups.items():
        engine = CertificateEngine(sig, grids, X, y, gamma)
        engines[sig] = engine
        for t in trees:
            obj = engine.certificate(tuple((i, i) for i in t['indices']), 'exact')
            if not math.isfinite(obj):
                raise ValueError(f'Tree {t["tree_index"]} has empty leaf; check split encoding')
            objectives[t['tree_index']] = obj
        engine.clear_memo()
    best = min(objectives.values())
    theta, theta_source = float(math.floor((1 + eps) * best + 0.5)), 'inferred'
    saved_bound = source.get('arborenum_bounds', {}).get('objective_bound')
    if args.theta is not None:
        theta, theta_source = float(args.theta), 'override'
    elif saved_bound is not None:
        theta, theta_source = float(saved_bound), 'arborenum'
    elif getattr(args, 'theta_from_max_exported', False):
        theta, theta_source = float(max(objectives.values())), 'max_exported'
    elif not source.get('complete_enumeration_export', False):
        raise ValueError('Partial enumeration and no saved ArborEnum bound: re-run the ArborEnum '
                         'script to backfill it, or set THETA_OVERRIDES')
    outside = [i for i, v in objectives.items() if v > theta + TOL]
    if outside:
        raise ValueError(f'{len(outside)} exported trees exceed {theta_source} cutoff {theta:.6g}. '
                         'Check Rashomon parameter convention / gamma rounding or set THETA_OVERRIDES.')
    return SimpleNamespace(source=source, columns=list(Xdf.columns), X=X, y=y, grids=grids, gamma=gamma,
                           records=records, groups=groups, engines=engines, objectives=objectives,
                           best=best, theta=theta, theta_source=theta_source)


def covered_mask(V, box):
    if not box:
        return np.ones(len(V), dtype=bool)
    lo = np.fromiter((a for a, _ in box), dtype=np.int64, count=len(box))
    hi = np.fromiter((b for _, b in box), dtype=np.int64, count=len(box))
    return np.all((V >= lo) & (V <= hi), axis=1)


def enumerate_candidates(engine, V, method, theta, limit):
    n = len(V)
    projection = tuple((int(V[:, d].min()), int(V[:, d].max())) for d in range(V.shape[1]))
    if engine.passes(projection, method, theta):
        # One box covers every tree of this structure: K*_s = 1 and overlap 0, so this is optimal.
        return {projection: np.ones(n, dtype=bool)}, True

    candidates, rejected = {}, set()
    minimal_rejected = BoxSet(V.shape[1])
    frontier = []
    for i in range(n):
        box = tuple((int(v), int(v)) for v in V[i])
        if box in candidates:
            continue
        if not engine.passes(box, method, theta):
            raise AssertionError('Exported tree is not certified as a singleton box')
        candidates[box] = covered_mask(V, box)
        frontier.append(box)

    complete = True
    while frontier and complete:
        next_frontier = []
        for box in frontier:
            mask = candidates[box]
            for i in np.flatnonzero(~mask):
                new = tuple((min(a, int(v)), max(b, int(v))) for (a, b), v in zip(box, V[i]))
                if new in candidates or new in rejected:
                    continue
                lo, hi = zip(*new)
                # Monotone certificate: no superset of a rejected box can pass either.
                if minimal_rejected.any_inside(lo, hi):
                    rejected.add(new)
                    continue
                if not engine.passes(new, method, theta):
                    rejected.add(new)
                    minimal_rejected.add(lo, hi)
                    continue
                candidates[new] = covered_mask(V, new)
                next_frontier.append(new)
                if len(candidates) >= limit:
                    complete = False
                    break
            if not complete:
                break
        frontier = next_frontier
    return candidates, complete


def greedy_cover_size(A_csr, A_csc, col_counts):
    N = A_csr.shape[0]
    gains = col_counts.astype(np.int64)
    covered = np.zeros(N, dtype=bool)
    k = 0
    while not covered.all():
        j = int(np.argmax(gains))
        rows = A_csc.indices[A_csc.indptr[j]:A_csc.indptr[j + 1]]
        new = rows[~covered[rows]]
        covered[new] = True
        gains -= np.asarray(A_csr[new].sum(axis=0), dtype=np.int64).ravel()
        k += 1
    return k


def solve_lexicographic(A, time_limit):
    N, M = A.shape
    A_csr = csr_matrix(A, dtype=np.float64)
    A_csc = A_csr.tocsc()
    col_counts = np.asarray(A_csr.sum(axis=0)).ravel().round().astype(np.int64)
    k_ub = greedy_cover_size(A_csr, A_csc, col_counts)
    W = int(np.sort(col_counts)[::-1][:k_ub].sum()) - N + 1

    t0 = time.perf_counter()
    res = milp(c=(W + col_counts).astype(np.float64),
               constraints=[LinearConstraint(A_csr, lb=np.ones(N), ub=np.full(N, np.inf))],
               integrality=np.ones(M), bounds=Bounds(np.zeros(M), np.ones(M)),
               options={'time_limit': time_limit, 'disp': False, 'mip_rel_gap': 0.0})
    seconds = time.perf_counter() - t0
    if res.x is None:
        raise RuntimeError(f'ILP failed: {res.message}')
    selected = np.flatnonzero(res.x > 0.5)
    overlap = int(col_counts[selected].sum()) - N
    info = {'ilp_status': res.status, 'ilp_seconds': seconds, 'greedy_k': k_ub,
            'proven_optimal': res.status == 0}
    return selected, len(selected), overlap, info


def run(args):
    P = load_problem(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for method in args.methods:
        start = time.perf_counter()
        cand_seconds = ilp_seconds = 0.0
        boxes, coverage = [], set()
        n_candidates, k_star_total, overlap_total = 0, 0, 0
        enumeration_complete, ilp_optimal = True, True
        for gi, (sig, trees) in enumerate(P.groups.items()):
            engine = P.engines[sig]
            V = np.array([t['indices'] for t in trees], dtype=np.int64).reshape(len(trees), -1)

            t0 = time.perf_counter()
            cands, complete = enumerate_candidates(engine, V, method, P.theta, args.max_candidates)
            cand_seconds += time.perf_counter() - t0
            enumeration_complete &= complete
            n_candidates += len(cands)

            cand_boxes = list(cands)
            if len(cand_boxes) == 1:
                selected, k_star, overlap = [0], 1, 0
            else:
                A = np.column_stack([cands[b] for b in cand_boxes])
                selected, k_star, overlap, info = solve_lexicographic(A, args.time_limit)
                ilp_seconds += info['ilp_seconds']
                ilp_optimal &= info['proven_optimal']
            k_star_total += k_star
            overlap_total += overlap

            for j in selected:
                B = cand_boxes[j]
                mask = cands[B]
                # The requested certificate itself, not the cheaper one that admitted the box.
                cert = engine.certificate(B, method)
                if cert > P.theta + TOL:
                    raise AssertionError('Uncertified output')
                covered_ids = [trees[i]['tree_index'] for i in np.flatnonzero(mask)]
                coverage.update(covered_ids)
                boxes.append({'structure_id': gi, 'certificate': method, 'certificate_value': cert,
                              'threshold': P.theta, 'family_size': math.prod(b - a + 1 for a, b in B),
                              'covered_exported_tree_indices': covered_ids,
                              'tree': describe_tree(sig, iter(B), P.grids, P.columns)})
            engine.clear_memo()  # keep memory to one structure; per-box results stay cached
        expected = {t['tree_index'] for t in P.records}
        if coverage != expected:
            raise AssertionError(f'Coverage incomplete: {len(expected - coverage)} trees missing')
        elapsed = time.perf_counter() - start
        n_records = len(P.records)
        summary.append({'dataset': args.dataset, 'certificate': method, 'solver': 'lexicographic_ilp',
                        'n_training': len(P.y), 'n_features': P.X.shape[1],
                        'n_total_trees': P.source['n_total_trees'], 'n_exported_trees': n_records,
                        'n_structures': len(P.groups), 'n_candidate_intervals': n_candidates,
                        'n_interval_trees': len(boxes), 'k_star': k_star_total,
                        'redundant_coverage': overlap_total,
                        'compression_ratio': round(n_records / len(boxes), 6),
                        'covered_trees': len(coverage), 'coverage_fraction': len(coverage) / n_records,
                        'all_boxes_certified': True,
                        'candidate_enumeration_complete': enumeration_complete,
                        'ilp_proven_optimal': ilp_optimal,
                        'proven_optimal': enumeration_complete and ilp_optimal,
                        'candidate_seconds': round(cand_seconds, 5),
                        'ilp_seconds': round(ilp_seconds, 5),
                        'runtime_seconds': round(elapsed, 5),
                        'gamma': P.gamma, 'best_exported_objective': P.best, 'theta': P.theta,
                        'theta_source': P.theta_source,
                        'complete_export': P.source.get('complete_enumeration_export', False)})
        (out / f'interval_trees_optimal_{method}.json').write_text(
            json.dumps({'metadata': summary[-1], 'boxes': boxes}, indent=2))
        flag = '' if summary[-1]['proven_optimal'] else ' [NOT proven optimal]'
        print(f'{method:8s} {len(boxes):4d} interval trees | {n_records / len(boxes):.3f}x | '
              f'overlap {overlap_total} | {n_candidates} candidates | '
              f'time {elapsed:.2f}s (candidates {cand_seconds:.2f}s, ilp {ilp_seconds:.2f}s) | coverage {len(coverage)}/{n_records}{flag}')
    with (out / 'algorithm1_optimal_summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    (out / 'algorithm1_optimal_summary.json').write_text(json.dumps(summary, indent=2))
    print('Saved results to', out)
    return summary


HERE = Path(__file__).resolve().parent
# Results go to algo_1_optimal/<dataset>/<run label>/; per-run combined CSVs to algo_1_optimal/.
OUTPUT_ROOT = HERE / 'algo_1_optimal'
METHODS = ['band', 'profile', 'exact']
# Skip a dataset when its summary already has every method; set False to force a rerun.
SKIP_EXISTING = True
SUMMARY_FILE = 'algorithm1_optimal_summary.json'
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
        print(f'[{label}/{name}] running Algorithm 1 (optimal)')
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
    print(f'Algorithm 1 (optimal) total time {time.perf_counter() - start:.2f}s')


if __name__ == '__main__':
    main()

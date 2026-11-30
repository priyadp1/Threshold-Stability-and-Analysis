import csv
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from algorithm_1_greedy import describe_tree, find_mapping, structure_feature_nodes_from_sig
from algorithm_1_optimal import (
    ILP_TIME_LIMIT_SECONDS, MAX_CANDIDATES_PER_STRUCTURE, TOL, covered_mask, load_problem,
    solve_lexicographic,
)
SKIP_ENUMERATION_WHEN_K_PROVEN = True
DOMINANCE_CHUNK_CELLS = 4_000_000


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


class RejectedBoxes:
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

    def any_inside(self, lo, hi, start=0):
        s, e = self.lo[start:self.n], self.hi[start:self.n]
        return len(s) > 0 and bool(np.any(np.all(s >= lo, axis=1) & np.all(e <= hi, axis=1)))

    def any_inside_batch(self, LO, HI):
        m, d = LO.shape
        out = np.zeros(m, dtype=bool)
        if self.n == 0 or m == 0:
            return out
        s, e = self.lo[:self.n], self.hi[:self.n]
        step = max(1, DOMINANCE_CHUNK_CELLS // max(1, self.n * max(d, 1)))
        for i in range(0, m, step):
            lo, hi = LO[i:i + step, None, :], HI[i:i + step, None, :]
            out[i:i + step] = np.any(np.all(s[None] >= lo, axis=2) & np.all(e[None] <= hi, axis=2), axis=1)
        return out


def enumerate_candidates_fast(engine, V, method, theta, limit):
    n, d = V.shape
    projection = tuple((int(V[:, j].min()), int(V[:, j].max())) for j in range(d))
    if engine.passes(projection, method, theta):
        # One box covers every tree of this structure: K*_s = 1 and overlap 0, so this is optimal.
        return {projection: np.ones(n, dtype=bool)}, True

    candidates, rejected = {}, set()
    minimal_rejected = RejectedBoxes(d)
    frontier = []
    for i in range(n):
        box = tuple((int(v), int(v)) for v in V[i])
        if box in candidates:
            continue
        if not engine.passes(box, method, theta):
            raise AssertionError('Exported tree is not certified as a singleton box')
        candidates[box] = inside(V, V[i], V[i])
        frontier.append(box)

    complete = True
    while frontier and complete:
        next_frontier = []
        for box in frontier:
            unc = V[~candidates[box]]
            if not len(unc):
                continue
            lo = np.fromiter((a for a, _ in box), dtype=np.int64, count=d)
            hi = np.fromiter((b for _, b in box), dtype=np.int64, count=d)
            joins = np.hstack([np.minimum(lo, unc), np.maximum(hi, unc)])
            # Distinct joins in first-occurrence order, matching the original per-tree loop.
            _, first = np.unique(joins, axis=0, return_index=True)
            joins = joins[np.sort(first)]
            keys = [tuple(zip(r[:d], r[d:])) for r in joins.tolist()]
            fresh = np.fromiter((k not in candidates and k not in rejected for k in keys),
                                dtype=bool, count=len(keys))
            idx = np.flatnonzero(fresh)
            if not len(idx):
                continue
            # Monotone certificate: no superset of a rejected box can pass either.
            r0 = minimal_rejected.n
            dominated = minimal_rejected.any_inside_batch(joins[idx, :d], joins[idx, d:])
            for j, dom in zip(idx.tolist(), dominated.tolist()):
                new = keys[j]
                nlo, nhi = joins[j, :d], joins[j, d:]
                # Also check boxes rejected earlier in this same batch.
                if dom or minimal_rejected.any_inside(nlo, nhi, start=r0):
                    rejected.add(new)
                    continue
                if not engine.passes(new, method, theta):
                    rejected.add(new)
                    minimal_rejected.add(nlo, nhi)
                    continue
                candidates[new] = inside(V, nlo, nhi)
                next_frontier.append(new)
                if len(candidates) >= limit:
                    complete = False
                    break
            if not complete:
                break
        frontier = next_frontier
    return candidates, complete


def solve_structure(engine, sig, trees, V, P, method, args):
    t0 = time.perf_counter()
    greedy, seeds = greedy_structure_boxes(engine, sig, trees, P.grids, P.objectives, method, P.theta)
    greedy_seconds = time.perf_counter() - t0
    n = len(V)

    if SKIP_ENUMERATION_WHEN_K_PROVEN and len(greedy) > 1:
        t0 = time.perf_counter()
        k_proven = seeds_pairwise_incompatible(engine, V, seeds, method, P.theta)
        bound_seconds = time.perf_counter() - t0
        if k_proven:
            cands = {B: covered_mask(V, B) for B in greedy}
            pool = list(cands)
            overlap = int(sum(m.sum() for m in cands.values())) - n
            stats = {'greedy_k': len(pool), 'n_enumerated': 0, 'n_greedy_added': 0, 'n_pool': len(pool),
                     'enumeration_complete': True, 'ilp_seconds': 0.0, 'greedy_seconds': greedy_seconds,
                     'cand_seconds': bound_seconds, 'source': 'greedy_k_optimal',
                     'k_proven_optimal': True, 'proven_optimal': overlap == 0, 'k': len(pool),
                     'overlap': overlap}
            return pool, cands, list(range(len(pool))), stats
        greedy_seconds += bound_seconds

    t0 = time.perf_counter()
    cands, complete = enumerate_candidates_fast(engine, V, method, P.theta, args.max_candidates)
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
    greedy_overlap = int(sum(cands[pool[j]].sum() for j in greedy_sel)) - n
    stats = {'greedy_k': len(greedy_sel), 'n_enumerated': n_enumerated, 'n_greedy_added': n_greedy_added,
             'n_pool': len(pool), 'enumeration_complete': complete, 'ilp_seconds': 0.0,
             'greedy_seconds': greedy_seconds, 'cand_seconds': cand_seconds}

    if len(greedy_sel) == 1:
        # One certified box covers everything: K* = 1, overlap 0, nothing to improve.
        stats.update(source='greedy_trivial', proven_optimal=True, k_proven_optimal=True, k=1, overlap=0)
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
        stats.update(source=source, proven_optimal=complete and ilp_optimal,
                     k_proven_optimal=complete and ilp_optimal, k=k_ilp, overlap=overlap_ilp)
        return pool, cands, list(selected), stats
    # Greedy is in the pool, so an optimal ILP can never land here; only a time-limited/failed one.
    stats.update(source='greedy_fallback', proven_optimal=False, k_proven_optimal=False,
                 k=len(greedy_sel), overlap=greedy_overlap)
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
        sources = {'greedy_trivial': 0, 'greedy_k_optimal': 0, 'ilp_improved': 0, 'ilp_tie': 0,
                   'greedy_fallback': 0}
        enumeration_complete, proven_optimal, k_proven_optimal = True, True, True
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
                        'structures_greedy_k_optimal': sources['greedy_k_optimal'],
                        'structures_ilp_improved': sources['ilp_improved'],
                        'structures_ilp_tie': sources['ilp_tie'],
                        'structures_greedy_fallback': sources['greedy_fallback'],
                        'covered_trees': len(coverage), 'coverage_fraction': len(coverage) / n_records,
                        'all_boxes_certified': True,
                        'candidate_enumeration_complete': enumeration_complete,
                        'proven_optimal': proven_optimal,
                        'k_proven_optimal': k_proven_optimal,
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
              f'K proven by bound {sources["greedy_k_optimal"]}, '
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

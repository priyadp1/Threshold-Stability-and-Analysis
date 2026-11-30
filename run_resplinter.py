import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from splinter import RESPLINTER, export_text
from splinter.explore import explanation_size
from splinter.rid import compute_rid
from splinter.tree import MWLeaf, count_leaves, predict_encoded
import random

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
LAMBDA_REG      = 0.01             
DEPTH_BUDGET    = 4                
LOOKAHEAD_DEPTH = 2               
RASHOMON_MULT   = 0.05             
MAX_ARITIES     = [2, 3, 4, 5]     
BEAM_WIDTHS     = [2, 8, 32]       
SHAPE_MODE      = False           
LGBM_NUM_LEAVES = 31              
LGBM_N_ESTIMATORS = 200            
LGBM_N_ESTIMATORS_OVERRIDES = {"heloc": 50}   
N_CPUS          = 8                
RUNTIME_LIMIT_SECONDS = None       
N_SAMPLED_TREES = 500             
MAX_EXPORTED_TREES = 100_000       
RID_N_BOOT      = 10             
RID_SEED        = 0
current = Path(__file__).resolve()
while current.name != "Threshold-Stability-and-Analysis":
    current = current.parent
BASEDIR = current
DATA_DIR    = BASEDIR / "DatasetWork"
RESULTS_DIR = BASEDIR / "resplinter_results"
DATASETS = {
    "abalone": {
        "path": DATA_DIR / "abalone_processed.csv",
        "target_col": "label",
        "drop_cols": ["label"],
        "label_map": None,
    },
    "adult": {
        "path": DATA_DIR / "adult_processed.csv",
        "target_col": "label",
        "drop_cols": ["label"],
        "label_map": None,
    },
    "aging": {
        "path": DATA_DIR / "aging_processed.csv",
        "target_col": "label",
        "drop_cols": ["label"],
        "label_map": None,
    },
    "bank": {
        "path": DATA_DIR / "bank_processed.csv",
        "target_col": "label",
        "drop_cols": ["label"],
        "label_map": None,
    },
    "bike": {
        "path": DATA_DIR / "bike_processed.csv",
        "target_col": "label",
        "drop_cols": ["label"],
        "label_map": None,
    },
    "churn": {
        "path": DATA_DIR / "churn_processed.csv",
        "target_col": "label",
        "drop_cols": ["label"],
        "label_map": None,
    },
    "compas": {
        "path": DATA_DIR / "compas_processed.csv",
        "target_col": "label",
        "drop_cols": ["label"],
        "label_map": None,
    },
    "credit": {
        "path": DATA_DIR / "credit_processed.csv",
        "target_col": "label",
        "drop_cols": ["label"],
        "label_map": None,
    },
    "diabetes": {
        "path": DATA_DIR / "diabetes_processed.csv",
        "target_col": "label",
        "drop_cols": ["label"],
        "label_map": None,
    },
    "heloc": {
        "path": DATA_DIR / "heloc_processed.csv",
        "target_col": "label",
        "drop_cols": ["label"],
        "label_map": None,
    },
    "phishing": {
        "path": DATA_DIR / "phishing_processed.csv",
        "target_col": "label",
        "drop_cols": ["label"],
        "label_map": None,
    },
    "pol": {
        "path": DATA_DIR / "pol_processed.csv",
        "target_col": "label",
        "drop_cols": ["label"],
        "label_map": None,
    },
    "shopping": {
        "path": DATA_DIR / "shopping_processed.csv",
        "target_col": "label",
        "drop_cols": ["label"],
        "label_map": None,
    },
    "student": {
        "path": DATA_DIR / "student_processed.csv",
        "target_col": "label",
        "drop_cols": ["label"],
        "label_map": None,
    },
}


class PaperRESPLINTER(RESPLINTER):
    n_threads = N_CPUS
    completion_batches = N_CPUS


def load_dataset(cfg):
    df = pd.read_csv(cfg["path"])
    if cfg.get("na_strategy") == "drop_columns":
        df = df.drop(columns=cfg["cols_to_drop_for_na"])
    else:
        df = df.dropna(axis=1, how="all")
        df = df.dropna()

    if cfg["label_map"]:
        df[cfg["target_col"]] = df[cfg["target_col"]].map(cfg["label_map"])

    X = df.drop(columns=cfg["drop_cols"])
    y = df[cfg["target_col"]]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    cat_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
    if cat_cols:
        X_train = pd.get_dummies(X_train, columns=cat_cols, drop_first=False)
        X_test = pd.get_dummies(X_test, columns=cat_cols, drop_first=False)
        X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)

    return X_train, X_test, y_train.reset_index(drop=True), y_test.reset_index(drop=True)


def make_model(dataset_name, max_k, beam_width):
    return PaperRESPLINTER(
        max_depth=DEPTH_BUDGET,
        lookahead_depth=LOOKAHEAD_DEPTH,
        max_k=max_k,
        reg=LAMBDA_REG,
        theta=RASHOMON_MULT,
        beam_width=beam_width,
        lgbm_n_estimators=LGBM_N_ESTIMATORS_OVERRIDES.get(dataset_name, LGBM_N_ESTIMATORS),
        lgbm_num_leaves=LGBM_NUM_LEAVES,
        lgbm_random_state=RANDOM_SEED,
        shape_mode=SHAPE_MODE,
        time_limit=RUNTIME_LIMIT_SECONDS,
    )


def fit_model(dataset_name, X_train, y_train, max_k, beam_width):
    model = make_model(dataset_name, max_k, beam_width)
    model.fit(X_train, y_train)
    bounds = {
        "objective_bound": float(model.theta_bound_),
        "reference_objective": float(model.opt_),
        "min_objective": float(model.opt_),
        "stored_objective_bound": float(model.rashomon_bound_),
    }
    return model, bounds


def tree_paths_str(tree, classes):
    paths, preds = [], []

    def walk(node, conds):
        if isinstance(node, MWLeaf):
            paths.append(" & ".join(conds) if conds else "(root)")
            preds.append(int(classes[node.prediction]))
            return
        name, thr = node.feature_name, node.thresholds
        for i, child in enumerate(node.children):
            if i == 0:
                cond = f"{name} < {thr[0]}"
            elif i == len(thr):
                cond = f"{name} >= {thr[-1]}"
            else:
                cond = f"{thr[i - 1]} <= {name} < {thr[i]}"
            walk(child, conds + [cond])

    walk(tree, [])
    return paths, preds


def tree_predictions(model, tree, X):
    return model.classes_[predict_encoded(tree, np.asarray(X, dtype=np.float64))]


def export_tree_indices(model):
    n_trees = int(model.tree_count_at_target_)
    if n_trees <= MAX_EXPORTED_TREES:
        return list(range(n_trees))
    _, idxs = model.sample_trees(MAX_EXPORTED_TREES, seed=RANDOM_SEED,
                                 at_target=True, return_indices=True)
    return sorted(set(int(i) for i in idxs))


def export_resplinter_thresholds(model, X_train, out_dir):
    names = list(X_train.columns)
    output = {
        "n_thresholds": int(sum(len(v) for v in model.lgbm_thresholds_.values())),
        "thresholds": {names[int(j)]: [float(t) for t in v]
                       for j, v in sorted(model.lgbm_thresholds_.items())},
    }
    with open(out_dir / "resplinter_thresholds.json", "w") as f:
        json.dump(output, f, indent=2)
    return output


def save_interval_inputs(model, X_train, y_train, sampled_tree_indices, n_trees, out_dir,
                         bounds, max_k, beam_width):
    interval_dir = out_dir / "interval_inputs"
    interval_dir.mkdir(parents=True, exist_ok=True)
    X_train.reset_index(drop=True).to_csv(interval_dir / "X_train.csv", index=False)
    y_train.reset_index(drop=True).to_csv(interval_dir / "y_train.csv", index=False)

    exported_trees = []
    for idx in sampled_tree_indices:
        try:
            tree = model.get_tree(idx)
            paths_str, leaf_preds = tree_paths_str(tree, model.classes_)
            exported_trees.append({
                "tree_index": int(idx),
                "paths": paths_str,
                "predictions": leaf_preds,
            })
        except Exception as e:
            print(f"Interval export failed on tree {idx}: {e}")

    payload = {
        "n_total_trees": int(n_trees),
        "n_exported_trees": len(exported_trees),
        "complete_enumeration_export": len(exported_trees) == n_trees,
        "feature_names": list(X_train.columns),
        "parameters": {
            "lambda_reg": LAMBDA_REG,
            "depth_budget": DEPTH_BUDGET,
            "lookahead_depth": LOOKAHEAD_DEPTH,
            "rashomon_mult": RASHOMON_MULT,
            "max_k": max_k,
            "beam_width": beam_width,
            "shape_mode": SHAPE_MODE,
            "lgbm_num_leaves": LGBM_NUM_LEAVES,
            "lgbm_n_estimators": model.lgbm_n_estimators,
            "runtime_limit_seconds": RUNTIME_LIMIT_SECONDS,
            "random_seed": RANDOM_SEED,
        },
        "resplinter_bounds": bounds,
        "rashomon_complete": model.rashomon_complete_,
        "trees": exported_trees,
    }

    with open(interval_dir / "interval_inputs.json", "w") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved {len(exported_trees)} trees for interval-split analysis.")


def run_config(dataset_name, X_train, X_test, y_train, y_test, max_k, beam_width):
    out_dir = RESULTS_DIR / dataset_name / f"G{max_k}_B{beam_width}"
    out_dir.mkdir(parents=True, exist_ok=True)

    _expected_outputs = [
        "resplinter_results.txt",
        "resplinter_first_tree.txt",
        "resplinter_tree_size.json",
        "resplinter_sampled_trees.json",
        "resplinter_first_tree_paths.txt",
        "resplinter_rid.json",
        "interval_inputs/interval_inputs.json",
        "resplinter_thresholds.json",
    ]
    if all((out_dir / f).exists() for f in _expected_outputs):
        print(f"  [RESPLINTER] Skipping {dataset_name} G={max_k} B={beam_width} — results already exist.")
        return

    print(f"  [RESPLINTER] Training on {dataset_name} (G={max_k}, B={beam_width})...")
    start = time.perf_counter()
    model, bounds = fit_model(dataset_name, X_train, y_train, max_k, beam_width)
    duration = time.perf_counter() - start

    export_resplinter_thresholds(model, X_train, out_dir)
    model.dag_.save(str(out_dir / "resplinter_dag.bin"))
    dag_size_bytes = (out_dir / "resplinter_dag.bin").stat().st_size

    n_trees = int(model.tree_count_at_target_)
    sampled_tree_indices = export_tree_indices(model)

    tree_idx = 0   
    first_tree = model.get_tree(tree_idx)
    test_preds = tree_predictions(model, first_tree, X_test)
    acc = accuracy_score(y_test, test_preds)
    first_aes = float(np.mean(explanation_size(first_tree, X_test.to_numpy(dtype=np.float64))))

    n_leaves = int(count_leaves(first_tree))
    tree_size = {
        "n_leaves": n_leaves,
        "n_trees_in_set": n_trees,
        "n_trees_stored": int(model.tree_count_),
        "n_sampled_trees": len(sampled_tree_indices),
        "dag_nodes": int(model.n_dag_nodes_),
        "dag_size_bytes": int(dag_size_bytes),
    }
    with open(out_dir / "resplinter_tree_size.json", "w") as f:
        json.dump(tree_size, f, indent=2)

    all_tree_paths = []
    for idx in sampled_tree_indices:
        try:
            paths_str, leaf_preds = tree_paths_str(model.get_tree(idx), model.classes_)
            all_tree_paths.append({
                "tree_index": idx,
                "paths": paths_str,
                "predictions": leaf_preds,
            })
        except Exception as e:
            print(f"Failed on tree {idx}: {e}")

    metadata = {
        "n_total_trees": n_trees,
        "n_sampled_trees": len(sampled_tree_indices),
        "trees": all_tree_paths,
    }
    with open(out_dir / "resplinter_sampled_trees.json", "w") as f:
        json.dump(metadata, f, indent=2)

    save_interval_inputs(
        model=model,
        X_train=X_train,
        y_train=y_train,
        sampled_tree_indices=sampled_tree_indices,
        n_trees=n_trees,
        out_dir=out_dir,
        bounds=bounds,
        max_k=max_k,
        beam_width=beam_width,
    )

    with open(out_dir / "resplinter_first_tree.txt", "w", encoding="utf-8") as fh:
        fh.write(export_text(first_tree, classes=model.classes_) + "\n")

    X_test_np = X_test.to_numpy(dtype=np.float64)
    sample_trees = model.sample_trees(N_SAMPLED_TREES, seed=RANDOM_SEED, at_target=True)
    sample_acc = [accuracy_score(y_test, tree_predictions(model, t, X_test_np)) for t in sample_trees]
    sample_aes = [float(np.mean(explanation_size(t, X_test_np))) for t in sample_trees]
    counts, n_counted, _ = model.predict_class1_counts(X_test, at_target=True)
    p = np.array([c / n_counted for c in counts], dtype=np.float64)
    mu = float(np.mean([0 < c < n_counted for c in counts]))
    alpha_p90 = float(np.percentile(np.minimum(p, 1.0 - p), 90))
    majority_acc = accuracy_score(y_test, model.predict(X_test))
    feature_names = list(X_train.columns)
    print(f"  [RESPLINTER] Computing Rashomon Importance Distribution...")
    try:
        rid_start = time.perf_counter()
        rid = compute_rid(
            make_model(dataset_name, max_k, beam_width),
            X_train,
            y_train,
            B=RID_N_BOOT,
            random_state=RID_SEED,
            out_dir=out_dir / "rid_checkpoints",
        )
        rid_duration = time.perf_counter() - rid_start

        with open(out_dir / "resplinter_rid.json", "w") as f:
            json.dump(
                {
                    "feature_names": feature_names,
                    "mean_sub_mr": [float(rid.mean(j)) for j in range(len(feature_names))],
                    "n_boot": rid.B,
                    "n_boot_ok": rid.B_ok,
                    "modes": list(rid.modes),
                },
                f,
                indent=2,
            )
        rid.summary().to_csv(out_dir / "resplinter_rid_summary.csv")
        rid_error = None
    except Exception as e:
        rid_duration = 0.0
        rid_error = str(e)

    print("Get Tree Paths:")
    paths_str, leaf_preds = tree_paths_str(first_tree, model.classes_)
    with open(out_dir / "resplinter_first_tree_paths.txt", "w", encoding="utf-8") as fh:
        for path, pred in zip(paths_str, leaf_preds):
            print(f"Path: {path} -> Prediction: {pred}")
            fh.write(f"{path} -> {pred}\n")

    report = model.guarantee()
    with open(out_dir / "resplinter_results.txt", "w") as f:
        f.write(f"Accuracy: {acc}")
        f.write(f"\nConfusion Matrix:\n{confusion_matrix(y_test, test_preds)}")
        f.write(f"\nClassification Report:\n{classification_report(y_test, test_preds)}")
        f.write(f"\nRESPLINTER completed in {duration:.2f} seconds "
                f"(LightGBM {model.lgbm_time_:.2f}s, solver {model.fit_time_:.2f}s)")
        f.write(f"\nRashomon set size: {n_trees}")
        f.write(f"\nObjective bound: {bounds['objective_bound']} "
                f"(reference objective {bounds['reference_objective']}, "
                f"minimum objective {bounds['min_objective']})")
        f.write(f"\nRashomon set complete: {report['complete']}")
        if report["incomplete_reason"]:
            f.write(f"\nIncomplete reason: {report['incomplete_reason']}")
        f.write(f"\nBest tree certified optimal: {report['best_tree_certified_optimal']}")
        f.write(f"\nDAG: {model.n_dag_nodes_} nodes, {dag_size_bytes / 1024:.1f} KB")
        f.write(f"\nTree Size (tree 0): {n_leaves} leaves, "
                f"average explanation size {first_aes:.3f}")
        f.write(f"\nSampled trees ({N_SAMPLED_TREES}): median test accuracy "
                f"{np.median(sample_acc):.4f}, median average explanation size "
                f"{np.median(sample_aes):.3f}")
        f.write(f"\nPredictive multiplicity: mu = {mu:.4f}, alpha_p90 = {alpha_p90:.4f}")
        f.write(f"\nMajority vote of the set, test accuracy: {majority_acc:.4f}")
        if rid_error is None:
            f.write(f"\nRID computed in {rid_duration:.2f} seconds (see resplinter_rid.json)")
        else:
            f.write(f"\nRID: Error - {rid_error}")

    print(f"  [RESPLINTER] Accuracy: {acc:.4f} | Time: {duration:.2f}s | Trees: {n_trees}")


def run_dataset(dataset_name, cfg):
    X_train, X_test, y_train, y_test = load_dataset(cfg)
    for max_k in MAX_ARITIES:
        for beam_width in BEAM_WIDTHS:
            try:
                run_config(dataset_name, X_train, X_test, y_train, y_test, max_k, beam_width)
            except Exception as e:
                print(f"  [RESPLINTER] {dataset_name} G={max_k} B={beam_width} failed: {e}")


if __name__ == "__main__":
    for dataset_name, cfg in DATASETS.items():
        print(f"\n{'='*60}\nDataset: {dataset_name}\n{'='*60}")
        try:
            run_dataset(dataset_name, cfg)
        except Exception as e:
            print(f"  [RESPLINTER] {dataset_name} failed: {e}")

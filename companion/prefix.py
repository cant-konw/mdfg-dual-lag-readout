import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from check_release import bank_from_release, run_author_script
from probe import DATASETS, UPSTREAM_REVISION, WINDOWS, sha256


LEVELS = np.array([0, 0.1, 0.3, 0.5, 0.7, 0.9, 1])
BUDGETS = (10, 15, 20, 25, 30)
ENCODINGS = {
    "binary": (LEVELS[:, None] >= 0.5).astype(float),
    "mean_score": LEVELS[:, None],
    "ordinal": (LEVELS[:, None] >= LEVELS[None, 1:]).astype(float),
}
EPSILON = 1e-10


def labels_for(upstream, dataset, split, windows):
    path = upstream / "wavelet_feature" / dataset / f"{split}_label.npy"
    labels = np.load(path, allow_pickle=False).reshape(-1)
    if len(labels) * WINDOWS != windows or not np.array_equal(np.unique(labels), (0, 2)):
        raise ValueError(f"Unexpected label data: {path}")
    return labels == 2


def grade_indices(scores):
    grades = np.searchsorted(LEVELS, scores)
    if np.any(grades >= len(LEVELS)) or not np.array_equal(LEVELS[grades], scores):
        raise ValueError("Unexpected MDFG grades")
    return grades.reshape(-1, WINDOWS)


def fit_head(grades, labels, encoding, groups, observation_weights):
    positions = np.arange(grades.shape[1])
    membership = np.eye(int(groups.max()) + 1)[groups] * observation_weights[:, None]
    features = np.einsum("ntk,tg->ngk", encoding[grades], membership)
    features = features.reshape(len(grades), -1)
    scaler = StandardScaler().fit(features)
    head = LogisticRegression(class_weight="balanced", max_iter=500).fit(
        scaler.transform(features), labels
    )
    coefficients = head.coef_[0] / scaler.scale_
    intercept = float(head.intercept_[0] - coefficients @ scaler.mean_)
    grade_values = coefficients.reshape(membership.shape[1], -1) @ encoding.T
    weights = grade_values[groups] * observation_weights[:, None]
    unrolled = intercept + weights[positions, grades].sum(axis=1)
    np.testing.assert_allclose(unrolled, head.decision_function(scaler.transform(features)))
    return intercept, weights


def evaluate_labels(labels, logits):
    decisions = logits >= 0
    return {
        "balanced_accuracy": float(balanced_accuracy_score(labels, decisions)),
        "auroc": float(roc_auc_score(labels, logits)),
        "fatigue_recall": float(decisions[labels].mean()),
        "alert_recall": float((~decisions[~labels]).mean()),
    }


def evaluate_certificate(grades, labels, intercept, weights):
    positions = np.arange(WINDOWS)
    prefixes = intercept + weights[positions, grades].cumsum(axis=1)
    full = prefixes[:, -1]
    min_remaining = np.cumsum(weights.min(axis=1)[::-1])[::-1]
    max_remaining = np.cumsum(weights.max(axis=1)[::-1])[::-1]
    lower = prefixes + np.r_[min_remaining[1:], 0.0]
    upper = prefixes + np.r_[max_remaining[1:], 0.0]
    if np.any(lower > full[:, None] + EPSILON) or np.any(upper < full[:, None] - EPSILON):
        raise ValueError("Complete reading fell outside the certificate")
    certified = (lower > EPSILON) | (upper < -EPSILON)
    certified[:, -1] = True
    exits = certified.argmax(axis=1)
    decisions = lower[np.arange(len(grades)), exits] >= 0
    flips = int(np.count_nonzero(decisions != (full >= 0)))
    if flips:
        raise ValueError("Certified decision disagreed with the full additive classifier")
    time_seconds = 1 + exits / 2
    return {
        **evaluate_labels(labels, full),
        "label_flips_against_same_full_head": flips,
        "mean_seconds": float(time_seconds.mean()),
        "median_seconds": float(np.median(time_seconds)),
        "p90_seconds": float(np.percentile(time_seconds, 90)),
        "mean_seconds_alert": float(time_seconds[~labels].mean()),
        "mean_seconds_fatigue": float(time_seconds[labels].mean()),
        "fraction_decided_by_seconds": {
            str(seconds): float((time_seconds <= seconds).mean()) for seconds in BUDGETS
        },
        "exit_seconds_per_clip": time_seconds.tolist(),
    }


def candidate_metrics(train, train_labels, test, test_labels):
    output = {}
    positions = np.arange(WINDOWS)
    strengths = (0.0, 1.0, 2.0)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(
        train, train_labels
    ))
    for name, encoding in ENCODINGS.items():
        for segments in (1, 3):
            groups = positions * segments // WINDOWS
            for strength in strengths:
                observation_weights = np.exp(-strength * positions / (WINDOWS - 1))
                fold_metrics = []
                for fitting, validation in folds:
                    intercept, weights = fit_head(
                        train[fitting], train_labels[fitting], encoding, groups, observation_weights
                    )
                    fold_metrics.append(evaluate_certificate(
                        train[validation], train_labels[validation], intercept, weights
                    ))
                intercept, weights = fit_head(
                    train, train_labels, encoding, groups, observation_weights
                )
                key = f"{name}_{segments}_blocks_{strength}_early_weight"
                output[key] = {
                    "train_cv": {
                        field: float(np.mean([result[field] for result in fold_metrics]))
                        for field in ("balanced_accuracy", "auroc", "mean_seconds")
                    },
                    "test": evaluate_certificate(test, test_labels, intercept, weights),
                }
    return output


def fixed_prefix_metrics(train, train_labels, test, test_labels):
    output = {}
    for seconds in BUDGETS:
        windows = 2 * seconds - 1
        positions = np.arange(windows)
        groups = positions * 3 // windows
        intercept, weights = fit_head(
            train[:, :windows], train_labels, ENCODINGS["ordinal"], groups, np.ones(windows)
        )
        logits = intercept + weights[positions, test[:, :windows]].sum(axis=1)
        output[str(seconds)] = evaluate_labels(test_labels, logits)
    return output


def run_dataset(upstream, dataset, workdir):
    release = run_author_script(upstream, dataset, workdir)
    bank = bank_from_release(release)
    train_scores = np.asarray(release["retrain"], dtype=np.float64)
    test_scores = np.asarray(release["redattest"], dtype=np.float64)
    for name, scores in (("remaining0", train_scores), ("remaining1", test_scores)):
        direct = bank.quadratic_batch(np.asarray(release[name], dtype=np.float64))
        matched = bank.grades(np.log(np.exp(direct) + 1e-10))
        if not np.array_equal(matched, scores):
            raise ValueError(f"Quadratic matching disagreed with the author script: {dataset}")
    train, test = grade_indices(train_scores), grade_indices(test_scores)
    train_labels = labels_for(upstream, dataset, "train", len(train_scores))
    test_labels = labels_for(upstream, dataset, "test", len(test_scores))
    mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(128, 64, 32), early_stopping=True, max_iter=200,
            random_state=20261202,
        ),
    ).fit(LEVELS[train], train_labels)
    result = {
        "train_clips": len(train),
        "test_clips": len(test),
        "test_labels": test_labels.tolist(),
        "full_mlp_30_seconds": evaluate_labels(
            test_labels, mlp.predict_proba(LEVELS[test])[:, 1] - 0.5
        ),
        "fixed_ordinal_prefix": fixed_prefix_metrics(train, train_labels, test, test_labels),
        "certificates": candidate_metrics(train, train_labels, test, test_labels),
    }
    print(dataset, "MLP", result["full_mlp_30_seconds"], "fixed", result["fixed_ordinal_prefix"])
    for name, entry in result["certificates"].items():
        summary = {key: value for key, value in entry["test"].items() if key != "exit_seconds_per_clip"}
        print(dataset, name, "training", entry["train_cv"], "test", summary, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    upstream = args.upstream.resolve(strict=True)
    revision = subprocess.check_output(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != UPSTREAM_REVISION:
        raise ValueError(f"Unexpected MDFG revision: {revision}")
    with threadpool_limits(limits=1):
        result = {
            "revision": revision,
            "script_sha256": sha256(Path(__file__)),
            "datasets": {dataset: run_dataset(upstream, dataset, output.parent) for dataset in DATASETS},
        }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()

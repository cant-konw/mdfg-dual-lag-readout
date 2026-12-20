import argparse
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import scipy
import sklearn
from scipy.linalg import eigh
from scipy.stats import multivariate_normal
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits


UPSTREAM_REVISION = "cc9bcce6bbd6c8de490420afe0aae529800731ab"
DATASETS = ("reRLDD", "reDROZY")
SEEDS = (42, 43, 44, 45, 46)
WINDOWS = 59
FEATURES = 8


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class MatchingBank:
    def __init__(self, evidence):
        self.levels = evidence["base_levels"]
        self.means = np.asarray(evidence["base_means"], dtype=np.float64)
        covariances = np.asarray(evidence["base_covariances"], dtype=np.float64)
        self.scaler_mean = evidence["scaler_mean"]
        self.scaler_scale = evidence["scaler_scale"]
        self.reference_prefix = evidence["test_fs"]
        self.distributions = [
            multivariate_normal(mean=mean, cov=covariance)
            for mean, covariance in zip(self.means, covariances, strict=True)
        ]
        eigensystems = [eigh(covariance) for covariance in covariances]
        eigenvalues, eigenvectors = map(np.stack, zip(*eigensystems, strict=True))
        if (eigenvalues <= 0).any():
            raise ValueError("Expected positive definite covariances")
        self.whiteners = eigenvectors * np.sqrt(1 / eigenvalues)[:, None, :]
        self.log_norms = -0.5 * (
            FEATURES * np.log(2 * np.pi) + np.log(eigenvalues).sum(axis=1)
        )
        precision = self.whiteners @ self.whiteners.swapaxes(-1, -2)
        self.rows, self.columns = np.triu_indices(FEATURES)
        quadratic = -precision[:, self.rows, self.columns]
        quadratic[:, self.rows == self.columns] *= 0.5
        linear = np.einsum("kij,kj->ki", precision, self.means)
        offsets = self.log_norms - 0.5 * np.einsum("ki,ki->k", self.means, linear)
        self.coefficients = np.ascontiguousarray(
            np.column_stack((quadratic, linear, offsets)).T
        )
        self.engines = {
            "scipy_cached": self.scipy_cached,
            "centered_batch": self.centered_batch,
            "quadratic_batch": self.quadratic_batch,
        }

    def normalize(self, windows):
        normalized = np.array(windows, copy=True, order="C")
        normalized -= self.scaler_mean
        normalized /= self.scaler_scale
        return np.asarray(normalized, dtype=np.float64)

    def scipy_cached(self, windows):
        return np.column_stack([model.logpdf(windows) for model in self.distributions])

    def centered_batch(self, windows):
        centered = (windows[None, :, :] - self.means[:, None, :]) @ self.whiteners
        squared_distances = np.einsum("knd,knd->kn", centered, centered)
        return np.ascontiguousarray((self.log_norms[:, None] - 0.5 * squared_distances).T)

    def quadratic_batch(self, windows):
        features = np.empty((len(windows), self.coefficients.shape[0]), dtype=np.float64)
        features[:, :len(self.rows)] = windows[:, self.rows] * windows[:, self.columns]
        features[:, len(self.rows):-1] = windows
        features[:, -1] = 1
        return features @ self.coefficients

    def grades(self, scores):
        return self.levels[scores.argmax(axis=1)]


def load_release_split(upstream, dataset, split, expected_hashes):
    root = upstream / "wavelet_feature" / dataset
    paths = [root / f"{split}_{suffix}.npy" for suffix in ("data", "label")]
    for path in paths:
        if sha256(path) != expected_hashes[path.name]:
            raise ValueError(f"Release input does not match verified manifest: {path}")
    features, labels = [np.load(path, allow_pickle=False) for path in paths]
    labels = labels.reshape(-1)
    if features.shape != (len(labels), WINDOWS, FEATURES) or not np.isfinite(features).all():
        raise ValueError(f"Invalid feature shape or values: {paths[0]}")
    return features, labels


def fit_fixed_head(bank, features, labels):
    scores = bank.grades(bank.quadratic_batch(bank.normalize(features.reshape(-1, FEATURES))))
    head = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            early_stopping=True,
            max_iter=200,
            random_state=20261202,
        ),
    )
    head.fit(scores.reshape(-1, WINDOWS), labels)
    return head


def verify_outputs(bank, test, head):
    summary = {
        "windows": int(np.prod(test.shape[:2])),
        "reference_prefix_mismatches": 0,
        "reference_release_floor_changes": 0,
        "min_log_margin_to_other_grade": None,
        "near_tie_windows_at_1e-8": 0,
        "engines": {
            name: {
                "worst_abs_logpdf_error": 0.0,
                "grade_mismatches": 0,
                "release_floor_grade_mismatches": 0,
                "fixed_head_prediction_mismatches": 0,
            }
            for name in ("centered_batch", "quadratic_batch")
        },
    }
    for start in range(0, len(test), 16):
        clips = test[start:start + 16]
        samples = bank.normalize(clips.reshape(-1, FEATURES))
        reference = bank.scipy_cached(samples)
        reference_grades = bank.grades(reference)
        reference_clips = reference_grades.reshape(-1, WINDOWS)
        reference_predictions = head.predict(reference_clips)
        saved = bank.reference_prefix[start:start + len(clips)]
        summary["reference_prefix_mismatches"] += int(
            np.count_nonzero(reference_clips[:, :saved.shape[1]] != saved)
        )

        release_grades = bank.grades(np.log(np.exp(reference) + 1e-10))
        summary["reference_release_floor_changes"] += int(
            np.count_nonzero(release_grades != reference_grades)
        )
        other_grades = bank.levels[None, :] != reference_grades[:, None]
        margins = reference.max(axis=1) - np.where(other_grades, reference, -np.inf).max(axis=1)
        summary["near_tie_windows_at_1e-8"] += int(np.count_nonzero(margins <= 1e-8))
        previous_margin = summary["min_log_margin_to_other_grade"]
        margin = float(margins.min())
        summary["min_log_margin_to_other_grade"] = (
            margin if previous_margin is None else min(previous_margin, margin)
        )

        for name, counts in summary["engines"].items():
            scores = bank.engines[name](samples)
            if not np.allclose(scores, reference, atol=1e-9, rtol=1e-12):
                raise ValueError(f"Log densities outside tolerance: {name}")
            grades = bank.grades(scores)
            counts["worst_abs_logpdf_error"] = max(
                counts["worst_abs_logpdf_error"], float(np.abs(scores - reference).max())
            )
            counts["grade_mismatches"] += int(np.count_nonzero(grades != reference_grades))
            counts["release_floor_grade_mismatches"] += int(
                np.count_nonzero(bank.grades(np.log(np.exp(scores) + 1e-10)) != release_grades)
            )
            counts["fixed_head_prediction_mismatches"] += int(
                np.count_nonzero(head.predict(grades.reshape(-1, WINDOWS)) != reference_predictions)
            )
    if summary["reference_prefix_mismatches"]:
        raise ValueError("Cached reference differed from the archived test grades")
    return summary


def timed_calls(methods, inputs, repeats, seed):
    rng = np.random.default_rng(seed)
    names = tuple(methods)
    for index in rng.integers(len(inputs), size=32):
        for method in methods.values():
            method(inputs[index])
    times = {name: [] for name in names}
    for index in rng.integers(len(inputs), size=repeats):
        sample = inputs[index]
        for name in rng.permutation(names):
            method = methods[name]
            before = perf_counter_ns()
            method(sample)
            times[name].append(perf_counter_ns() - before)
    return times


def one_trial(bank, test, head, repeats, seed):
    normalized = bank.normalize(test)
    windows = normalized.reshape(-1, 1, FEATURES)
    score_methods = {
        name: (
            lambda samples, engine=engine: bank.grades(engine(samples))
        )
        for name, engine in bank.engines.items()
    }

    def clip_output(samples, engine):
        grades = bank.grades(engine(bank.normalize(samples)))
        return head.predict(grades[None, :])

    full_methods = {
        name: (lambda samples, engine=engine: clip_output(samples, engine))
        for name, engine in bank.engines.items()
    }
    return {
        "base_count": len(bank.levels),
        "quadratic_cache_bytes": bank.coefficients.nbytes,
        "agreement": verify_outputs(bank, test, head),
        "latency_ns": {
            "one_window_matching": timed_calls(score_methods, windows, repeats, seed),
            "59_window_matching": timed_calls(score_methods, normalized, repeats, seed),
            "59_window_features_to_prediction": timed_calls(full_methods, test, repeats, seed),
        },
    }


def summarize(trials):
    return {
        task: {
            name: dict(zip(
                ("p50_ms", "p95_ms"),
                (np.percentile(
                    [sample for trial in trials for sample in trial["latency_ns"][task][name]],
                    (50, 95),
                ) / 1_000_000).tolist(),
                strict=True,
            ))
            for name in trials[0]["latency_ns"][task]
        }
        for task in trials[0]["latency_ns"]
    }


def run_dataset(upstream, caches, dataset, repeats):
    directory = caches / dataset
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    hashes = manifest["input_sha256"]
    train, labels = load_release_split(upstream, dataset, "train", hashes)
    test, _ = load_release_split(upstream, dataset, "test", hashes)
    trials = []
    head = None
    for seed in SEEDS:
        path = directory / f"seed_{seed}" / "evidence.npz"
        with np.load(path, allow_pickle=False) as evidence:
            bank = MatchingBank(evidence)
        if head is None:
            head = fit_fixed_head(bank, train, labels)
        trial = one_trial(bank, test, head, repeats, seed)
        trial.update(seed=seed, cache_sha256=sha256(path))
        trials.append(trial)
    timing = summarize(trials)
    print(f"{dataset} ({len(test)} test clips) {json.dumps(timing)}", flush=True)
    return {"test_clips": len(test), "input_sha256": hashes, "summary": timing, "trials": trials}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--caches", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=320)
    args = parser.parse_args()
    if args.output.exists() or args.repeats < 1:
        raise ValueError("Use a fresh result path and a positive repetition count")
    revision = subprocess.check_output(
        ["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != UPSTREAM_REVISION:
        raise ValueError(f"Unexpected upstream revision: {revision}")
    available_cpus = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {min(available_cpus)})
    with threadpool_limits(limits=1):
        result = {
            "upstream_revision": revision,
            "script_sha256": sha256(Path(__file__)),
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "threadpools": threadpool_info(),
            "repeats_per_bank_per_task": args.repeats,
            "datasets": {
                dataset: run_dataset(args.upstream, args.caches, dataset, args.repeats)
                for dataset in DATASETS
            },
        }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, allow_nan=False, separators=(",", ":"))
        output.write("\n")


if __name__ == "__main__":
    main()

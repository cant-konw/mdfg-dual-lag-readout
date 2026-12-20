import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from itertools import combinations, permutations, product
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score


RUN = Path(__file__).resolve().parent
ARCHIVE = RUN / "inputs" / "archives"
ARCHIVE_MANIFEST = RUN / "inputs" / "archive_manifest.json"
PROTOCOL = RUN / "inputs" / "protocol.json"
FILES = RUN / "inputs" / "release_files.json"
FOLD_FILES = {
    "dev": RUN / "inputs" / "dev_folds.json",
    "release": RUN / "inputs" / "release_folds.json",
}
VENDOR = RUN / "MDFG"
LAGS = (1, 2, 3, 4, 6, 8)
DEFAULT_LAGS = (1, 4)
LEVELS = np.array([0., .1, .3, .5, .7, .9, 1.])
EYE = np.eye(len(LEVELS))
THRESHOLDS = np.arange(10, 91) / 100
SCALE_GRID = (.001, .005, .01, .02, .05, .1)
C_GRID = (.01, .1, .3, 1., 3., 10.)
WEIGHTS = tuple(value / 10 for value in range(11))
SHUFFLE_SEEDS = tuple(range(2026120801, 2026120811))
BOOTSTRAP_SEED = 20261208
BOOTSTRAP_REPS = 5000
CORE = ("ce", "occupancy", "global_1_4", "fixed_1_4", "centered_1_4")
METRICS = ("weighted_f1", "ba", "alert_recall", "fatigue_recall", "auroc", "ap", "brier")
ARCHIVED_CASES = {
    "ce": "ce", "occupancy": "ce_occupancy", "global_1_4": "ce_transition", "fixed_4": "ce_long",
}


@dataclass(frozen=True)
class Case:
    feature: str | None
    group: str
    floor: float = .02
    c_value: float = 1.
    side_weight: float = .5


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_hash(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"Hash mismatch for {path}: {actual}")
    return actual


def checked_examples(registry, dataset, split, expected_rows):
    tracks = []
    for suffix in ("", "_label"):
        key = f"fine_grained_feature/{dataset}/{split}{suffix}.npy"
        path = VENDOR / key
        check_hash(path, registry[key]["sha256"])
        tracks.append(np.load(path, allow_pickle=False))
    values, labels = tracks
    values = values.reshape(-1, 59)
    labels = labels.reshape(-1)
    if len(values) != expected_rows or len(labels) != expected_rows or set(labels) != {0, 2}:
        raise ValueError(f"Unexpected inputs in {dataset}/{split}")
    distances = np.abs(values[..., None] - LEVELS)
    if not np.isfinite(values).all() or distances.min(axis=-1).max() > 1e-6:
        raise ValueError(f"Unexpected MDFG level in {dataset}/{split}")
    return distances.argmin(axis=-1), labels == 2


def fold_indices(protocol, dataset, partition):
    path = FOLD_FILES[partition]
    check_hash(path, protocol["archives"][partition]["registry_sha256"])
    folds = read_json(path)["datasets"][dataset]["folds"]
    result = {name: tuple(np.asarray(fold[key], dtype=int) for key in ("fit_rows", "held_rows"))
              for name, fold in folds.items()}
    sizes = protocol["datasets"][dataset]
    total = sizes["train"] + (sizes["official_prefix"] if partition == "release" else 0)
    for training, held in result.values():
        np.testing.assert_array_equal(np.sort(np.r_[training, held]), np.arange(total))
    held = np.concatenate([part[1] for part in result.values()])
    if partition == "dev":
        np.testing.assert_array_equal(sorted(held), np.arange(sizes["train"]))
        if len(result) != 3:
            raise ValueError("Expected three published development folds")
    elif len(result) == 1:
        np.testing.assert_array_equal(sorted(held), np.arange(sizes["train"], total))
        return {name: (training, np.arange(sizes["full_test"])) for name, (training, _) in result.items()}
    else:
        raise ValueError("Expected one release fit")
    return result


def archived_predictions(protocol, dataset, partition, labels, folds):
    path = ARCHIVE / partition / dataset / "frozen_logits.npz"
    receipt = read_json(ARCHIVE_MANIFEST)[partition][dataset]
    check_hash(path, receipt["bundled_sha256"])
    fold_ids = np.zeros(len(labels), dtype=np.int8)
    for fold_number, (_, held) in enumerate(folds.values(), 1):
        fold_ids[held] = fold_number
    with np.load(path, allow_pickle=False) as archive:
        for key, value in {"seeds": protocol["seeds"], "epochs": protocol["score_epochs"],
                           "row_ids": np.arange(len(labels)), "fold_ids": fold_ids}.items():
            np.testing.assert_array_equal(archive[key], value)
        probabilities = {name: expit(archive[key]) for name, key in ARCHIVED_CASES.items()}
    for values in probabilities.values():
        if values.shape != (len(protocol["seeds"]), len(protocol["score_epochs"]), len(labels)) or not np.isfinite(values).all():
            raise ValueError(f"Unexpected stream shape or values at {parent}")
    return probabilities, fold_ids, receipt


def pair_frequency(indicators, lag):
    length = indicators.shape[1]
    return (indicators[:, :-lag].transpose(0, 2, 1) @ indicators[:, lag:]) / (length - lag)


def distinct_pair_probability(counts, length):
    return counts[..., :, None] * (counts[..., None, :] - EYE) / (length * (length - 1))


def fixed_endpoint_expectation(indicators, lag):
    length = indicators.shape[1]
    first = indicators[:, :lag].sum(axis=1)
    last = indicators[:, -lag:].sum(axis=1)
    middle = indicators[:, lag:-lag].sum(axis=1)
    middle_size = length - 2 * lag
    if length < 3 * lag or middle_size < 2:
        raise ValueError(f"Unsupported lag {lag} for {length} windows")
    middle_marginal = middle / middle_size
    return ((length - 3 * lag) * distinct_pair_probability(middle, middle_size)
            + first[..., None] * middle_marginal[:, None, :]
            + middle_marginal[..., None] * last[:, None, :]) / (length - lag)


def verify_boundary_expectation():
    example = np.array([0, 1, 2, 0, 2, 1, 0])
    for lag in (1, 2):
        sequences = np.asarray([np.r_[example[:lag], middle, example[-lag:]]
                                for middle in permutations(example[lag:-lag])])
        actual_average = pair_frequency(EYE[sequences], lag).mean(axis=0)
        np.testing.assert_allclose(fixed_endpoint_expectation(EYE[example[None, :]], lag)[0],
                                   actual_average, atol=1e-14, rtol=0)


def feature_name(mode, lags):
    return mode + "_" + "_".join(map(str, lags))


def shuffle_name(lag, seed):
    return f"shuffle_{lag}_{seed}"


def flatten(tables):
    return tables.reshape(len(tables), -1)


def make_features(symbols, partition_id, matched_shuffles):
    indicators = EYE[symbols]
    length = symbols.shape[1]
    counts = indicators.sum(axis=1)
    occupancy = counts / length
    expected = distinct_pair_probability(counts, length)
    global_tables, fixed_tables, centered, margins, audit = {}, {}, {}, {}, {}
    for lag in LAGS:
        observed = pair_frequency(indicators, lag)
        endpoint_expected = fixed_endpoint_expectation(indicators, lag)
        original = observed - expected
        fixed = observed - endpoint_expected
        rows, columns = original.sum(axis=2), original.sum(axis=1)
        np.testing.assert_allclose(original.sum(axis=(1, 2)), 0, atol=1e-12, rtol=0)
        np.testing.assert_allclose(rows, indicators[:, :-lag].mean(axis=1) - occupancy, atol=1e-12, rtol=0)
        np.testing.assert_allclose(columns, indicators[:, lag:].mean(axis=1) - occupancy, atol=1e-12, rtol=0)
        projection = original - rows[..., None] / len(LEVELS) - columns[:, None, :] / len(LEVELS)
        corrected_errors = [float(np.max(np.abs(table.sum(axis=axis)))) for axis in (1, 2) for table in (fixed, projection)]
        if max(corrected_errors) > 1e-12:
            raise ValueError(f"Nonzero marginal after endpoint correction at lag {lag}")
        per_clip = np.maximum(np.abs(rows).max(axis=1), np.abs(columns).max(axis=1))
        if per_clip.max() > lag / length + 1e-12:
            raise ValueError(f"Unexpected marginal magnitude at lag {lag}")
        audit[str(lag)] = {"clips": len(symbols), "nonzero_row": int((np.abs(rows).max(axis=1) > 1e-12).sum()),
                           "nonzero_column": int((np.abs(columns).max(axis=1) > 1e-12).sum()),
                           "any_nonzero": int((per_clip > 1e-12).sum()), "mean_max_abs": float(per_clip.mean()),
                           "max_abs": float(per_clip.max()), "fixed_max_abs": corrected_errors[0::2],
                           "projected_max_abs": corrected_errors[1::2], "bound": lag / length}
        global_tables[lag], fixed_tables[lag], centered[lag] = map(flatten, (original, fixed, projection))
        margins[lag] = np.column_stack((rows, columns))
    features = {"occupancy": occupancy,
                "margin_only": np.column_stack([occupancy, *(margins[lag] for lag in DEFAULT_LAGS)]),
                "centered_1_4": np.column_stack([occupancy, *(centered[lag] for lag in DEFAULT_LAGS)])}
    for mode, tables in (("global", global_tables), ("fixed", fixed_tables)):
        for size in (1, 2):
            for lags in combinations(LAGS, size):
                features[feature_name(mode, lags)] = np.column_stack([occupancy, *(tables[lag] for lag in lags)])
    if matched_shuffles:
        for lag, seed in product(DEFAULT_LAGS, SHUFFLE_SEEDS):
            permuted = symbols.copy()
            for row, interior in enumerate(symbols[:, lag:-lag]):
                permuted[row, lag:-lag] = np.random.default_rng([seed, partition_id, row]).permutation(interior)
            np.testing.assert_array_equal(np.sort(symbols, axis=1), np.sort(permuted, axis=1))
            residual = pair_frequency(EYE[permuted], lag) - fixed_endpoint_expectation(indicators, lag)
            for axis in (1, 2):
                np.testing.assert_allclose(residual.sum(axis=axis), 0, atol=1e-12, rtol=0)
            tables = [flatten(residual) if offset == lag else fixed_tables[offset] for offset in DEFAULT_LAGS]
            features[shuffle_name(lag, seed)] = np.column_stack([occupancy, *tables])
    return features, audit


def configurations(primary):
    cases = {"ce": Case(None, "baseline", side_weight=0.), "occupancy": Case("occupancy", "baseline"),
             "margin_only": Case("margin_only", "boundary"), "centered_1_4": Case("centered_1_4", "boundary")}
    for mode in ("global", "fixed"):
        for size in (1, 2):
            for lags in combinations(LAGS, size):
                name = feature_name(mode, lags)
                cases[name] = Case(name, "lag")
    if primary:
        for lag, seed in product(DEFAULT_LAGS, SHUFFLE_SEEDS):
            name = shuffle_name(lag, seed)
            cases[name] = Case(name, "matched_shuffle")
        for feature in ("global_1_4", "fixed_1_4"):
            for value in SCALE_GRID:
                cases[f"{feature}/floor/{value:g}"] = Case(feature, "floor", floor=value)
            for value in C_GRID:
                cases[f"{feature}/c/{value:g}"] = Case(feature, "c", c_value=value)
            for value in WEIGHTS:
                cases[f"{feature}/weight/{value:g}"] = Case(feature, "weight", side_weight=value)
        for floor, c_value, weight in product((.01, .02, .05), (.1, 1., 10.), (.25, .5, .75)):
            cases[f"global_1_4/joint/{floor:g}/{c_value:g}/{weight:g}"] = Case(
                "global_1_4", "joint", floor, c_value, weight)
    return cases


def fit_features(train_features, labels, folds, cases, transition):
    bank = {}
    for case in cases.values():
        if case.feature is None:
            continue
        key = (case.feature, case.floor, case.c_value)
        if key in bank:
            continue
        fits = []
        for fit_rows, _ in folds.values():
            training = train_features[case.feature][fit_rows]
            center, sd = training.mean(axis=0), training.std(axis=0)
            scale = np.maximum(sd, case.floor)
            estimator = LogisticRegression(solver="lbfgs", C=case.c_value, tol=transition["logistic_tol"],
                                           max_iter=transition["logistic_max_iter"])
            estimator.fit((training - center) / scale, labels[fit_rows])
            if estimator.n_iter_.max() >= estimator.max_iter or estimator.classes_.tolist() != [False, True]:
                raise ValueError(f"Logistic fit failed for {key}")
            fits.append((center, scale, estimator.coef_[0], estimator.intercept_[0], int((sd < case.floor).sum())))
        bank[key] = fits
    return bank


def evaluate_features(bank, features, folds, cases, base):
    side_scores, floor_hits = {}, {}
    for key, fits in bank.items():
        values = features[key[0]]
        output = np.full(len(values), np.nan)
        for (_, held), (center, scale, coef, bias, _) in zip(folds.values(), fits, strict=True):
            output[held] = expit(((values[held] - center) / scale) @ coef + bias)
        if not np.isfinite(output).all():
            raise ValueError(f"Missing side probability for {key}")
        side_scores[key] = output
        floor_hits[str(key)] = [item[-1] for item in fits]
    predictions = {}
    for name, case in cases.items():
        key = (case.feature, case.floor, case.c_value)
        predictions[name] = base if case.feature is None else (
            (1 - case.side_weight) * base + case.side_weight * side_scores[key])
    return predictions, floor_hits


def classification(labels, decisions):
    alert, fatigue = (~labels).sum(axis=-1), labels.sum(axis=-1)
    tn = (~decisions & ~labels).sum(axis=-1)
    tp = (decisions & labels).sum(axis=-1)
    count = alert + fatigue
    weighted_f1 = (alert * (2 * tn / (count + tn - tp)) + fatigue * (2 * tp / (count + tp - tn))) / count
    alert_recall, fatigue_recall = tn / alert, tp / fatigue
    return np.stack((weighted_f1, (alert_recall + fatigue_recall) / 2, alert_recall, fatigue_recall), axis=-1)


def threshold_curve(labels, scores):
    decisions = scores[..., None, :] > THRESHOLDS[:, None]
    return classification(labels, decisions).mean(axis=(0, 1))


def seed_metrics(labels, scores, fold_ids, threshold=.5):
    hard = classification(labels, scores > threshold)
    fold_masks = [fold_ids == fold for fold in np.unique(fold_ids)]
    weights = [int(mask.sum()) for mask in fold_masks]
    ranks = np.array([np.average([(roc_auc_score(labels[mask], values[mask]),
                                   average_precision_score(labels[mask], values[mask])) for mask in fold_masks],
                                 weights=weights, axis=0) for values in scores.reshape(-1, len(labels))])
    brier = ((scores - labels) ** 2).mean(axis=-1)
    ranks = ranks.reshape(*hard.shape[:2], 2)
    return np.concatenate((hard, ranks, brier[..., None]), axis=-1).mean(axis=1)


def summarize(seeds, matrix):
    return {"mean": dict(zip(METRICS, matrix.mean(axis=0).tolist(), strict=True)),
            "sd": dict(zip(METRICS, matrix.std(axis=0, ddof=1).tolist(), strict=True)),
            "by_seed": {str(seed): dict(zip(METRICS, row.tolist(), strict=True))
                        for seed, row in zip(seeds, matrix, strict=True)}}


def verify_archive(predictions, archived, labels, fold_ids):
    parity = {}
    for name, expected in archived.items():
        actual = predictions[name]
        differences = int(np.count_nonzero((actual > .5) != (expected > .5)))
        max_error = float(np.max(np.abs(actual - expected)))
        actual_metrics = seed_metrics(labels, actual, fold_ids).mean(axis=0)
        original_metrics = seed_metrics(labels, expected, fold_ids).mean(axis=0)
        np.testing.assert_allclose(actual_metrics[[0, 1, 4]],
                                   original_metrics[[0, 1, 4]],
                                   atol=1e-8, rtol=0, err_msg=name)
        if differences or max_error > 3e-5:
            raise ValueError(f"Parity failed for {name}: {differences} changed decisions; max score difference {max_error}")
        parity[name] = {"decisions": actual.size, "different_decisions": differences, "max_score_error": max_error}
    return parity


def development_choices(curves, scores, cases):
    choices = {}
    for name, curve in curves.items():
        choices[name] = {}
        for index, objective in enumerate(("weighted_f1", "ba")):
            candidates = np.flatnonzero(np.isclose(curve[:, index], curve[:, index].max(), rtol=0, atol=1e-12))
            best = min(candidates, key=lambda slot: (round(abs(THRESHOLDS[slot] - .5), 2), THRESHOLDS[slot]))
            choices[name][objective] = float(THRESHOLDS[best])
        for target in (.5, .7):
            candidates = np.flatnonzero(curve[:, 2] >= target)
            choices[name][f"alert_recall_ge_{target:g}"] = float(THRESHOLDS[candidates[0]]) if len(candidates) else None
    ablations = {}
    for mode in ("global", "fixed"):
        for size in (1, 2):
            candidates = [feature_name(mode, lags) for lags in combinations(LAGS, size)]
            ablations[f"{mode}_{size}_lag"] = max(candidates, key=lambda name: scores[name]["mean"]["weighted_f1"])
    groups = ("floor", "c", "weight", "joint")
    sensitivity = {}
    for name in ("global_1_4", "fixed_1_4"):
        for group in groups:
            candidates = [tag for tag, case in cases.items() if case.feature == name and case.group == group]
            if candidates:
                sensitivity[f"{name}/{group}"] = max(candidates, key=lambda tag: scores[tag]["mean"]["weighted_f1"])
    return {"thresholds": choices, "ablations": ablations, "sensitivity": sensitivity}


def bootstrap_metrics(scores, labels, draws, threshold):
    alert, fatigue = int((~labels).sum()), int(labels.sum())
    blocks = []
    for start in range(0, len(draws), 200):
        rows = draws[start:start + 200]
        resampled = scores[..., rows]
        classified = classification(labels[rows], resampled > threshold)[..., :2].mean(axis=(0, 1))
        ranked = rankdata(resampled, axis=-1)
        auc = (ranked[..., alert:].sum(axis=-1) - fatigue * (fatigue + 1) / 2) / (alert * fatigue)
        blocks.append(np.column_stack((classified, auc.mean(axis=(0, 1)))))
    return np.concatenate(blocks)


def paired_intervals(labels, predictions, choices, primary):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    strata = [np.flatnonzero(labels == state) for state in (False, True)]
    draws = np.column_stack([rng.choice(rows, (BOOTSTRAP_REPS, len(rows))) for rows in strata])
    comparisons = [("global_1_4", "ce"), ("global_1_4", "occupancy"), ("fixed_1_4", "global_1_4"),
                   ("fixed_1_4", "occupancy"), ("centered_1_4", "global_1_4"), ("margin_only", "occupancy")]
    if primary:
        comparisons.extend((mode, choices["ablations"][selection]) for mode, selection in
                           (("global_1_4", "global_1_lag"), ("fixed_1_4", "fixed_1_lag")))
    contrast_specs = [(left, right, .5, .5) for left, right in dict.fromkeys(comparisons)]
    if primary:
        thresholds = choices["thresholds"]
        for left in ("global_1_4", "fixed_1_4"):
            contrast_specs.append((left, "occupancy", thresholds[left]["weighted_f1"], thresholds["occupancy"]["weighted_f1"]))
    cache = {}
    output = []
    for left, right, left_threshold, right_threshold in contrast_specs:
        for name, threshold in ((left, left_threshold), (right, right_threshold)):
            if (name, threshold) not in cache:
                distribution = bootstrap_metrics(predictions[name], labels, draws, threshold)
                point = seed_metrics(labels, predictions[name], np.ones(len(labels)), threshold).mean(axis=0)[[0, 1, 4]]
                cache[name, threshold] = (distribution, point)
        relative = cache[left, left_threshold][0] - cache[right, right_threshold][0]
        point = cache[left, left_threshold][1] - cache[right, right_threshold][1]
        interval = np.quantile(relative, [.025, .975], axis=0)
        output.append({"candidate": left, "control": right, "thresholds": [left_threshold, right_threshold],
                       "delta": dict(zip(("weighted_f1", "ba", "auroc"), point.tolist(), strict=True)),
                       "ci95": dict(zip(("weighted_f1", "ba", "auroc"), interval.T.tolist(), strict=True))})
    return output


def threshold_operating_points(labels, predictions, fold_ids, choices, seeds):
    return {name: {objective: {"threshold": threshold,
                              "metrics": summarize(seeds, seed_metrics(labels, predictions[name], fold_ids, threshold))}
                   for objective, threshold in {"fixed": .5, **selection}.items() if threshold is not None}
            for name, selection in choices["thresholds"].items()}


def save_curves(path, predictions, labels_by_partition):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("partition", "readout", "threshold", *METRICS[:4]))
        for partition, probabilities in predictions.items():
            for name in CORE:
                metrics = threshold_curve(labels_by_partition[partition], probabilities[name])
                writer.writerows((partition, name, threshold, *row) for threshold, row in zip(THRESHOLDS, metrics, strict=True))


def save_comparisons(path, cases, summaries):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("partition", "condition", "group", "feature", "scale_floor", "C", "side_weight",
                         *METRICS, *(name + "_seed_sd" for name in METRICS), "f1_delta_vs_occupancy"))
        for partition, records in summaries.items():
            control = records["occupancy"]["mean"]["weighted_f1"]
            for name, case in cases.items():
                values = records[name]
                writer.writerow((partition, name, case.group, case.feature, case.floor, case.c_value, case.side_weight,
                                 *(values["mean"][metric] for metric in METRICS),
                                 *(values["sd"][metric] for metric in METRICS), values["mean"]["weighted_f1"] - control))


def run_dataset(protocol, registry, dataset, output, smoke):
    primary = dataset == "reDROZY"
    sizes, seeds, transition = protocol["datasets"][dataset], protocol["seeds"], protocol["transition"]
    cases = configurations(primary)
    dev_folds = fold_indices(protocol, dataset, "dev")
    train, train_labels = checked_examples(registry, dataset, "train", sizes["train"])
    dev_features, dev_boundary = make_features(train, 0, primary and not smoke)
    if smoke:
        cases = {name: cases[name] for name in ARCHIVED_CASES}
    archived, dev_ids, dev_receipt = archived_predictions(protocol, dataset, "dev", train_labels, dev_folds)
    dev_bank = fit_features(dev_features, train_labels, dev_folds, cases, transition)
    dev, dev_hits = evaluate_features(dev_bank, dev_features, dev_folds, cases, archived["ce"])
    dev_parity = verify_archive(dev, archived, train_labels, dev_ids)
    print(f"{dataset} dev: verified {len(dev_parity)} archived streams and {len(train)} labels", flush=True)
    if smoke:
        return
    dev_results = {name: summarize(seeds, seed_metrics(train_labels, score, dev_ids)) for name, score in dev.items()}
    dev_curves = {name: threshold_curve(train_labels, dev[name]) for name in CORE}
    choices = development_choices(dev_curves, dev_results, cases)
    release_folds = fold_indices(protocol, dataset, "release")
    release_bank = fit_features(dev_features, train_labels, release_folds, cases, transition)
    write_json(output / f"{dataset}_dev_choices.json", choices)
    print(f"{dataset}: sealed development choices and {len(release_bank)} training-only head fits", flush=True)

    held, held_labels = checked_examples(registry, dataset, "test", sizes["full_test"])
    held_features, held_boundary = make_features(held, 1, primary)
    archived, release_ids, release_receipt = archived_predictions(protocol, dataset, "release", held_labels, release_folds)
    release, release_hits = evaluate_features(release_bank, held_features, release_folds, cases, archived["ce"])
    release_parity = verify_archive(release, archived, held_labels, release_ids)
    release_results = {name: summarize(seeds, seed_metrics(held_labels, score, release_ids)) for name, score in release.items()}
    summaries = {"dev": dev_results, "release": release_results}
    predictions = {"dev": dev, "release": release}
    labels_by_partition = {"dev": train_labels, "release": held_labels}
    result = {"dataset": dataset,
              "class_counts_alert_fatigue": {part: np.bincount(labels.astype(int), minlength=2).tolist()
                                            for part, labels in labels_by_partition.items()},
              "parity": {"dev": dev_parity, "release": release_parity},
              "archive_sha256": {"dev": dev_receipt["prediction_file_sha256"],
                                 "release": release_receipt["prediction_file_sha256"]},
              "feature_dimensions": {case.feature: dev_features[case.feature].shape[1]
                                     for case in cases.values() if case.feature is not None},
              "boundary": {"dev": dev_boundary, "release": held_boundary},
              "floor_hits": {"dev": dev_hits, "release_train": release_hits}, "cases": summaries,
              "dev_choices": choices,
              "operating_points": {"dev": threshold_operating_points(train_labels, dev, dev_ids, choices, seeds),
                                   "release": threshold_operating_points(held_labels, release, release_ids, choices, seeds)},
              "bootstrap_release": paired_intervals(held_labels, release, choices, primary)}
    write_json(output / f"{dataset}_results.json", result)
    save_comparisons(output / f"{dataset}_comparison.csv", cases, summaries)
    save_curves(output / f"{dataset}_thresholds.csv", predictions, labels_by_partition)
    np.savez_compressed(output / f"{dataset}_predictions.npz", seeds=seeds, epochs=protocol["score_epochs"],
                        dev_labels=train_labels, release_labels=held_labels, dev_fold_ids=dev_ids,
                        **{f"{partition}/{name}": score for partition, records in predictions.items()
                           for name, score in records.items()})
    print(f"{dataset} release: verified {len(release_parity)} streams; scored {len(cases)} settings on {len(held)} clips", flush=True)


def main():
    global VENDOR
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--mdfg-root", type=Path, default=VENDOR)
    parser.add_argument("--output", type=Path, default=RUN / "reproduced" / "main")
    args = parser.parse_args()
    VENDOR = args.mdfg_root.resolve(strict=True)
    check_hash(PROTOCOL, "ff6347ed1a63606f7cc84f257775cac00dfcecf9280d2303a495ba45b04c502a")
    protocol = read_json(PROTOCOL)
    check_hash(FILES, protocol["release_files_sha256"])
    registry = read_json(FILES)["files"]
    transition = protocol["transition"]
    if (transition["lags"], transition["scale_minimum"], transition["logistic_C"], transition["fusion_weight"]) != ([1, 4], .02, 1., .5):
        raise ValueError("Unexpected archived default settings")
    verify_boundary_expectation()
    print(f"CPU | Python {sys.version.split()[0]} | numpy {np.__version__} | scipy {scipy.__version__} | sklearn {sklearn.__version__}", flush=True)
    if args.smoke:
        run_dataset(protocol, registry, "reDROZY", args.output, smoke=True)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "run.json", {"script_sha256": digest(Path(__file__)), "protocol_sha256": digest(PROTOCOL),
                                             "registry_sha256": digest(FILES), "bootstrap_seed": BOOTSTRAP_SEED,
                                             "bootstrap_reps": BOOTSTRAP_REPS, "shuffle_seeds": SHUFFLE_SEEDS,
                                             "seeds": protocol["seeds"], "epochs": protocol["score_epochs"],
                                             "thresholds": THRESHOLDS.tolist(), "python": sys.version,
                                             "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__})
        for dataset in ("reDROZY", "reRLDD"):
            run_dataset(protocol, registry, dataset, args.output, smoke=False)


if __name__ == "__main__":
    main()

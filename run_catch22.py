import argparse
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np


RUN = Path(__file__).resolve().parent
import run_experiments as review


DATASET = "reDROZY"
FEATURES = ("CO_trev_1_num", "CO_HistogramAMI_even_2_5")
NAME = "catch22_frozen_ce"
CASE = review.Case("catch22_pair", "baseline")
REFERENCE = RUN / "reproduced" / "main" / "reDROZY_predictions.npz"
CONTROLS = ("ce", "occupancy", "fixed_1_4")
THRESHOLD = 0.50


def extract(scores):
    import pycatch22

    if version("pycatch22") != "0.4.5":
        raise RuntimeError("Use pycatch22==0.4.5")
    features = np.zeros((len(scores), 2), dtype=np.float64)
    for index, row in enumerate(np.asarray(scores, dtype=np.float64)):
        if np.ptp(row) == 0:
            continue
        values = row.tolist()
        features[index, 0] = pycatch22.CO_trev_1_num(values)
        features[index, 1] = pycatch22.CO_HistogramAMI_even_2_5(values)
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite catch22 feature")
    return features


def examples(registry, split, count):
    _, labels = review.checked_examples(registry, DATASET, split, count)
    path = review.VENDOR / f"fine_grained_feature/{DATASET}/{split}.npy"
    scores = np.load(path, allow_pickle=False).reshape(count, 59)
    return {CASE.feature: extract(scores)}, labels


def describe_fits(bank, folds):
    (fits,) = bank.values()
    return {
        fold: {"training_clips": len(training), "mean": center.tolist(), "scale": scale.tolist(),
               "coefficient": coef.tolist(), "intercept": float(bias), "floor_hits": hits}
        for (fold, (training, _)), (center, scale, coef, bias, hits)
        in zip(folds.items(), fits, strict=True)
    }


def score(protocol, partition, examples, labels, folds, bank, reference):
    archived, fold_ids, receipt = review.archived_predictions(protocol, DATASET, partition, labels, folds)
    np.testing.assert_array_equal(archived["ce"], reference[f"{partition}/ce"])
    np.testing.assert_array_equal(labels, reference[f"{partition}_labels"])
    if partition == "dev":
        np.testing.assert_array_equal(fold_ids, reference["dev_fold_ids"])
    predictions, _ = review.evaluate_features(bank, examples, folds, {NAME: CASE}, archived["ce"])
    predictions.update({name: reference[f"{partition}/{name}"] for name in CONTROLS})
    metrics = {
        name: review.summarize(protocol["seeds"], review.seed_metrics(labels, values, fold_ids, THRESHOLD))
        for name, values in predictions.items()
    }
    return predictions, metrics, fold_ids, receipt["prediction_file_sha256"]


def paired_release(labels, predictions, metrics):
    rng = np.random.default_rng(review.BOOTSTRAP_SEED)
    strata = [np.flatnonzero(labels == state) for state in (False, True)]
    draws = np.column_stack([rng.choice(rows, (review.BOOTSTRAP_REPS, len(rows))) for rows in strata])
    distributions = {name: review.bootstrap_metrics(values, labels, draws, THRESHOLD)
                     for name, values in predictions.items()}
    contrasts = ((NAME, "ce"), ("fixed_1_4", NAME))
    keys = ("weighted_f1", "ba", "auroc")
    return {
        f"{left}_minus_{right}": {
            "delta": {key: metrics[left]["mean"][key] - metrics[right]["mean"][key] for key in keys},
            "ci95": dict(zip(keys, np.quantile(distributions[left] - distributions[right], [.025, .975], axis=0)
                            .T.tolist(), strict=True)),
        }
        for left, right in contrasts
    }


def main():
    parser = argparse.ArgumentParser(description="Score a catch22 side readout using unchanged Table I CE predictions.")
    parser.add_argument("--mdfg-root", type=Path, default=review.VENDOR)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output", type=Path, default=RUN / "reproduced" / "catch22")
    args = parser.parse_args()
    review.VENDOR = args.mdfg_root.resolve(strict=True)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)

    protocol = review.read_json(review.PROTOCOL)
    registry = review.read_json(review.FILES)["files"]
    sizes = protocol["datasets"][DATASET]
    folds = {part: review.fold_indices(protocol, DATASET, part) for part in ("dev", "release")}
    training, train_labels = examples(registry, "train", sizes["train"])
    banks = {part: review.fit_features(training, train_labels, indices, {NAME: CASE}, protocol["transition"])
             for part, indices in folds.items()}
    review.write_json(output / "training.json", {
        "dataset": DATASET, "features_in_order": FEATURES, "pycatch22_version": version("pycatch22"),
        "numpy_version": np.__version__, "sklearn_version": review.sklearn.__version__,
        "side_readout": asdict(CASE), "threshold": THRESHOLD, "positive_rule": "probability > threshold",
        "logistic_solver": "lbfgs", "logistic_tol": protocol["transition"]["logistic_tol"],
        "logistic_max_iter": protocol["transition"]["logistic_max_iter"],
        "protocol_sha256": review.digest(review.PROTOCOL), "seeds": protocol["seeds"],
        "epochs": protocol["score_epochs"], "fit": {part: describe_fits(banks[part], indices)
                                                   for part, indices in folds.items()},
    })

    held, held_labels = examples(registry, "test", sizes["full_test"])
    labels = {"dev": train_labels, "release": held_labels}
    predictions, metrics, ids, receipts = {}, {}, {}, {}
    with np.load(args.reference, allow_pickle=False) as reference:
        np.testing.assert_array_equal(reference["seeds"], protocol["seeds"])
        np.testing.assert_array_equal(reference["epochs"], protocol["score_epochs"])
        for part, values in (("dev", training), ("release", held)):
            predictions[part], metrics[part], ids[part], receipts[part] = score(
                protocol, part, values, labels[part], folds[part], banks[part], reference)

    intervals = paired_release(held_labels, predictions["release"], metrics["release"])
    review.write_json(output / "results.json", {
        "metrics": metrics, "ce_bit_for_bit_match_to_table_i": True, "ce_archive_sha256": receipts,
        "table_i_predictions_sha256": review.digest(args.reference),
        "bootstrap_release": {"seed": review.BOOTSTRAP_SEED, "draws": review.BOOTSTRAP_REPS,
                              "sampling": "class-stratified paired clip bootstrap, percentile intervals",
                              "comparisons": intervals},
    })
    np.savez_compressed(output / "predictions.npz", seeds=protocol["seeds"], epochs=protocol["score_epochs"],
                        **{f"{part}_labels": values for part, values in labels.items()},
                        **{f"{part}_fold_ids": values for part, values in ids.items()},
                        **{f"{part}/{name}": values for part, models in predictions.items()
                           for name, values in models.items()})
    for part in folds:
        print(f"{part}, n={len(labels[part])}; Table I CE stream matched exactly")
        for name, values in metrics[part].items():
            mean = values["mean"]
            print(f"{name}: F1 {mean['weighted_f1']:.6f}, BA {mean['ba']:.6f}, AUROC {mean['auroc']:.6f}")
    for name, values in intervals.items():
        print(f"{name}: weighted F1 delta {values['delta']['weighted_f1']:.6f}, "
              f"95% CI {values['ci95']['weighted_f1']}")


if __name__ == "__main__":
    main()

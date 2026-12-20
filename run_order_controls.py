import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit

import run_experiments as review


DATASET = "reDROZY"
FRESH_SEEDS = tuple(range(2026120201, 2026120221))
METRICS = ("weighted_f1", "ba", "auroc")


def reordered_symbols(symbols, seed, partition_id, block_size=None):
    result = np.empty_like(symbols)
    if block_size is not None:
        blocks = [np.arange(start, min(start + block_size, symbols.shape[1]))
                  for start in range(0, symbols.shape[1], block_size)]
    for row_index, row in enumerate(symbols):
        generator = np.random.default_rng([seed, partition_id, row_index])
        if block_size is None:
            result[row_index] = generator.permutation(row)
        else:
            indexes = np.concatenate([blocks[index] for index in generator.permutation(len(blocks))])
            result[row_index] = row[indexes]
    np.testing.assert_array_equal(np.sort(result, axis=1), np.sort(symbols, axis=1))
    return result


def global_features(symbols):
    indicators = review.EYE[symbols]
    length = symbols.shape[1]
    counts = indicators.sum(axis=1)
    expectation = review.distinct_pair_probability(counts, length)
    residuals = [review.flatten(review.pair_frequency(indicators, lag) - expectation)
                 for lag in review.DEFAULT_LAGS]
    return np.column_stack([counts / length, *residuals])


def make_controls(symbols, partition_id, transition):
    features = {f"whole_{seed}": global_features(reordered_symbols(symbols, seed, partition_id))
                for seed in (transition["shuffle_seed"], *FRESH_SEEDS)}
    features["block"] = global_features(reordered_symbols(
        symbols, transition["block_seed"], partition_id, transition["block_size"]))
    occupancy = review.EYE[symbols].mean(axis=1)
    for values in features.values():
        np.testing.assert_allclose(values[:, :len(review.LEVELS)], occupancy, atol=1e-15, rtol=0)
    return features


def main():
    parser = argparse.ArgumentParser(description="Refit the archived and fresh whole-clip and block-shuffle heads.")
    parser.add_argument("--mdfg-root", type=Path, default=review.VENDOR)
    parser.add_argument("--output", type=Path, default=review.RUN / "reproduced" / "controls" / "order_controls.json")
    args = parser.parse_args()
    review.VENDOR = args.mdfg_root.resolve(strict=True)
    protocol = review.read_json(review.PROTOCOL)
    registry = review.read_json(review.FILES)["files"]
    transition = protocol["transition"]
    sizes = protocol["datasets"][DATASET]
    training, train_labels = review.checked_examples(registry, DATASET, "train", sizes["train"])
    testing, test_labels = review.checked_examples(registry, DATASET, "test", sizes["full_test"])
    train_features = make_controls(training, 0, transition)
    cases = {name: review.Case(name, "order_control") for name in train_features}
    output = {"dataset": DATASET, "fresh_seeds": FRESH_SEEDS, "partitions": {}}
    for partition, features, labels in (("dev", train_features, train_labels),
                                        ("release", make_controls(testing, 1, transition), test_labels)):
        folds = review.fold_indices(protocol, DATASET, partition)
        archive, fold_ids, _ = review.archived_predictions(protocol, DATASET, partition, labels, folds)
        bank = review.fit_features(train_features, train_labels, folds, cases, transition)
        predictions, _ = review.evaluate_features(bank, features, folds, cases, archive["ce"])
        summaries = {name: review.summarize(protocol["seeds"], review.seed_metrics(labels, values, fold_ids))
                     for name, values in predictions.items()}
        parity = {}
        archive_path = review.ARCHIVE / partition / DATASET / "frozen_logits.npz"
        with np.load(archive_path, allow_pickle=False) as stored:
            for name, key in ((f"whole_{transition['shuffle_seed']}", "ce_shuffle"), ("block", "ce_block")):
                original = expit(stored[key])
                actual = predictions[name]
                np.testing.assert_array_equal(actual > 0.5, original > 0.5)
                np.testing.assert_allclose(review.seed_metrics(labels, actual, fold_ids)[:, [0, 1, 4]],
                                           review.seed_metrics(labels, original, fold_ids)[:, [0, 1, 4]],
                                           atol=1e-8, rtol=0)
                parity[name] = {"decisions": int(actual.size), "different_decisions": 0}
        fresh = {}
        for metric in METRICS:
            values = np.array([summaries[f"whole_{seed}"]["mean"][metric] for seed in FRESH_SEEDS])
            fresh[metric] = {"mean": float(values.mean()), "sample_sd": float(values.std(ddof=1)),
                             "min": float(values.min()), "max": float(values.max())}
        output["partitions"][partition] = {"metrics": summaries, "fresh_summary": fresh, "parity": parity}
        print(partition, fresh, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    review.write_json(args.output, output)


if __name__ == "__main__":
    main()

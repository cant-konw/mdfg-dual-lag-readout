import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
METRICS = ("weighted_f1", "ba", "alert_recall", "fatigue_recall", "auroc", "ap", "brier")
ATOL = 1e-6


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare_metrics(actual, expected, context):
    for metric in METRICS:
        np.testing.assert_allclose(actual[metric], expected[metric], atol=ATOL, rtol=0,
                                   err_msg=f"{context}: {metric}")


def verify_main(reproduced):
    total_decisions = 0
    for dataset in ("reDROZY", "reRLDD"):
        filename = f"{dataset}_results.json"
        actual = read(reproduced / "main" / filename)
        expected = read(ROOT / "results" / "main" / filename)
        assert actual["class_counts_alert_fatigue"] == expected["class_counts_alert_fatigue"]
        assert actual["dev_choices"] == expected["dev_choices"]
        for partition in ("dev", "release"):
            actual_cases = actual["cases"][partition]
            expected_cases = expected["cases"][partition]
            assert actual_cases.keys() == expected_cases.keys()
            for case, summary in actual_cases.items():
                reference = expected_cases[case]
                for statistic in ("mean", "sd"):
                    compare_metrics(summary[statistic], reference[statistic], f"{dataset}/{partition}/{case}/{statistic}")
                for seed, values in summary["by_seed"].items():
                    compare_metrics(values, reference["by_seed"][seed], f"{dataset}/{partition}/{case}/{seed}")
            for parity in actual["parity"][partition].values():
                assert parity["different_decisions"] == 0
                total_decisions += parity["decisions"]
        assert len(actual["bootstrap_release"]) == len(expected["bootstrap_release"])
        for observed, reference in zip(actual["bootstrap_release"], expected["bootstrap_release"], strict=True):
            for key in ("candidate", "control", "thresholds"):
                assert observed[key] == reference[key]
            for metric in ("weighted_f1", "ba", "auroc"):
                np.testing.assert_allclose(observed["delta"][metric], reference["delta"][metric], atol=ATOL, rtol=0)
                np.testing.assert_allclose(observed["ci95"][metric], reference["ci95"][metric], atol=ATOL, rtol=0)
        print(f"{dataset}: all {len(actual['cases']['release'])} settings and paired intervals match.")
    assert total_decisions == 57780
    print(f"Archived decision parity: {total_decisions:,} comparisons, zero changes.")


def verify_catch22(reproduced):
    actual = read(reproduced / "catch22" / "results.json")
    expected = read(ROOT / "results" / "catch22" / "results.json")
    assert actual["ce_bit_for_bit_match_to_table_i"]
    for partition in ("dev", "release"):
        for name, summary in actual["metrics"][partition].items():
            compare_metrics(summary["mean"], expected["metrics"][partition][name]["mean"], f"catch22/{partition}/{name}")
    for name, contrast in actual["bootstrap_release"]["comparisons"].items():
        for metric in ("weighted_f1", "ba", "auroc"):
            reference = expected["bootstrap_release"]["comparisons"][name]
            np.testing.assert_allclose(contrast["delta"][metric], reference["delta"][metric], atol=ATOL, rtol=0)
            np.testing.assert_allclose(contrast["ci95"][metric], reference["ci95"][metric], atol=ATOL, rtol=0)
    print("Catch22 readout metrics and paired intervals match.")


def verify_controls(reproduced):
    actual = read(reproduced / "controls" / "order_controls.json")
    expected = read(ROOT / "results" / "controls" / "shuffle_sensitivity.json")
    for partition in ("dev", "release"):
        for metric, reference_key in (("weighted_f1", "weighted_f1"), ("ba", "balanced_accuracy"), ("auroc", "auroc")):
            measured = actual["partitions"][partition]["fresh_summary"][metric]
            reference = expected["partitions"][partition]["fresh_summary"][reference_key]
            for statistic in ("mean", "sample_sd", "min", "max"):
                np.testing.assert_allclose(measured[statistic], reference[statistic], atol=ATOL, rtol=0)
            for seed, reference_metrics in expected["partitions"][partition]["per_permutation"].items():
                observed = actual["partitions"][partition]["metrics"][f"whole_{seed}"]["mean"][metric]
                np.testing.assert_allclose(observed, reference_metrics[reference_key], atol=ATOL, rtol=0,
                                           err_msg=f"{partition}/shuffle_{seed}/{metric}")
        for parity in actual["partitions"][partition]["parity"].values():
            assert parity["different_decisions"] == 0
    print("All 20 fresh whole-clip shuffles and archived order-control decisions match.")


def main():
    parser = argparse.ArgumentParser(description="Compare regenerated CPU results with the archived paper metrics.")
    parser.add_argument("--root", type=Path, default=ROOT / "reproduced")
    args = parser.parse_args()
    verify_main(args.root)
    verify_controls(args.root)
    verify_catch22(args.root)
    print("Core paper experiments verified.")


if __name__ == "__main__":
    main()

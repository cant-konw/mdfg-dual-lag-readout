import argparse
import json
import os
import runpy
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from probe import DATASETS, FEATURES, WINDOWS, MatchingBank, sha256, timed_calls


def run_author_script(upstream, dataset, workdir):
    script = upstream / "gmm_extract_Fine_feature.py"
    previous_directory = Path.cwd()
    previous_argv = sys.argv
    with TemporaryDirectory(dir=workdir) as temporary_directory:
        directory = Path(temporary_directory)
        if os.name == "nt":
            shutil.copytree(upstream / "confident_analysis" / dataset,
                            directory / "confident_analysis" / dataset)
        else:
            (directory / "confident_analysis").symlink_to(
                upstream / "confident_analysis", target_is_directory=True
            )
        try:
            os.chdir(directory)
            sys.argv = [str(script), "--dataset", dataset, "--seed", "42"]
            return runpy.run_path(str(script), run_name="__main__")
        finally:
            os.chdir(previous_directory)
            sys.argv = previous_argv


def bank_from_release(release):
    weights = release["combined_weights"]
    alert_weight, fatigue_weight = weights.T
    alert_mean, fatigue_mean = release["combined_means"].swapaxes(0, 1)
    alert_cov, fatigue_cov = release["combined_covariances"].swapaxes(0, 1)
    means = alert_weight[:, None] * alert_mean + fatigue_weight[:, None] * fatigue_mean
    covariances = (
        alert_weight[:, None, None] ** 2 * alert_cov
        + fatigue_weight[:, None, None] ** 2 * fatigue_cov
    )
    return MatchingBank({
        "base_levels": fatigue_weight,
        "base_means": means,
        "base_covariances": covariances,
        "scaler_mean": np.zeros(FEATURES),
        "scaler_scale": np.ones(FEATURES),
        "test_fs": np.asarray(release["redattest"]).reshape(-1, WINDOWS),
    })


def verify_release(upstream, dataset, workdir):
    release = run_author_script(upstream, dataset, workdir)
    bank = bank_from_release(release)
    methods = {
        name: (lambda samples, evaluate=engine: bank.grades(
            np.log(np.exp(evaluate(samples)) + 1e-10)
        ))
        for name, engine in bank.engines.items()
    }
    splits = {}
    for split, samples_name, grades_name in (
        ("train", "remaining0", "retrain"),
        ("test", "remaining1", "redattest"),
    ):
        windows = np.asarray(release[samples_name], dtype=np.float64)
        expected = np.asarray(release[grades_name])
        counts = {name: 0 for name in methods}
        for start in range(0, len(windows), 16 * WINDOWS):
            stop = start + 16 * WINDOWS
            for name, match in methods.items():
                counts[name] += int(np.count_nonzero(match(windows[start:stop]) != expected[start:stop]))
        splits[split] = {"windows": len(windows), "grade_mismatches": counts}
    test_clips = np.asarray(release["remaining1"], dtype=np.float64).reshape(-1, WINDOWS, FEATURES)
    latency = timed_calls(methods, test_clips, 320, 42)
    result = {
        "base_count": len(bank.levels),
        "author_feature_sha256": {
            path.name: sha256(path)
            for path in (upstream / "confident_analysis" / dataset).glob("*.npy")
        },
        "splits": splits,
        "matching_59_raw_ns": latency,
        "matching_59_p50_p95_ms": {
            name: (np.percentile(times, (50, 95)) / 1_000_000).tolist()
            for name, times in latency.items()
        },
    }
    print(f"{dataset} {splits} {result['matching_59_p50_p95_ms']}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    upstream = args.upstream.resolve(strict=True)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    with threadpool_limits(limits=1):
        results = {
            "author_script_sha256": sha256(upstream / "gmm_extract_Fine_feature.py"),
            "check_sha256": sha256(Path(__file__)),
            "probe_sha256": sha256(Path(__file__).with_name("probe.py")),
            "datasets": {
                dataset: verify_release(upstream, dataset, output.parent)
                for dataset in DATASETS
            },
        }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    main()

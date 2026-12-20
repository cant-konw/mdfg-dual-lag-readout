import argparse
import json
import os
import platform
import subprocess
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_info, threadpool_limits

from check_release import bank_from_release, run_author_script
from probe import DATASETS, FEATURES, UPSTREAM_REVISION, WINDOWS, sha256, timed_calls


class CudaMatcher:
    def __init__(self, bank, dtype):
        self.dtype = dtype
        self.rows = torch.as_tensor(bank.rows, device="cuda")
        self.columns = torch.as_tensor(bank.columns, device="cuda")
        self.coefficients = self.to_cuda(bank.coefficients)
        self.means = self.to_cuda(bank.means)
        self.whiteners = self.to_cuda(bank.whiteners)
        self.log_norms = self.to_cuda(bank.log_norms)
        self.levels = torch.from_numpy(bank.levels).to("cuda")

    def to_cuda(self, values):
        return torch.from_numpy(values).to(device="cuda", dtype=self.dtype)

    def quadratic(self, samples):
        products = samples[:, self.rows] * samples[:, self.columns]
        features = torch.cat((products, samples, torch.ones_like(samples[:, :1])), dim=1)
        return self.grades(features @ self.coefficients)

    def centered(self, samples):
        whitened = (samples.unsqueeze(0) - self.means.unsqueeze(1)) @ self.whiteners
        logpdf = self.log_norms[:, None] - 0.5 * whitened.square().sum(dim=2)
        return self.grades(logpdf.T.contiguous())

    def grades(self, logpdf):
        scores = (logpdf.to(dtype=torch.float64).exp() + 1e-10).log()
        return self.levels[scores.argmax(dim=1)]


def cpu_match(bank, samples):
    scores = np.log(np.exp(bank.quadratic_batch(samples)) + 1e-10)
    return bank.grades(scores)


def verify_grades(release, bank, double, single):
    checks = {}
    for split, samples_key, grades_key in (
        ("train", "remaining0", "retrain"),
        ("test", "remaining1", "redattest"),
    ):
        source = np.ascontiguousarray(release[samples_key], dtype=np.float64)
        reference = np.asarray(release[grades_key])
        totals = {
            "cpu_fp64_quadratic": 0,
            "gpu_fp64_quadratic": 0,
            "gpu_fp32_quadratic": 0,
            "gpu_fp64_centered": 0,
        }
        for start in range(0, len(source), 16 * WINDOWS):
            samples = source[start:start + 16 * WINDOWS]
            source_double = double.to_cuda(samples)
            outputs = {
                "cpu_fp64_quadratic": cpu_match(bank, samples),
                "gpu_fp64_quadratic": double.quadratic(source_double).cpu().numpy(),
                "gpu_fp32_quadratic": single.quadratic(single.to_cuda(samples)).cpu().numpy(),
                "gpu_fp64_centered": double.centered(source_double).cpu().numpy(),
            }
            expected = reference[start:start + len(samples)]
            for name, output in outputs.items():
                totals[name] += int(np.count_nonzero(output != expected))
        if totals["cpu_fp64_quadratic"]:
            raise ValueError("CPU reference did not reproduce the author script")
        checks[split] = {"windows": len(source), "grade_mismatches": totals}
    return checks


def complete(method, samples):
    result = method(samples)
    torch.cuda.synchronize()
    return result


def benchmark(bank, test, double, single, repeats):
    resident_double = double.to_cuda(test)
    resident_single = single.to_cuda(test)
    methods = {
        "cpu_fp64_quadratic": lambda sample: cpu_match(bank, sample[0]),
        "gpu_fp64_resident": lambda sample: complete(double.quadratic, sample[1]),
        "gpu_fp32_resident": lambda sample: complete(single.quadratic, sample[2]),
        "gpu_fp64_roundtrip": lambda sample: double.quadratic(double.to_cuda(sample[0])).cpu(),
        "gpu_fp32_roundtrip": lambda sample: single.quadratic(single.to_cuda(sample[0])).cpu(),
        "gpu_fp64_centered_resident": lambda sample: complete(double.centered, sample[1]),
    }
    results = {}
    for name, count in (
        ("one_window", 1),
        ("one_clip", WINDOWS),
        ("16_clips", 16 * WINDOWS),
        ("128_clips", 128 * WINDOWS),
    ):
        stride = 1 if name == "one_window" else WINDOWS
        starts = np.linspace(0, (len(test) - count) // stride, 64, dtype=int) * stride
        inputs = [
            (test[start:start + count], resident_double[start:start + count],
             resident_single[start:start + count])
            for start in np.unique(starts)
        ]
        times = timed_calls(methods, inputs, repeats, 20261202 + count)
        results[name] = {
            "windows_per_call": count,
            "p50_p95_ms": {
                method: (np.percentile(values, (50, 95)) / 1_000_000).tolist()
                for method, values in times.items()
            },
            "latency_ns": times,
        }
    return results


def run_dataset(upstream, dataset, workdir, repeats):
    release = run_author_script(upstream, dataset, workdir)
    bank = bank_from_release(release)
    double = CudaMatcher(bank, torch.float64)
    single = CudaMatcher(bank, torch.float32)
    consistency = verify_grades(release, bank, double, single)
    print(dataset, json.dumps(consistency), flush=True)
    test = np.ascontiguousarray(release["remaining1"], dtype=np.float64).reshape(-1, FEATURES)
    results = benchmark(bank, test, double, single, repeats)
    for name, result in results.items():
        print(dataset, name, json.dumps(result["p50_p95_ms"]), flush=True)
    return {
        "base_count": len(bank.levels),
        "consistency": consistency,
        "timing": results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=160)
    args = parser.parse_args()
    output = args.output.resolve()
    upstream = args.upstream.resolve(strict=True)
    if output.exists() or args.repeats < 1:
        raise ValueError("Use a fresh output path and a positive repetition count")
    revision = subprocess.check_output(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != UPSTREAM_REVISION:
        raise ValueError(f"Unexpected upstream revision: {revision}")
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose the single CUDA device selected for the benchmark")
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    with threadpool_limits(limits=1), torch.inference_mode():
        result = {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": str(torch.__version__),
            "cuda": str(torch.version.cuda),
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "device": torch.cuda.get_device_name(0),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "float32_matmul_precision": torch.backends.cuda.matmul.fp32_precision,
            "threadpools": threadpool_info(),
            "upstream_revision": revision,
            "script_sha256": sha256(Path(__file__)),
            "cpu_matcher_sha256": sha256(Path(__file__).with_name("probe.py")),
            "author_run_wrapper_sha256": sha256(Path(__file__).with_name("check_release.py")),
            "repeats_per_case": args.repeats,
            "datasets": {
                dataset: run_dataset(upstream, dataset, output.parent, args.repeats)
                for dataset in DATASETS
            },
        }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    main()

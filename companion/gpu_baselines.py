import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from check_release import bank_from_release, run_author_script
from gpu_probe import CudaMatcher, complete, cpu_match
from probe import DATASETS, UPSTREAM_REVISION, WINDOWS, sha256, timed_calls


class ReferenceCudaMatcher(CudaMatcher):
    def __init__(self, bank):
        super().__init__(bank, torch.float64)
        self.components = tuple(zip(
            self.means.unbind(), self.whiteners.unbind(), self.log_norms.unbind(), strict=True
        ))

    def sequential(self, samples):
        logpdfs = []
        for mean, whitener, log_norm in self.components:
            whitened = (samples - mean) @ whitener
            logpdfs.append(log_norm - 0.5 * whitened.square().sum(dim=1))
        return self.grades(torch.stack(logpdfs, dim=1))


def verify_release(release, matcher, gpu_methods):
    checks = {}
    for split, samples_key, grades_key in (
        ("train", "remaining0", "retrain"),
        ("test", "remaining1", "redattest"),
    ):
        samples = matcher.to_cuda(np.asarray(release[samples_key], dtype=np.float64))
        expected = torch.as_tensor(release[grades_key], dtype=torch.float64, device="cuda")
        mismatches = {}
        for name, method in gpu_methods.items():
            outputs = torch.cat([method(batch) for batch in samples.split(16 * WINDOWS)])
            mismatches[name] = (outputs != expected).count_nonzero().item()
        checks[split] = {"windows": len(samples), "grade_mismatches": mismatches}
    return checks


def measure(bank, matcher, gpu_methods, samples, repeats):
    device_samples = matcher.to_cuda(samples)
    methods = {"cpu_quadratic": lambda batch: cpu_match(bank, batch[0])}
    for name, method in gpu_methods.items():
        methods[f"{name}_resident"] = lambda batch, score=method: complete(score, batch[1])
        methods[f"{name}_roundtrip"] = lambda batch, score=method: score(
            matcher.to_cuda(batch[0])
        ).cpu()

    results = {}
    for batch_clips in (1, 16, 128):
        starts = np.linspace(0, len(samples) // WINDOWS - batch_clips, 64, dtype=int) * WINDOWS
        count = batch_clips * WINDOWS
        inputs = [
            (samples[start:start + count], device_samples[start:start + count])
            for start in np.unique(starts)
        ]
        times = timed_calls(methods, inputs, repeats, 20261202 + count)
        results[str(batch_clips)] = {
            "windows": count,
            "latency_ns": times,
            "p50_p95_ms": {
                name: (np.percentile(values, (50, 95)) / 1_000_000).tolist()
                for name, values in times.items()
            },
        }
    return results


def run_dataset(upstream, dataset, workdir, repeats):
    release = run_author_script(upstream, dataset, workdir)
    bank = bank_from_release(release)
    matcher = ReferenceCudaMatcher(bank)
    gpu_methods = {
        "original_sequential_gpu": matcher.sequential,
        "original_batched_gpu": matcher.centered,
        "quadratic_gpu": matcher.quadratic,
    }
    checks = verify_release(release, matcher, gpu_methods)
    test = np.ascontiguousarray(release["remaining1"], dtype=np.float64)
    results = measure(bank, matcher, gpu_methods, test, repeats)
    print(dataset, json.dumps(checks), flush=True)
    for clips, result in results.items():
        print(dataset, clips, json.dumps(result["p50_p95_ms"]), flush=True)
    return {"base_count": len(bank.levels), "agreement": checks, "timing": results}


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
    if revision != UPSTREAM_REVISION or torch.cuda.device_count() != 1:
        raise ValueError("Expected the pinned MDFG release and a single visible GPU")
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    with threadpool_limits(limits=1), torch.inference_mode():
        result = {
            "upstream_revision": revision,
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "gpu_dtype": "float64",
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "repeats_per_case": args.repeats,
            "source_sha256": {
                name: sha256(Path(__file__).with_name(name))
                for name in ("gpu_baselines.py", "gpu_probe.py", "probe.py", "check_release.py")
            },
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

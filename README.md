# Dual-Lag Temporal Readout of MDFG Scores for Driver Fatigue Recognition

**Fanyu Zeng · Beijing University of Posts and Telecommunications**

This repository accompanies the English CVPR-formatted course paper *Dual-Lag Temporal Readout of MDFG Scores for Driver Fatigue Recognition: A Controlled Evaluation*. It contains the reproducible score-level evaluation, order controls, matching/earliness probes, and numerical results. The study builds on earlier collaborative MDFG experiments and was assembled and checked using the [ARIS research workflow](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep).

## Overview

The upstream MDFG representation assigns seven ordinal fatigue levels to the 59 overlapping windows of each 30-second clip. We compare a frozen cross-entropy classifier with occupancy-only and temporal side heads. For each lag, the proposed feature subtracts a permutation expectation conditional on the first and last `h` scores. The residual has zero row and column sums. Two lags (0.5 and 2 seconds) and seven occupancies give 105 features, mapped by a 106-parameter logistic regression. Its probability is averaged with the frozen CE probability.

### Main results

| Dataset / threshold | Frozen CE F1 (%) | CE + occupancy | CE + original lag | CE + fixed-endpoint lag |
|---|---:|---:|---:|---:|
| reDROZY / shared 0.50 | 73.01 | 73.91 | 76.31 | 76.31 |
| reDROZY / development-selected per head | — | 75.28 | 75.39 | 74.45 |
| reRLDD / shared 0.50 | 62.54 | 61.13 | 60.32 | 60.17 |

On reDROZY, the reference fixed-endpoint head gains **2.40 percentage points** over occupancy at the shared threshold (paired clip-level 95% CI [0.56, 4.54]). Occupancy achieves higher AUROC (0.7886 vs. 0.7531) and AP (0.8839 vs. 0.8155). The independently selected thresholds and reRLDD experiment both yield intervals spanning zero. These results are conditional on historically used partitions and frozen probabilities. Driver-level generalization is unverified.

![Release threshold curve](figures/redrozy_thresholds.png)

## Get started

The CPU evaluation was run with Python 3.12.5, NumPy 1.26.4, SciPy 1.13.1 and scikit-learn 1.4.2. The catch22 control additionally uses pycatch22 0.4.5 (installation may require a C compiler on some systems).

```bash
git clone https://github.com/cant-konw/mdfg-dual-lag-readout.git
cd mdfg-dual-lag-readout
python -m venv .venv
```

Activate the environment (`source .venv/bin/activate` on Unix or `.venv\Scripts\Activate.ps1` in PowerShell), then install the requirements and obtain the exact upstream MDFG revision from its original repository.

```bash
python -m pip install -r requirements.txt
git clone https://github.com/MeiWang003/MDFG.git MDFG
git -C MDFG checkout cc9bcce6bbd6c8de490420afe0aae529800731ab
```

The repository intentionally omits the third-party inputs. `inputs/release_files.json` records hashes of the upstream files, and the evaluation reads score sequences and labels from the upstream checkout. The accompanying compressed archives contain only derived frozen classifier logit margins, anonymous row/fold indexes, and seed/epoch metadata. Raw video, images, upstream source code and original dataset arrays are obtained separately from the respective sources and remain subject to their terms. The public upstream MDFG materials are credited to Mei Wang and coauthors.

## Reproduce the core experiments

Limit numerical-library threads to one for comparable results. In PowerShell:

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python run_experiments.py --smoke
python run_experiments.py
python run_order_controls.py
python run_catch22.py
python verify_results.py
```

On Linux/macOS use `export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` before the five Python commands. The full run refits logistic heads for both datasets, three development folds and the full-development release fit, and performs 5,000 paired class-stratified bootstrap draws. Frozen CE predictions for three seeds and epochs 196–200 are reused. The original CE training runs are outside this replay; the bundled logits fix their outputs to the reported checkpoints. No GPU or video reprocessing is needed for the core experiments.

Outputs are written under `reproduced/` by default. Choose fresh paths using `--output` when repeating runs, and use the corresponding `--reference` for the catch22 run and `--root` for the verification script. If the upstream checkout is elsewhere, pass `--mdfg-root PATH` to the three experiment scripts. The `--smoke` option checks boundary identities and reproduces four archived development streams.

The release package was replayed locally: all 185 main settings and their paired intervals matched, as did 57,780 archived hard decisions, the 20 fresh whole-clip shuffles, the archived order controls, and the catch22 readout. The CPU grade-agreement and additive-certificate scripts were also rerun. GPU latency values refer to the recorded RTX 5090 experiment.

## Companion probes

These probes are separate from the dual-lag classifier. They use the original MDFG prototype-generation script from the pinned checkout and regenerate levels from the author-released features. The CPU result archives describe the original one-core benchmarks; the GPU timings require CUDA and a compatible PyTorch build (the recorded RTX 5090 run used PyTorch 2.11.0 + CUDA 13.0, float64). Use Linux for the GPU scripts and CPU-affinity timing. The regenerated CPU agreement and early-stopping results can also be checked on Windows.

```bash
python companion/check_release.py --upstream MDFG --output reproduced/matching_cpu.json
python companion/prefix.py --upstream MDFG --output reproduced/early_prefix.json
# Optional, with one CUDA device visible and PyTorch installed:
python companion/gpu_baselines.py --upstream MDFG --output reproduced/matching_gpu.json
```

The timing is hardware-dependent. The matrix-form matcher gave zero grade mismatches over all windows of both reDROZY and reRLDD. Separately, the early additive ordinal head on reDROZY had a mean certified observation time of 18.04 s, with zero differences from its own full-sequence labels. All grade and earliness checks concern the respective component.

## Result files

| Path | Contents |
|---|---|
| `inputs/` | Frozen logits, data hashes, original folds, experiment protocol and archive manifest |
| `results/main/` | All 139 reDROZY and 46 reRLDD configurations, metrics by seed, lag and threshold sweeps, confidence intervals |
| `results/controls/` | Twenty fresh whole-clip permutations and original shuffle results |
| `results/catch22/` | Frozen-CE catch22 metrics, training parameters and paired intervals |
| `results/companion/` | CPU/GPU timing samples, exact matching counts, additive-head evaluation |
| `figures/` | Paper figures, source CSVs and threshold/lag plotting scripts |

Run `python figures/plot_thresholds.py` and `python figures/plot_lags.py` to regenerate the two quantitative PDF plots. The complete `results/main/*_comparison.csv` files include the configurations that did not improve F1. The `results/` numerical archives are from the actual project runs. `verify_results.py` checks the core replay against them. The companion results retain original timing observations and classification metrics, with source labels obtained from MDFG as described above.

## Upstream citation

- Mei Wang, Xiaojie Zhu, Ruimin Hu, Dongliang Zhu, Liang Liao, and Mang Ye. **MDFG: Multi-Dimensional Fine-Grained Modeling for Fatigue Detection.** AAAI 2025. [Paper](https://doi.org/10.1609/aaai.v39i12.33388) and [upstream implementation](https://github.com/MeiWang003/MDFG).

The course paper contains the complete bibliography and methodological discussion.

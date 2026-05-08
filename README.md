# DAA Semester Project: Frequent Itemset Mining

This repository implements a complete experiment pipeline for your semester project brief:

- Baseline algorithm: Apriori
- Comparison algorithm: Vertical bitset DFS miner (modern vertical-format approach)
- Two optimization strategies for Apriori:
  - Transaction reduction
  - Vertical TID-list support counting

The project is configured through a global `.env` file in the repository root.

Benchmark aliases are supported directly in `.env` via `DATASETS=connect,chess,accident`.
If enabled, the runner can auto-download missing benchmark files from FIMI.

## Project Structure

```
.
|-- .env
|-- run_experiments.py
|-- data/
|   `-- raw/
|       `-- sample_market_basket.txt
|-- results/
|-- src/
|   `-- fim_project/
|       |-- algorithms/
|       |   |-- apriori.py
|       |   |-- base.py
|       |   `-- vertical_bitset.py
|       |-- config.py
|       |-- data_loader.py
|       |-- experiments.py
|       `-- types.py
`-- Semester_Project_Description.pdf
```

## Configuration (.env)

Set all runtime options in `.env`:

- `DATASETS`: comma-separated file names from `data/raw`
- `MIN_SUPPORTS`: comma-separated support thresholds
- `MIN_CONFIDENCE`: reserved for association-rule phase (if extended)
- `REPEATS`: repeated runs per setting (recommended 3+)
- `USE_TRANSACTION_REDUCTION`: Apriori optimization toggle
- `USE_VERTICAL_TID_OPT`: Apriori optimization toggle
- `OUTPUT_CSV`: output metrics file path
- `AUTO_DOWNLOAD_BENCHMARKS`: auto-download known aliases (`connect`, `chess`, `accident`)
- `REPORT_DIR`: folder for averaged tables and plots
- `PLOT_FORMAT`: image format for plots (for example `png`)
- `USE_GPU`: enable CUDA miner using CuPy
- `GPU_BATCH_SIZE`: candidate batch size for GPU counting
- `GPU_ONLY`: run only GPU miner and skip CPU miners
- `INCLUDE_BASELINE`: include Apriori baseline (CPU-heavy)

## How to Run

From the repository root:

```bash
set PYTHONPATH=src
python run_experiments.py
```

If you are using the project virtual environment on Windows:

```bash
set PYTHONPATH=src
& ".venv\\Scripts\\python.exe" run_experiments.py
```

## CUDA Notes (RTX 5070 / CUDA 12.8)

- Install CuPy build for CUDA 12.x (`cupy-cuda12x`) in your environment.
- Keep `GPU_ONLY=true` to avoid CPU bottlenecks on large datasets.
- Increase or decrease `GPU_BATCH_SIZE` based on VRAM usage.

To download all benchmark datasets explicitly:

```bash
set PYTHONPATH=src
".venv\\Scripts\\python.exe" download_benchmarks.py
```

## Outputs

The run generates:

- CSV metrics at the path given by `OUTPUT_CSV`
- Console summaries per dataset and support threshold
- Averaged summary table in Markdown (`summary_averaged.md`)
- Averaged summary table in CSV (`summary_averaged.csv`)
- Scalability plots for time and memory versus min support

CSV columns:

- `dataset`
- `algorithm`
- `min_support`
- `run_index`
- `wall_time_seconds`
- `peak_memory_mb`
- `frequent_itemsets_count`
- `candidates_generated`
- `speedup_vs_apriori`

## Notes For Final Submission

- Replace `sample_market_basket.txt` with required benchmarks (Connect, Chess, Accident).
- You can use aliases in `.env`: `DATASETS=connect,chess,accident`.
- Keep all datasets in `data/raw` and list them in `.env`.
- For the report, cite your chosen 2022+ paper and describe how the comparison algorithm maps to it.
- Run each experiment at least 3 times and report averaged values.

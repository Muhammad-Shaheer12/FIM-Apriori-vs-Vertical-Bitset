from __future__ import annotations

import csv
import tracemalloc
from pathlib import Path
from statistics import mean
from time import perf_counter

from fim_project.algorithms import AprioriBaseline, AprioriOptimized, GpuAprioriMiner, VerticalBitsetMiner
from fim_project.algorithms.base import FrequentItemsetMiner
from fim_project.config import load_settings
from fim_project.data_loader import load_transactions
from fim_project.datasets import maybe_download_benchmark_dataset, resolve_dataset_path
from fim_project.reporting import generate_reports
from fim_project.types import ExperimentRecord


def _measure_miner(
    miner: FrequentItemsetMiner,
    transactions: list[frozenset[str]],
    min_support: float,
) -> tuple[float, float, int, int]:
    tracemalloc.start()
    start = perf_counter()
    try:
        result = miner.mine(transactions, min_support)
        elapsed = perf_counter() - start
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    return elapsed, peak / (1024 * 1024), len(result.frequent_itemsets), result.candidates_generated


def _write_csv(records: list[ExperimentRecord], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "dataset",
                "algorithm",
                "min_support",
                "run_index",
                "wall_time_seconds",
                "peak_memory_mb",
                "frequent_itemsets_count",
                "candidates_generated",
                "speedup_vs_apriori",
            ]
        )
        for r in records:
            writer.writerow(
                [
                    r.dataset,
                    r.algorithm,
                    r.min_support,
                    r.run_index,
                    f"{r.wall_time_seconds:.6f}",
                    f"{r.peak_memory_mb:.6f}",
                    r.frequent_itemsets_count,
                    r.candidates_generated,
                    f"{r.speedup_vs_apriori:.6f}",
                ]
            )


def run_all_experiments() -> None:
    project_root = Path(__file__).resolve().parents[2]
    settings = load_settings(project_root)

    miners: list[FrequentItemsetMiner] = []

    if settings.include_baseline:
        miners.append(AprioriBaseline(max_seconds=settings.max_run_seconds))

    if settings.use_gpu:
        try:
            miners.append(
                GpuAprioriMiner(
                    batch_size=settings.gpu_batch_size,
                    max_seconds=settings.max_run_seconds,
                    progress_every_levels=settings.progress_every_levels,
                )
            )
            print(
                f"GPU miner enabled with batch size: {settings.gpu_batch_size}, "
                f"timeout: {settings.max_run_seconds}s"
            )
        except Exception as exc:  # noqa: BLE001 - keep runtime robust on systems without CuPy/CUDA
            print(f"GPU miner unavailable ({exc}). Falling back to CPU miners.")

    if not settings.gpu_only or not miners:
        miners.extend(
            [
                AprioriOptimized(
                    use_transaction_reduction=settings.use_transaction_reduction,
                    use_vertical_tid_opt=settings.use_vertical_tid_opt,
                    max_seconds=settings.max_run_seconds,
                ),
                VerticalBitsetMiner(),
            ]
        )

    if not miners:
        raise RuntimeError("No miners configured. Check .env options for USE_GPU/GPU_ONLY/INCLUDE_BASELINE.")

    records: list[ExperimentRecord] = []

    for dataset_name in settings.datasets:
        dataset_path = resolve_dataset_path(project_root, dataset_name)

        if settings.auto_download_benchmarks and not dataset_path.exists():
            success, message = maybe_download_benchmark_dataset(project_root, dataset_name)
            print(message)
            if not success:
                raise FileNotFoundError(message)

        if not dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {dataset_path}. Add dataset under data/raw and update .env DATASETS."
            )

        transactions = load_transactions(dataset_path)
        if not transactions:
            raise ValueError(f"Dataset is empty: {dataset_path}")

        print(
            f"Starting dataset={dataset_name} path={dataset_path.name} transactions={len(transactions)}",
            flush=True,
        )

        for min_support in settings.min_supports:
            baseline_runs: list[float] = []
            print(f"  min_support={min_support:.4f} starting", flush=True)

            for run_idx in range(1, settings.repeats + 1):
                run_results: dict[str, tuple[float, float, int, int]] = {}
                print(f"    run={run_idx}/{settings.repeats}", flush=True)
                for miner in miners:
                    print(f"      miner={miner.name} started", flush=True)
                    try:
                        measured = _measure_miner(miner, transactions, min_support)
                    except TimeoutError as exc:
                        print(f"      miner={miner.name} timeout: {exc}", flush=True)
                        continue

                    run_results[miner.name] = measured
                    if miner.name == "Apriori-Baseline":
                        baseline_runs.append(measured[0])
                    print(
                        f"      miner={miner.name} done time={measured[0]:.3f}s "
                        f"freq={measured[2]} cand={measured[3]}",
                        flush=True,
                    )

                if not run_results:
                    print("      no miner completed this run", flush=True)
                    continue

                baseline_time = run_results.get("Apriori-Baseline", (0.0, 0.0, 0, 0))[0]
                for miner in miners:
                    if miner.name not in run_results:
                        continue
                    elapsed, peak_mb, fi_count, cand_count = run_results[miner.name]
                    speedup = baseline_time / elapsed if baseline_time > 0 and elapsed > 0 else 0.0

                    records.append(
                        ExperimentRecord(
                            dataset=dataset_name,
                            algorithm=miner.name,
                            min_support=min_support,
                            run_index=run_idx,
                            wall_time_seconds=elapsed,
                            peak_memory_mb=peak_mb,
                            frequent_itemsets_count=fi_count,
                            candidates_generated=cand_count,
                            speedup_vs_apriori=speedup,
                        )
                    )

            if baseline_runs:
                print(
                    f"Dataset={dataset_name} min_sup={min_support:.3f} "
                    f"avg_apriori_time={mean(baseline_runs):.4f}s"
                )
            else:
                print(f"Dataset={dataset_name} min_sup={min_support:.3f} completed", flush=True)

    if not records:
        raise RuntimeError("No experiment records generated. Miners timed out or failed for all runs.")

    output_csv = project_root / settings.output_csv
    _write_csv(records, output_csv)
    print(f"Saved metrics to: {output_csv}")

    reports = generate_reports(
        metrics_csv_path=output_csv,
        report_dir=project_root / settings.report_dir,
        plot_format=settings.plot_format,
    )
    print(f"Saved averaged table: {reports['summary_md']}")
    print(f"Saved averaged CSV: {reports['summary_csv']}")
    print(f"Saved findings notes: {reports['findings_md']}")
    print(f"Generated plots: {len(reports['plots'])}")

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


def _safe_float(value: str) -> float:
    try:
        return float(value)
    except ValueError:
        return 0.0


def _group_averages(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = (row["dataset"], row["algorithm"], row["min_support"])
        grouped[key].append(row)

    summary: list[dict[str, str]] = []
    for (dataset, algorithm, min_support), records in sorted(grouped.items()):
        summary.append(
            {
                "dataset": dataset,
                "algorithm": algorithm,
                "min_support": min_support,
                "avg_wall_time_seconds": f"{mean(_safe_float(r['wall_time_seconds']) for r in records):.6f}",
                "avg_peak_memory_mb": f"{mean(_safe_float(r['peak_memory_mb']) for r in records):.6f}",
                "avg_frequent_itemsets_count": f"{mean(_safe_float(r['frequent_itemsets_count']) for r in records):.2f}",
                "avg_candidates_generated": f"{mean(_safe_float(r['candidates_generated']) for r in records):.2f}",
                "avg_speedup_vs_apriori": f"{mean(_safe_float(r['speedup_vs_apriori']) for r in records):.6f}",
            }
        )
    return summary


def _write_summary_csv(summary_rows: list[dict[str, str]], output_path: Path) -> None:
    fieldnames = [
        "dataset",
        "algorithm",
        "min_support",
        "avg_wall_time_seconds",
        "avg_peak_memory_mb",
        "avg_frequent_itemsets_count",
        "avg_candidates_generated",
        "avg_speedup_vs_apriori",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)


def _write_markdown_table(summary_rows: list[dict[str, str]], output_path: Path) -> None:
    lines = [
        "# Experiment Summary (Averaged)",
        "",
        "| Dataset | Algorithm | Min Support | Avg Time (s) | Avg Peak RAM (MB) | Avg #Freq | Avg #Cand | Avg Speedup |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            "| "
            f"{row['dataset']} | {row['algorithm']} | {row['min_support']} | "
            f"{row['avg_wall_time_seconds']} | {row['avg_peak_memory_mb']} | "
            f"{row['avg_frequent_itemsets_count']} | {row['avg_candidates_generated']} | "
            f"{row['avg_speedup_vs_apriori']} |"
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_plots(summary_rows: list[dict[str, str]], report_dir: Path, plot_format: str) -> list[Path]:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return []

    by_dataset: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in summary_rows:
        by_dataset[row["dataset"]].append(row)

    output_paths: list[Path] = []
    for dataset, rows in by_dataset.items():
        supports = sorted({float(r["min_support"]) for r in rows})
        algorithms = sorted({r["algorithm"] for r in rows})

        plt.figure(figsize=(8, 5))
        for algo in algorithms:
            y = []
            for support in supports:
                match = next(
                    (
                        r
                        for r in rows
                        if r["algorithm"] == algo and float(r["min_support"]) == support
                    ),
                    None,
                )
                y.append(float(match["avg_wall_time_seconds"]) if match else 0.0)
            plt.plot(supports, y, marker="o", label=algo)

        plt.title(f"Execution Time vs Min Support ({dataset})")
        plt.xlabel("Min Support")
        plt.ylabel("Avg Wall Time (s)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        path = report_dir / f"time_vs_support_{dataset}.{plot_format}"
        plt.tight_layout()
        plt.savefig(path)
        plt.close()
        output_paths.append(path)

        plt.figure(figsize=(8, 5))
        for algo in algorithms:
            y = []
            for support in supports:
                match = next(
                    (
                        r
                        for r in rows
                        if r["algorithm"] == algo and float(r["min_support"]) == support
                    ),
                    None,
                )
                y.append(float(match["avg_peak_memory_mb"]) if match else 0.0)
            plt.plot(supports, y, marker="o", label=algo)

        plt.title(f"Peak Memory vs Min Support ({dataset})")
        plt.xlabel("Min Support")
        plt.ylabel("Avg Peak RAM (MB)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        path = report_dir / f"memory_vs_support_{dataset}.{plot_format}"
        plt.tight_layout()
        plt.savefig(path)
        plt.close()
        output_paths.append(path)

    return output_paths


def _cleanup_stale_plots(report_dir: Path, datasets: set[str], plot_format: str) -> None:
    for plot_path in report_dir.glob(f"*.{plot_format}"):
        stem = plot_path.stem
        if stem.startswith("time_vs_support_"):
            dataset = stem.removeprefix("time_vs_support_")
        elif stem.startswith("memory_vs_support_"):
            dataset = stem.removeprefix("memory_vs_support_")
        else:
            continue

        if dataset not in datasets and plot_path.exists():
            plot_path.unlink()


def _write_findings(summary_rows: list[dict[str, str]], output_path: Path) -> None:
    by_dataset: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in summary_rows:
        by_dataset[row["dataset"]].append(row)

    lines = [
        "# Auto Findings",
        "",
        "This file is generated from summary_averaged.csv to help draft report discussion.",
        "",
    ]

    for dataset in sorted(by_dataset):
        rows = by_dataset[dataset]
        fastest = min(rows, key=lambda r: _safe_float(r["avg_wall_time_seconds"]))
        slowest = max(rows, key=lambda r: _safe_float(r["avg_wall_time_seconds"]))
        lowest_mem = min(rows, key=lambda r: _safe_float(r["avg_peak_memory_mb"]))
        highest_freq = max(rows, key=lambda r: _safe_float(r["avg_frequent_itemsets_count"]))

        lines.append(f"## Dataset: {dataset}")
        lines.append(
            f"- Fastest setting: min_sup={fastest['min_support']} with avg time {fastest['avg_wall_time_seconds']} s."
        )
        lines.append(
            f"- Slowest setting: min_sup={slowest['min_support']} with avg time {slowest['avg_wall_time_seconds']} s."
        )
        lines.append(
            f"- Lowest memory setting: min_sup={lowest_mem['min_support']} with avg peak RAM {lowest_mem['avg_peak_memory_mb']} MB."
        )
        lines.append(
            f"- Most frequent itemsets found at min_sup={highest_freq['min_support']} with avg count {highest_freq['avg_frequent_itemsets_count']}."
        )
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def generate_reports(metrics_csv_path: Path, report_dir: Path, plot_format: str = "png") -> dict[str, Path | list[Path]]:
    report_dir.mkdir(parents=True, exist_ok=True)

    with metrics_csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    summary_rows = _group_averages(rows)

    summary_csv = report_dir / "summary_averaged.csv"
    summary_md = report_dir / "summary_averaged.md"
    findings_md = report_dir / "auto_findings.md"
    _write_summary_csv(summary_rows, summary_csv)
    _write_markdown_table(summary_rows, summary_md)
    _write_findings(summary_rows, findings_md)

    active_datasets = {row["dataset"] for row in summary_rows}
    _cleanup_stale_plots(report_dir, active_datasets, plot_format)

    plots = _build_plots(summary_rows, report_dir, plot_format)
    return {
        "summary_csv": summary_csv,
        "summary_md": summary_md,
        "findings_md": findings_md,
        "plots": plots,
    }

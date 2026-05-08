from __future__ import annotations

from pathlib import Path

from fim_project.datasets import BENCHMARK_DATASETS, maybe_download_benchmark_dataset


def main() -> None:
    project_root = Path(__file__).resolve().parent
    for alias in BENCHMARK_DATASETS:
        success, message = maybe_download_benchmark_dataset(project_root, alias)
        print(message)
        if not success:
            raise SystemExit(1)


if __name__ == "__main__":
    main()

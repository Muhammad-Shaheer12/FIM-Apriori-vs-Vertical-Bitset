from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve


@dataclass(frozen=True, slots=True)
class BenchmarkDataset:
    alias: str
    file_name: str
    url: str


BENCHMARK_DATASETS: dict[str, BenchmarkDataset] = {
    "connect": BenchmarkDataset(
        alias="connect",
        file_name="connect.dat",
        url="http://fimi.uantwerpen.be/data/connect.dat",
    ),
    "chess": BenchmarkDataset(
        alias="chess",
        file_name="chess.dat",
        url="http://fimi.uantwerpen.be/data/chess.dat",
    ),
    "accident": BenchmarkDataset(
        alias="accident",
        file_name="accidents.dat",
        url="http://fimi.uantwerpen.be/data/accidents.dat",
    ),
}


def resolve_dataset_path(project_root: Path, dataset_name: str) -> Path:
    raw_dir = project_root / "data" / "raw"
    alias = dataset_name.strip().lower()

    if alias in BENCHMARK_DATASETS:
        file_name = BENCHMARK_DATASETS[alias].file_name
        direct = raw_dir / file_name
        nested = raw_dir / file_name / file_name
        if direct.is_file():
            return direct
        if nested.is_file():
            return nested
        return direct

    direct = raw_dir / dataset_name
    nested = raw_dir / dataset_name / dataset_name
    if direct.is_file():
        return direct
    if nested.is_file():
        return nested
    return direct


def maybe_download_benchmark_dataset(project_root: Path, dataset_name: str) -> tuple[bool, str]:
    """
    Downloads benchmark files from FIMI if dataset_name is a known alias.

    Returns:
    - success flag
    - descriptive message
    """
    alias = dataset_name.strip().lower()
    if alias not in BENCHMARK_DATASETS:
        return True, "Not a benchmark alias."

    spec = BENCHMARK_DATASETS[alias]
    raw_dir = project_root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    target_path = raw_dir / spec.file_name
    if target_path.exists():
        return True, f"Already present: {target_path.name}"

    try:
        urlretrieve(spec.url, target_path)
        return True, f"Downloaded {spec.file_name}"
    except Exception as exc:  # noqa: BLE001 - keep download errors user-friendly
        return False, f"Could not download {spec.file_name} from {spec.url}: {exc}"

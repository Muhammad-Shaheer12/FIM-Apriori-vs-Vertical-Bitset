from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class Settings:
    datasets: list[str]
    min_supports: list[float]
    min_confidence: float
    repeats: int
    use_transaction_reduction: bool
    use_vertical_tid_opt: bool
    output_csv: str
    auto_download_benchmarks: bool
    report_dir: str
    plot_format: str
    use_gpu: bool
    gpu_batch_size: int
    gpu_only: bool
    include_baseline: bool
    max_run_seconds: int
    progress_every_levels: int


def _parse_bool(value: str, default: bool = False) -> bool:
    lowered = value.strip().lower()
    if lowered in {"1", "true", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "no", "n", "off"}:
        return False
    return default


def _read_dot_env(dotenv_path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not dotenv_path.exists():
        return values

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def load_settings(project_root: Path) -> Settings:
    env_values = _read_dot_env(project_root / ".env")

    datasets_raw = env_values.get("DATASETS", "sample_market_basket.txt")
    supports_raw = env_values.get("MIN_SUPPORTS", "0.2,0.3,0.4")

    datasets = [part.strip() for part in datasets_raw.split(",") if part.strip()]
    min_supports = [float(part.strip()) for part in supports_raw.split(",") if part.strip()]

    return Settings(
        datasets=datasets,
        min_supports=min_supports,
        min_confidence=float(env_values.get("MIN_CONFIDENCE", "0.6")),
        repeats=int(env_values.get("REPEATS", "3")),
        use_transaction_reduction=_parse_bool(env_values.get("USE_TRANSACTION_REDUCTION", "true"), True),
        use_vertical_tid_opt=_parse_bool(env_values.get("USE_VERTICAL_TID_OPT", "true"), True),
        output_csv=env_values.get("OUTPUT_CSV", "results/metrics.csv"),
        auto_download_benchmarks=_parse_bool(env_values.get("AUTO_DOWNLOAD_BENCHMARKS", "true"), True),
        report_dir=env_values.get("REPORT_DIR", "results/reports"),
        plot_format=env_values.get("PLOT_FORMAT", "png"),
        use_gpu=_parse_bool(env_values.get("USE_GPU", "true"), True),
        gpu_batch_size=int(env_values.get("GPU_BATCH_SIZE", "64")),
        gpu_only=_parse_bool(env_values.get("GPU_ONLY", "true"), True),
        include_baseline=_parse_bool(env_values.get("INCLUDE_BASELINE", "false"), False),
        max_run_seconds=int(env_values.get("MAX_RUN_SECONDS", "600")),
        progress_every_levels=int(env_values.get("PROGRESS_EVERY_LEVELS", "1")),
    )

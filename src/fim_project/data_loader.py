from __future__ import annotations

from pathlib import Path
import re

from fim_project.types import Transaction


def load_transactions(dataset_path: Path) -> list[Transaction]:
    """
    Loads FIMI-like transaction data.

    Expected format: one transaction per line, items separated by whitespace.
    """
    transactions: list[Transaction] = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        # Supports common transaction encodings used in benchmark corpora.
        # Examples: "1 2 5", "1,2,5", "1;2;5"
        parts = [part for part in re.split(r"[\s,;]+", stripped) if part]
        if parts:
            transactions.append(frozenset(parts))
    return transactions

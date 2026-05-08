from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, List


Item = str
Transaction = FrozenSet[Item]
Itemset = FrozenSet[Item]


@dataclass(slots=True)
class MiningResult:
    frequent_itemsets: Dict[Itemset, int]
    candidates_generated: int
    algorithm_name: str


@dataclass(slots=True)
class ExperimentRecord:
    dataset: str
    algorithm: str
    min_support: float
    run_index: int
    wall_time_seconds: float
    peak_memory_mb: float
    frequent_itemsets_count: int
    candidates_generated: int
    speedup_vs_apriori: float


def sort_itemsets_for_display(itemsets: Dict[Itemset, int]) -> List[tuple[str, int]]:
    display = []
    for itemset, support in itemsets.items():
        display.append(("{" + ", ".join(sorted(itemset)) + "}", support))
    return sorted(display, key=lambda pair: (len(pair[0]), pair[0]))

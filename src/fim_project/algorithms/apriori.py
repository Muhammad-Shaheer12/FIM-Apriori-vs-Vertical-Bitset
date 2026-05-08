from __future__ import annotations

from collections import Counter
from itertools import combinations
from math import ceil
from time import perf_counter

from fim_project.algorithms.base import FrequentItemsetMiner
from fim_project.types import Itemset, MiningResult, Transaction


class AprioriBaseline(FrequentItemsetMiner):
    name = "Apriori-Baseline"

    def __init__(self, max_seconds: int | None = None) -> None:
        self.max_seconds = max_seconds

    def mine(self, transactions: list[Transaction], min_support: float) -> MiningResult:
        min_count = ceil(min_support * len(transactions))
        frequent_itemsets: dict[Itemset, int] = {}
        candidates_generated = 0
        start_time = perf_counter()

        c1 = Counter()
        for tx in transactions:
            for item in tx:
                c1[frozenset([item])] += 1
        l1 = {itemset: count for itemset, count in c1.items() if count >= min_count}

        frequent_itemsets.update(l1)
        current_level = set(l1.keys())
        k = 2

        while current_level:
            if self.max_seconds is not None and (perf_counter() - start_time) > self.max_seconds:
                raise TimeoutError(f"Apriori baseline exceeded timeout ({self.max_seconds}s).")

            candidates = self._generate_candidates(current_level, k)
            if not candidates:
                break

            candidates_generated += len(candidates)
            counts = Counter()

            for tx in transactions:
                for candidate in candidates:
                    if candidate.issubset(tx):
                        counts[candidate] += 1

            level_frequent = {
                itemset: count
                for itemset, count in counts.items()
                if count >= min_count
            }
            frequent_itemsets.update(level_frequent)
            current_level = set(level_frequent.keys())
            k += 1

        return MiningResult(frequent_itemsets, candidates_generated, self.name)

    def _generate_candidates(self, prev_level: set[Itemset], k: int) -> set[Itemset]:
        candidates: set[Itemset] = set()
        prev_list = sorted(prev_level, key=lambda x: sorted(x))
        prev_lookup = set(prev_level)

        for i in range(len(prev_list)):
            for j in range(i + 1, len(prev_list)):
                union = prev_list[i] | prev_list[j]
                if len(union) != k:
                    continue

                # Apriori pruning: all (k-1)-subsets of candidate must be frequent.
                if all(frozenset(subset) in prev_lookup for subset in combinations(union, k - 1)):
                    candidates.add(union)
        return candidates


class AprioriOptimized(FrequentItemsetMiner):
    name = "Apriori-Optimized"

    def __init__(
        self,
        use_transaction_reduction: bool,
        use_vertical_tid_opt: bool,
        max_seconds: int | None = None,
    ) -> None:
        self.use_transaction_reduction = use_transaction_reduction
        self.use_vertical_tid_opt = use_vertical_tid_opt
        self.max_seconds = max_seconds

    def mine(self, transactions: list[Transaction], min_support: float) -> MiningResult:
        min_count = ceil(min_support * len(transactions))
        candidates_generated = 0
        frequent_itemsets: dict[Itemset, int] = {}
        start_time = perf_counter()

        item_counter = Counter()
        tid_lists: dict[str, set[int]] = {}
        for tid, tx in enumerate(transactions):
            for item in tx:
                item_counter[item] += 1
                tid_lists.setdefault(item, set()).add(tid)

        l1 = {
            frozenset([item]): count
            for item, count in item_counter.items()
            if count >= min_count
        }
        frequent_itemsets.update(l1)
        current_level = set(l1.keys())

        # Optional transaction reduction keeps only frequent 1-items per transaction.
        if self.use_transaction_reduction:
            frequent_items = {next(iter(itemset)) for itemset in l1}
            transactions = [
                frozenset(item for item in tx if item in frequent_items)
                for tx in transactions
            ]

        k = 2
        while current_level:
            if self.max_seconds is not None and (perf_counter() - start_time) > self.max_seconds:
                raise TimeoutError(f"Apriori optimized exceeded timeout ({self.max_seconds}s).")

            candidates = AprioriBaseline()._generate_candidates(current_level, k)
            if not candidates:
                break

            candidates_generated += len(candidates)
            counts = Counter()

            if self.use_vertical_tid_opt:
                # Vertical support counting via TID intersections.
                for candidate in candidates:
                    tids = None
                    for item in candidate:
                        item_tids = tid_lists.get(item, set())
                        tids = item_tids if tids is None else tids.intersection(item_tids)
                        if not tids:
                            break
                    counts[candidate] = len(tids or set())
            else:
                for tx in transactions:
                    for candidate in candidates:
                        if candidate.issubset(tx):
                            counts[candidate] += 1

            level_frequent = {
                itemset: count
                for itemset, count in counts.items()
                if count >= min_count
            }
            frequent_itemsets.update(level_frequent)
            current_level = set(level_frequent.keys())

            if self.use_transaction_reduction and current_level:
                current_items = set().union(*current_level)
                transactions = [
                    frozenset(item for item in tx if item in current_items)
                    for tx in transactions
                ]

            k += 1

        return MiningResult(frequent_itemsets, candidates_generated, self.name)

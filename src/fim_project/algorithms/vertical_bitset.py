from __future__ import annotations

from collections import Counter
from math import ceil

from fim_project.algorithms.base import FrequentItemsetMiner
from fim_project.types import Itemset, MiningResult, Transaction


class VerticalBitsetMiner(FrequentItemsetMiner):
    """
    A modern high-performance baseline inspired by recent vertical-format FIM research.

    This implementation uses integer bitsets for TID sets and DFS extension,
    which is typically faster than repeated full-database scans in Apriori.
    """

    name = "Vertical-Bitset-DFS"

    def mine(self, transactions: list[Transaction], min_support: float) -> MiningResult:
        min_count = ceil(min_support * len(transactions))
        frequent_itemsets: dict[Itemset, int] = {}

        item_counts = Counter()
        item_bitsets: dict[str, int] = {}
        for tid, tx in enumerate(transactions):
            for item in tx:
                item_counts[item] += 1
                item_bitsets[item] = item_bitsets.get(item, 0) | (1 << tid)

        frequent_items = [
            item for item, count in item_counts.items() if count >= min_count
        ]
        frequent_items.sort(key=lambda item: (item_counts[item], item))

        vertical = [(frozenset([item]), item_bitsets[item]) for item in frequent_items]

        for itemset, bitset in vertical:
            support = bitset.bit_count()
            frequent_itemsets[itemset] = support

        self._dfs_extend(vertical, min_count, frequent_itemsets)

        return MiningResult(
            frequent_itemsets=frequent_itemsets,
            candidates_generated=0,
            algorithm_name=self.name,
        )

    def _dfs_extend(
        self,
        level: list[tuple[Itemset, int]],
        min_count: int,
        frequent_itemsets: dict[Itemset, int],
    ) -> None:
        for index in range(len(level)):
            prefix_itemset, prefix_bitset = level[index]
            extensions: list[tuple[Itemset, int]] = []

            for next_index in range(index + 1, len(level)):
                next_itemset, next_bitset = level[next_index]
                candidate_itemset = prefix_itemset | next_itemset
                candidate_bitset = prefix_bitset & next_bitset
                support = candidate_bitset.bit_count()

                if support >= min_count:
                    frequent_itemsets[candidate_itemset] = support
                    extensions.append((candidate_itemset, candidate_bitset))

            if extensions:
                self._dfs_extend(extensions, min_count, frequent_itemsets)

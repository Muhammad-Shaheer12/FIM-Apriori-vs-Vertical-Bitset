from __future__ import annotations

from itertools import combinations
from math import ceil
from time import perf_counter

from fim_project.algorithms.base import FrequentItemsetMiner
from fim_project.types import Itemset, MiningResult, Transaction


class GpuAprioriMiner(FrequentItemsetMiner):
    """
    CUDA-accelerated Apriori support counting using CuPy tensors.

    Candidate generation remains on CPU, but support counting is batched and
    executed on GPU with boolean reductions.
    """

    name = "Apriori-GPU-CUDA"

    def __init__(self, batch_size: int = 64, max_seconds: int = 600, progress_every_levels: int = 1) -> None:
        self.batch_size = max(1, batch_size)
        self.max_seconds = max(1, max_seconds)
        self.progress_every_levels = max(1, progress_every_levels)
        self._cp = None

    def _import_cupy(self):
        if self._cp is None:
            import cupy as cp  # type: ignore

            self._cp = cp
        return self._cp

    def mine(self, transactions: list[Transaction], min_support: float) -> MiningResult:
        cp = self._import_cupy()
        if not transactions:
            return MiningResult({}, 0, self.name)

        start_time = perf_counter()

        min_count = ceil(min_support * len(transactions))
        frequent_itemsets: dict[Itemset, int] = {}
        candidates_generated = 0

        all_items = sorted({item for tx in transactions for item in tx})
        item_to_idx = {item: idx for idx, item in enumerate(all_items)}

        # Build item-transaction incidence matrix on CPU, then transfer once to GPU.
        matrix = cp.zeros((len(all_items), len(transactions)), dtype=cp.bool_)
        for tid, tx in enumerate(transactions):
            if not tx:
                continue
            row_indices = [item_to_idx[item] for item in tx]
            matrix[row_indices, tid] = True

        item_support = cp.sum(matrix, axis=1)
        l1_indices = [int(idx) for idx in cp.where(item_support >= min_count)[0].tolist()]

        print(
            f"[GPU] transactions={len(transactions)} items={len(all_items)} min_sup={min_support:.4f} "
            f"L1={len(l1_indices)} batch={self.batch_size}",
            flush=True,
        )

        current_level = {(idx,) for idx in l1_indices}
        for idx in l1_indices:
            frequent_itemsets[frozenset([all_items[idx]])] = int(item_support[idx].item())

        k = 2
        while current_level:
            elapsed = perf_counter() - start_time
            if elapsed > self.max_seconds:
                raise TimeoutError(
                    f"GPU mining exceeded timeout ({self.max_seconds}s) at level {k}."
                )

            candidates = self._generate_candidates(current_level, k)
            if not candidates:
                break

            candidates_generated += len(candidates)
            candidates_list = sorted(candidates)
            supports: dict[tuple[int, ...], int] = {}

            if (k - 1) % self.progress_every_levels == 0:
                print(
                    f"[GPU] level={k} prev_freq={len(current_level)} candidates={len(candidates_list)} "
                    f"elapsed={elapsed:.1f}s",
                    flush=True,
                )

            start = 0
            current_batch = self.batch_size
            while start < len(candidates_list):
                batch = candidates_list[start : start + current_batch]
                try:
                    idx_tensor = cp.asarray(batch, dtype=cp.int32)
                    # Shape: [batch, k, num_transactions]
                    selected = matrix[idx_tensor]
                    # Shape: [batch, num_transactions]
                    all_true = cp.all(selected, axis=1)
                    batch_support = cp.sum(all_true, axis=1)

                    batch_support_host = batch_support.get().tolist()
                    for candidate, support in zip(batch, batch_support_host):
                        supports[candidate] = int(support)

                    start += current_batch
                except Exception as exc:  # noqa: BLE001 - handle CUDA OOM gracefully
                    message = str(exc).lower()
                    if "out of memory" in message and current_batch > 1:
                        current_batch = max(1, current_batch // 2)
                        cp.get_default_memory_pool().free_all_blocks()
                        print(f"[GPU] OOM detected, reducing batch size to {current_batch}", flush=True)
                    else:
                        raise

            next_level: set[tuple[int, ...]] = set()
            for candidate, support in supports.items():
                if support >= min_count:
                    next_level.add(candidate)
                    items = frozenset(all_items[idx] for idx in candidate)
                    frequent_itemsets[items] = support

            if (k - 1) % self.progress_every_levels == 0:
                print(
                    f"[GPU] level={k} frequent={len(next_level)} total_frequent={len(frequent_itemsets)}",
                    flush=True,
                )

            current_level = next_level
            k += 1

        return MiningResult(frequent_itemsets, candidates_generated, self.name)

    def _generate_candidates(self, prev_level: set[tuple[int, ...]], k: int) -> set[tuple[int, ...]]:
        candidates: set[tuple[int, ...]] = set()
        prev_list = sorted(prev_level)
        prev_lookup = set(prev_level)

        for i in range(len(prev_list)):
            for j in range(i + 1, len(prev_list)):
                merged = tuple(sorted(set(prev_list[i]) | set(prev_list[j])))
                if len(merged) != k:
                    continue

                # Apriori pruning on index tuples.
                if all(tuple(sorted(subset)) in prev_lookup for subset in combinations(merged, k - 1)):
                    candidates.add(merged)
        return candidates

from __future__ import annotations

from abc import ABC, abstractmethod

from fim_project.types import MiningResult, Transaction


class FrequentItemsetMiner(ABC):
    name: str

    @abstractmethod
    def mine(self, transactions: list[Transaction], min_support: float) -> MiningResult:
        raise NotImplementedError

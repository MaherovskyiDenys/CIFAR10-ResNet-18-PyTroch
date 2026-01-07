from dataclasses import dataclass

@dataclass
class EpochMetrics:
    loss: float
    accuracy: float
    correct: int
    total: int
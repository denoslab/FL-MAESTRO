# src/baselines/base.py
"""Strategy base class for all baselines and JointFL."""
from abc import ABC, abstractmethod
from src.agent.schemas import FLState, JointFLDecision


class Strategy(ABC):
    """Base class for FL round strategies."""

    @abstractmethod
    def decide(self, state: FLState) -> JointFLDecision:
        """Given FL state, return a joint decision."""
        ...

    @property
    def name(self) -> str:
        return self.__class__.__name__

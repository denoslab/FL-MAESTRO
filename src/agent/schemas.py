# src/agent/schemas.py
"""Pydantic schemas shared across all JointFL components."""
from __future__ import annotations
from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field


class TopologyType(str, Enum):
    STAR = "star"
    HIERARCHICAL = "hierarchical"
    RING = "ring"
    PEER_TO_PEER = "peer_to_peer"


class ClientStatus(str, Enum):
    NEW = "new"
    ACTIVE = "active"
    RETURNING = "returning"
    DEPARTED = "departed"


# --- FL State (Agent Input) ---

class ClientProfile(BaseModel):
    id: int
    status: ClientStatus
    battery: float = Field(ge=0.0, le=1.0)
    compute_capability: float = Field(gt=0.0)
    bandwidth: float = Field(gt=0.0)
    data_size: int = Field(ge=0)
    label_distribution: dict[int, int]
    distance_to_server: float = Field(ge=0.0)
    last_local_loss: float | None = None
    local_eval_loss: float | None = None
    rounds_participated: int = Field(ge=0, default=0)
    last_update_size_bytes: int = Field(ge=0, default=0)
    can_aggregate: bool = False


class GlobalModelState(BaseModel):
    current_loss: float
    current_accuracy: float = 0.0
    convergence_trend: float
    rounds_completed: int


class BudgetState(BaseModel):
    communication_budget_remaining: float
    energy_budget_remaining: float


class FLState(BaseModel):
    round: int
    client_profiles: list[ClientProfile]
    global_model_state: GlobalModelState
    budget_state: BudgetState
    history: dict
    predicted_failures: list[int] = Field(default_factory=list)
    # Feature A: per-epoch-threshold failure lists. Populated by the server
    # alongside predicted_failures. Keys are epoch budgets (typically 2, 3, 5);
    # values are lists of client IDs predicted to fail at that budget. Empty
    # dict means the server did not populate multi-threshold data (baselines
    # and legacy strategies ignore this field).
    predicted_failures_by_threshold: dict[int, list[int]] = Field(default_factory=dict)


# --- Joint Decision (Agent Output) ---

class TopologyConfig(BaseModel):
    type: TopologyType
    aggregator_assignments: dict[int, list[int]] | None = None


class ResourceAllocation(BaseModel):
    local_epochs: int = Field(ge=1, le=20, default=5)
    bandwidth_limit: float = Field(gt=0.0, default=10.0)
    compression_ratio: float = Field(gt=0.0, le=1.0, default=1.0)


class JointFLDecision(BaseModel):
    active_clients: list[int]
    topology: TopologyType
    topology_config: TopologyConfig
    resource_allocation: dict[int, ResourceAllocation]
    aggregation_scheme: Literal["uniform", "data_size", "loss_weighted", "explicit"] = "data_size"
    aggregation_weights: dict[int, float] | None = None
    # Proximal-term coefficient for proximal-regularized local training.
    # 0.0 disables it, giving standard federated averaging behavior. The
    # server passes this to client.train_local; strategies that want a
    # proximal term set it to a positive coefficient.
    proximal_mu: float = Field(ge=0.0, default=0.0)
    reasoning: str = ""


# --- Multi-Agent Orchestration Schemas ---

class AgentRole(str, Enum):
    TOPOLOGY = "topology"
    AGGREGATION = "aggregation"
    RESOURCE = "resource"
    COORDINATOR = "coordinator"


class ConstraintAnalysis(BaseModel):
    """A specialist agent's tool-grounded constraint analysis."""
    agent_role: AgentRole
    proposed_topology: TopologyType | None = None
    proposed_clients: list[int] | None = None
    proposed_resources: dict[int, ResourceAllocation] | None = None
    proposed_aggregation_scheme: Literal["uniform", "data_size", "loss_weighted", "explicit"] | None = None
    proposed_aggregation_weights: dict[int, float] | None = None
    rationale: str = ""
    constraints_identified: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    tool_results: dict[str, Any] = Field(default_factory=dict)
    # Feature B: quantified proposal strength, used by the coordinator to
    # weight conflicting specialist proposals via argmax(confidence * max(0, delta)).
    # Defaults make legacy code (and JointFLCoupled) behave identically: confidence=1.0
    # (certain), delta=None (no quantitative estimate -> fall back to deference).
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    expected_accuracy_delta: float | None = Field(ge=-1.0, le=1.0, default=None)


class AnalysisMessage(BaseModel):
    """A message from a specialist agent during orchestration."""
    sender: AgentRole
    round: int
    analysis: ConstraintAnalysis
    is_final: bool = False


class OrchestrationOutcome(BaseModel):
    """Result of the multi-agent orchestration process."""
    decision: JointFLDecision
    analysis_rounds: int
    messages: list[AnalysisMessage] = Field(default_factory=list)
    consensus_reached: bool = True
    # Feature B: how many conditional negotiation rounds fired this FL round.
    # 0 for baseline JointFLCoupled, 0 or 1 for JointFLCoupledPlusPlus.
    negotiation_rounds: int = Field(ge=0, default=0)

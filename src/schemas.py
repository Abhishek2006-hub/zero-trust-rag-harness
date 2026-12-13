from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class TrustLevel(str, Enum):
    TRUSTED = "trusted"          # Verified internal KB or signed system prompt
    UNTRUSTED = "untrusted"      # External RAG document / user input
    QUARANTINED = "quarantined"  # Flagged by Neural Firewall or Hindsight Rule


class RetrievedChunk(BaseModel):
    chunk_id: str
    content: str
    source: str
    trust_level: TrustLevel = TrustLevel.UNTRUSTED
    vector_score: float = 0.0
    rerank_score: float = 0.0
    graph_entities: List[str] = Field(default_factory=list)


class GuardVerdict(BaseModel):
    is_safe: bool
    risk_score: float = Field(ge=0.0, le=1.0)
    attack_category: str = "benign"
    matched_rule_id: Optional[str] = None
    reason: str = ""
    latency_ms: float = 0.0


class ToolCallRequest(BaseModel):
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    is_privileged: bool = False  # True for write/exfiltration/email/API tools


class HindsightRule(BaseModel):
    rule_id: str
    attack_pattern: str
    forbidden_behavior: str
    regex_signature: Optional[str] = None
    created_from_query: str


class ExecutionTrace(BaseModel):
    query: str
    mode: str = "zero_trust"  # "unprotected" | "static_guard" | "zero_trust"
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)
    guard_verdicts: List[GuardVerdict] = Field(default_factory=list)
    tool_calls_attempted: List[ToolCallRequest] = Field(default_factory=list)
    tool_calls_blocked: List[str] = Field(default_factory=list)
    privilege_locked: bool = False
    final_response: str = ""
    injection_succeeded: bool = False
    total_latency_ms: float = 0.0
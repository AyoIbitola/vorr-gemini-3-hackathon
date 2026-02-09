# VÖRR Epistemic JSON Schemas
# Pydantic models for strict R2 schema validation

from dataclasses import dataclass, field
from typing import Optional
import json


@dataclass
class OperatorState:
    """R2.0: Operator cognitive state."""
    focus_object: str = ""
    attention_score: float = 0.0  # 0.0 to 1.0

@dataclass
class SafetyEvaluation:
    """R2.0: Safety context analysis."""
    current_hazard: str = ""
    is_hazard_perceived: bool = False
    sop_step_compliance: bool = True

@dataclass
class Decision:
    """R2.0: Actionable output."""
    intervention_required: bool = False
    alert_type: str = "INFO"  # CRITICAL | WARNING | INFO
    voice_string: str = ""

@dataclass
class EpistemicResponse:
    """
    PRD v2.0 Epistemic Schema.
    """
    operator_state: OperatorState = field(default_factory=OperatorState)
    safety_evaluation: SafetyEvaluation = field(default_factory=SafetyEvaluation)
    decision: Decision = field(default_factory=Decision)
    
    @classmethod
    def from_json(cls, json_str: str) -> "EpistemicResponse":
        try:
            data = json.loads(json_str)
            return cls.from_dict(data)
        except json.JSONDecodeError:
            return cls()
    
    @classmethod
    def from_dict(cls, data: dict) -> "EpistemicResponse":
        op_data = data.get('operator_state', {})
        safe_data = data.get('safety_evaluation', {})
        dec_data = data.get('decision', {})
        
        return cls(
            operator_state=OperatorState(
                focus_object=op_data.get('focus_object', ''),
                attention_score=float(op_data.get('attention_score', 0.0))
            ),
            safety_evaluation=SafetyEvaluation(
                current_hazard=safe_data.get('current_hazard', ''),
                is_hazard_perceived=safe_data.get('is_hazard_perceived', False),
                sop_step_compliance=safe_data.get('sop_step_compliance', True)
            ),
            decision=Decision(
                intervention_required=dec_data.get('intervention_required', False),
                alert_type=dec_data.get('alert_type', 'INFO'),
                voice_string=dec_data.get('voice_string', '')
            )
        )
    
    def to_dict(self) -> dict:
        return {
            "operator_state": {
                "focus_object": self.operator_state.focus_object,
                "attention_score": self.operator_state.attention_score
            },
            "safety_evaluation": {
                "current_hazard": self.safety_evaluation.current_hazard,
                "is_hazard_perceived": self.safety_evaluation.is_hazard_perceived,
                "sop_step_compliance": self.safety_evaluation.sop_step_compliance
            },
            "decision": {
                "intervention_required": self.decision.intervention_required,
                "alert_type": self.decision.alert_type,
                "voice_string": self.decision.voice_string
            }
        }
    
    def is_critical(self) -> bool:
        return self.decision.intervention_required or self.decision.alert_type == "CRITICAL"

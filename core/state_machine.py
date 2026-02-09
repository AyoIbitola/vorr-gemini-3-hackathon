# VÖRR Safety State Machine
# Tracks system state: GREEN (safe) -> YELLOW (warning) -> RED (critical)

from enum import Enum
from dataclasses import dataclass, field
from typing import List, Optional
import time
from termcolor import colored


class SafetyState(Enum):
    """Safety state levels."""
    GREEN = "GREEN"    # All clear, gaze matches safe behavior
    YELLOW = "YELLOW"  # Warning, potential mismatch detected
    RED = "RED"        # Critical, intervention required


@dataclass
class HazardEvent:
    """Record of a detected hazard."""
    timestamp: float
    zone: str
    description: str
    risk_level: float
    gaze_acknowledged: bool = False


@dataclass
class StateMachine:
    """
    VÖRR Safety State Machine.
    Manages transitions between safety states based on epistemic analysis.
    """
    current_state: SafetyState = SafetyState.GREEN
    state_history: List[tuple] = field(default_factory=list)
    active_hazards: List[HazardEvent] = field(default_factory=list)
    last_transition_time: float = field(default_factory=time.time)
    
    # Inattention tracking
    gaze_fixation_start: Optional[float] = None
    last_gaze_zone: str = ""
    inattention_threshold_sec: float = 2.0
    
    def update(self, risk_level: float, mismatch_detected: bool, 
               gaze_zone: str, hazard_visible: bool) -> SafetyState:
        """
        Update state machine based on latest analysis.
        
        Returns the new state after evaluation.
        """
        previous_state = self.current_state
        current_time = time.time()
        
        # Track gaze fixation for inattention detection
        # Logic: If a hazard is visible, but the user is NOT looking at it for too long.
        # We assume 'gaze_zone' is roughly where the user is looking.
        # If hazard_visible is True, we expect the user to eventually look at the hazard (Zone A/B).
        # This is hard to track without knowing WHICH zone has the hazard.
        # For MVP, we'll rely primarily on Gemini's 'mismatch_detected' signal
        # and use 'inattention' only if gaze is stuck in 'Unknown' or 'Distraction' zones
        # while a hazard is present.
        
        if hazard_visible and gaze_zone not in ["Zone A (Busbars)", "Zone B (Control Toggle)"]:
            if self.gaze_fixation_start is None:
                self.gaze_fixation_start = current_time
        else:
            # Reset if hazard cleared or user looked at valid zones
            self.gaze_fixation_start = None
        
        # Check inattention duration
        inattention_duration = 0
        if self.gaze_fixation_start:
            inattention_duration = current_time - self.gaze_fixation_start
        
        # State transition logic
        # Import thresholds here to avoid circular imports at top level if needed,
        # or better, rely on config values passed in or imported.
        # Assuming we can fix imports or use defaults.
        # RISK_THRESHOLD is 0.85 by default.
        
        # CRITICAL: Trigger RED if risk is high OR mismatch+hazard
        if risk_level >= 0.85 or (mismatch_detected and hazard_visible):
            new_state = SafetyState.RED
        # WARNING: Trigger YELLOW if medium risk OR simple mismatch (maybe false positive) OR inattention
        elif risk_level >= 0.5 or mismatch_detected or inattention_duration > self.inattention_threshold_sec:
            new_state = SafetyState.YELLOW
        else:
            new_state = SafetyState.GREEN
        
        # Record transition if state changed
        if new_state != previous_state:
            self._transition(new_state, current_time)
        
        return self.current_state
    
    def _transition(self, new_state: SafetyState, timestamp: float) -> None:
        """Execute state transition."""
        self.state_history.append((self.current_state, new_state, timestamp))
        self.current_state = new_state
        self.last_transition_time = timestamp
        
        # Log transition
        color = {"GREEN": "green", "YELLOW": "yellow", "RED": "red"}[new_state.value]
        print(colored(f"[VORR-LOG]: State Transition: {self.state_history[-1][0].value} -> {new_state.value}", color))
    
    def add_hazard(self, zone: str, description: str, risk_level: float) -> None:
        """Record a new hazard event."""
        event = HazardEvent(
            timestamp=time.time(),
            zone=zone,
            description=description,
            risk_level=risk_level
        )
        self.active_hazards.append(event)
    
    def acknowledge_hazard_in_zone(self, zone: str) -> None:
        """Mark hazards in a zone as acknowledged by gaze."""
        for hazard in self.active_hazards:
            if hazard.zone == zone:
                hazard.gaze_acknowledged = True
    
    def get_unacknowledged_hazards(self) -> List[HazardEvent]:
        """Get hazards the user hasn't looked at."""
        return [h for h in self.active_hazards if not h.gaze_acknowledged]
    
    def clear_old_hazards(self, max_age_sec: float = 30.0) -> None:
        """Remove hazards older than threshold."""
        current_time = time.time()
        self.active_hazards = [
            h for h in self.active_hazards 
            if current_time - h.timestamp < max_age_sec
        ]
    
    def should_reset_session(self) -> bool:
        """
        Check if session should be reset (context drift prevention).
        Returns True if in RED state for too long or too many state changes.
        """
        if len(self.state_history) > 50:
            return True
        if self.current_state == SafetyState.RED:
            time_in_red = time.time() - self.last_transition_time
            if time_in_red > 60:  # 60 seconds in RED
                return True
        return False
    
    def get_status_line(self) -> str:
        """Get formatted status for display."""
        color = {"GREEN": "green", "YELLOW": "yellow", "RED": "red"}[self.current_state.value]
        unack = len(self.get_unacknowledged_hazards())
        return colored(f"[STATE: {self.current_state.value}] Unacknowledged Hazards: {unack}", color)

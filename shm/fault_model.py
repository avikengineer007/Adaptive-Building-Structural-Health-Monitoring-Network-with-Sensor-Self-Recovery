"""Formal fault model and self-recovery state machine for Stage 1."""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional


class FaultType(Enum):
    NONE = auto()
    STUCK = auto()
    DRIFTING = auto()
    NOISY = auto()
    BIASED = auto()
    SILENT = auto()
    NODE_LOSS = auto()


class RecoveryState(Enum):
    HEALTHY = auto()
    RESET = auto()
    REINITIALIZE = auto()
    RECALIBRATE = auto()
    QUARANTINED = auto()
    READMIT_PROBATION = auto()


class SeparationVerdict(Enum):
    NOMINAL = auto()
    SENSOR_FAULT = auto()
    STRUCTURAL_CHANGE = auto()
    UNCERTAIN = auto()


ESCALATION_ORDER: List[RecoveryState] = [
    RecoveryState.RESET,
    RecoveryState.REINITIALIZE,
    RecoveryState.RECALIBRATE,
    RecoveryState.QUARANTINED,
]


@dataclass
class ChannelStatus:
    channel_id: str
    node_id: str
    state: RecoveryState = RecoveryState.HEALTHY
    active_fault: FaultType = FaultType.NONE
    escalation_index: int = -1
    is_estimated: bool = False
    uncertainty: float = 0.0
    readmit_passes: int = 0
    history: List[str] = field(default_factory=list)

    def escalate(self, fault: FaultType, has_valid_reference: bool = False) -> RecoveryState:
        """Advance recovery in order: reset -> reinitialize -> recalibrate -> quarantine."""
        self.active_fault = fault
        next_idx = self.escalation_index + 1
        if next_idx < len(ESCALATION_ORDER):
            candidate = ESCALATION_ORDER[next_idx]
            if candidate == RecoveryState.RECALIBRATE and not has_valid_reference:
                next_idx += 1
                candidate = ESCALATION_ORDER[next_idx]
            self.escalation_index = next_idx
            self.state = candidate
        else:
            self.state = RecoveryState.QUARANTINED

        if self.state == RecoveryState.QUARANTINED:
            self.is_estimated = True
        self.readmit_passes = 0
        self.history.append(f"escalate:{fault.name}->{self.state.name}")
        return self.state

    def record_health_check(self, passed: bool, required_passes: int = 5) -> RecoveryState:
        """Re-admit a quarantined sensor only after passing consecutive health checks."""
        if self.state not in (RecoveryState.QUARANTINED, RecoveryState.READMIT_PROBATION):
            return self.state
        if passed:
            self.readmit_passes += 1
            self.state = RecoveryState.READMIT_PROBATION
            if self.readmit_passes >= required_passes:
                self.state = RecoveryState.HEALTHY
                self.active_fault = FaultType.NONE
                self.escalation_index = -1
                self.is_estimated = False
                self.uncertainty = 0.0
                self.history.append("readmitted:HEALTHY")
        else:
            self.readmit_passes = 0
            self.state = RecoveryState.QUARANTINED
            self.is_estimated = True
            self.history.append("readmit_failed:QUARANTINED")
        return self.state


def separate_fault_from_structure(
    channel_anomalous: bool,
    neighbour_anomalies: Dict[str, bool],
    min_healthy_neighbours: int = 2,
) -> SeparationVerdict:
    """Separate sensor faults from structural change using neighbour agreement."""
    if not channel_anomalous:
        return SeparationVerdict.NOMINAL
    if len(neighbour_anomalies) < min_healthy_neighbours:
        return SeparationVerdict.UNCERTAIN

    agreeing = sum(1 for v in neighbour_anomalies.values() if v)
    if agreeing >= 1 and agreeing >= len(neighbour_anomalies) / 2:
        return SeparationVerdict.STRUCTURAL_CHANGE
    if agreeing == 0:
        return SeparationVerdict.SENSOR_FAULT
    return SeparationVerdict.UNCERTAIN


def run_demo() -> None:
    ch = ChannelStatus(channel_id="S2_Z", node_id="node_2")
    print(f"Initial: {ch.channel_id} state={ch.state.name}")
    verdict = separate_fault_from_structure(
        channel_anomalous=True,
        neighbour_anomalies={"S1_Z": False, "S3_Z": False},
    )
    print(f"Separation verdict: {verdict.name}")
    for _ in range(4):
        state = ch.escalate(FaultType.STUCK, has_valid_reference=False)
        print(f"Escalated -> {state.name} (is_estimated={ch.is_estimated})")
    for i in range(1, 6):
        state = ch.record_health_check(passed=True, required_passes=5)
        print(f"Health check {i}/5 -> {state.name} (is_estimated={ch.is_estimated})")


if __name__ == "__main__":
    run_demo()

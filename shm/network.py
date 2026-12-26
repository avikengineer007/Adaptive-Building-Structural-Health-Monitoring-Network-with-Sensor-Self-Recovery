"""Self-healing ESP-NOW network simulator: buffering, rerouting, and node-loss handling (Stage 5)."""

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional


@dataclass
class SensorPacket:
    node_id: str
    seq: int
    timestamp_ms: float
    accel_xyz: tuple[float, float, float]
    temp_c: float


@dataclass
class NetworkNode:
    node_id: str
    neighbours: List[str]
    alive: bool = True
    direct_gateway_ok: bool = True
    buffer: Deque[SensorPacket] = field(default_factory=lambda: deque(maxlen=500))

    def sample_and_send(
        self,
        packet: SensorPacket,
        nodes: Dict[str, "NetworkNode"],
        gateway_inbox: List[SensorPacket],
    ) -> str:
        """Send directly, reroute via healthy neighbour, or buffer during outage."""
        if not self.alive:
            return "NODE_DEAD"
        if self.direct_gateway_ok:
            self._flush_buffer(gateway_inbox)
            gateway_inbox.append(packet)
            return "DIRECT"
        for nb_id in self.neighbours:
            nb = nodes.get(nb_id)
            if nb and nb.alive and nb.direct_gateway_ok:
                self._flush_buffer(gateway_inbox)
                gateway_inbox.append(packet)
                return f"REROUTED:{nb_id}"
        self.buffer.append(packet)
        return "BUFFERED"

    def _flush_buffer(self, gateway_inbox: List[SensorPacket]) -> None:
        while self.buffer:
            gateway_inbox.append(self.buffer.popleft())

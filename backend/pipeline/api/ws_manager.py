"""
Sub-Second WebSocket Live Telemetry Connection & Broadcast Manager (US-FS-04).

Manages concurrent dashboard WebSocket clients cleanly:
  - Enforces bounded per-client send timeouts to prevent slow consumers stalling the loop.
  - Prunes dead/disconnected sockets atomically without mutating active iteration lists.
  - Tracks sequence numbers and broadcast latency telemetry metrics.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


class WebSocketBroadcastManager:
    """
    Thread-safe / asyncio-safe WebSocket connection manager with fan-out isolation.
    """

    def __init__(self, send_timeout_sec: float = 1.5) -> None:
        self.send_timeout_sec = send_timeout_sec
        self._clients: List[Any] = []
        self._seq_id: int = 0
        self.last_broadcast_ms: float = 0.0
        self.total_broadcasts: int = 0

    @property
    def client_count(self) -> int:
        return len(self._clients)

    async def connect(self, websocket: Any) -> None:
        await websocket.accept()
        if websocket not in self._clients:
            self._clients.append(websocket)
        logger.debug("WS client connected; active=%d", len(self._clients))

    def disconnect(self, websocket: Any) -> None:
        if websocket in self._clients:
            self._clients.remove(websocket)

    async def broadcast_json(self, payload: Dict[str, Any]) -> int:
        """
        Broadcasts JSON payload with sequence envelope to all connected clients.
        Returns number of clients that successfully received the frame.
        """
        if not self._clients:
            return 0

        t0 = time.perf_counter()
        self._seq_id += 1
        envelope = dict(payload)
        envelope["_seq"] = self._seq_id
        envelope["_server_ts"] = round(time.time(), 3)
        msg = json.dumps(envelope)

        dead_clients = []
        delivered = 0

        async def _send_one(ws: Any) -> None:
            nonlocal delivered
            try:
                await asyncio.wait_for(ws.send_text(msg), timeout=self.send_timeout_sec)
                delivered += 1
            except Exception:
                dead_clients.append(ws)

        await asyncio.gather(*[_send_one(ws) for ws in list(self._clients)], return_exceptions=True)

        for dc in dead_clients:
            self.disconnect(dc)

        self.last_broadcast_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.total_broadcasts += 1
        return delivered

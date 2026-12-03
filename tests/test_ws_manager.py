"""
Unit tests for WebSocketBroadcastManager backpressure and dead-client pruning.
"""

import asyncio
import json
import pytest

from pipeline.api.ws_manager import WebSocketBroadcastManager


class _MockWS:
    def __init__(self, fail_on_send: bool = False) -> None:
        self.fail_on_send = fail_on_send
        self.accepted = False
        self.sent = []

    async def accept(self):
        self.accepted = True

    async def send_text(self, text: str):
        if self.fail_on_send:
            raise ConnectionError("Simulated socket drop")
        self.sent.append(json.loads(text))


def test_broadcast_fanout_and_dead_client_pruning():
    async def _run():
        mgr = WebSocketBroadcastManager(send_timeout_sec=1.0)
        healthy = _MockWS(fail_on_send=False)
        broken = _MockWS(fail_on_send=True)

        await mgr.connect(healthy)
        await mgr.connect(broken)
        assert mgr.client_count == 2

        delivered = await mgr.broadcast_json({"flare_probability": 72.5})
        assert delivered == 1
        assert mgr.client_count == 1
        assert healthy.sent[0]["flare_probability"] == 72.5
        assert healthy.sent[0]["_seq"] == 1
        assert mgr.total_broadcasts == 1

    asyncio.run(_run())

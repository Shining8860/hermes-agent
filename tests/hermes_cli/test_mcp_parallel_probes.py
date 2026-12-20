"""Dashboard refreshes share a loop, not a connection lifetime."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock

from hermes_cli.mcp_config import _probe_single_server
from tools.mcp import manager


def test_first_completed_probe_does_not_cancel_other_probes(monkeypatch):
    ready = asyncio.Barrier(3)
    release = asyncio.Event()
    loops = []

    async def connect(name, config):
        loops.append(asyncio.get_running_loop())
        await ready.wait()
        if name != "fast":
            await release.wait()
        return SimpleNamespace(_tools=[SimpleNamespace(name=name)], shutdown=AsyncMock())

    monkeypatch.setattr(manager, "_connect_server", connect)
    with ThreadPoolExecutor(max_workers=3) as pool:
        names = ("fast", "slow", "other")
        probes = [pool.submit(_probe_single_server, n, {"command": "fixture"}, connect_timeout=5) for n in names]
        assert probes[0].result(timeout=10) == [("fast", "")]
        if not loops[0].is_closed():
            loops[0].call_soon_threadsafe(release.set)
        assert [p.result(timeout=10) for p in probes] == [[(n, "")] for n in names]
    assert all(loop.is_closed() for loop in loops)

import asyncio
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chat_server.analyzers import LexiconAnalyzer
from chat_server.server import ChatServer


@pytest.fixture()
def server_port():
    """Run the chat server on a background thread loop (sync tests use asyncio.run clients)."""
    srv = ChatServer(analyzer=LexiconAnalyzer(), port=0)
    loop = asyncio.new_event_loop()
    ready = threading.Event()
    port_holder = {}

    async def _start():
        await srv.start()
        port_holder["port"] = srv._server.sockets[0].getsockname()[1]
        ready.set()
        await asyncio.Event().wait()

    thread = threading.Thread(target=lambda: loop.run_until_complete(_start()), daemon=True)
    thread.start()
    assert ready.wait(timeout=10)
    yield port_holder["port"]
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5)

"""Integration tests over real asyncio TCP (ephemeral ports, lexicon analyzer)."""
import asyncio
import json

import pytest

from chat_server.analyzers import LexiconAnalyzer
from chat_server.client import ChatClient


@pytest.fixture()
def server(server_port):
    class _S: pass
    s = _S(); s.port = server_port
    return s


def run(coro):
    return asyncio.run(coro)


async def _two_clients(port):
    a, b = ChatClient(), ChatClient()
    wa = await a.connect("127.0.0.1", port, "ada")
    # b's login triggers a join broadcast to a; read it on a after b connects
    wb = await b.connect("127.0.0.1", port, "bob")
    return a, b, wa, wb


def test_lexicon_sentiment():
    az = LexiconAnalyzer()
    assert az.analyze("I love this wonderful day")["label"] == "POSITIVE"
    assert az.analyze("terrible awful worst")["label"] == "NEGATIVE"
    assert az.analyze("the meeting is at noon")["label"] == "NEUTRAL"


def test_login_welcome_and_join_notification(server):
    async def scenario():
        a, b, wa, _wb = await _two_clients(server.port)
        assert "Welcome, ada" in wa["message"]
        join = await a.recv()  # bob joined (previously dropped by broadcast filter!)
        assert "bob has joined" in join["message"]
        await a.close(); await b.close()
    run(scenario())


def test_chat_broadcast_with_sentiment_and_leave_notice(server):
    async def scenario():
        a, b, _wa, _wb = await _two_clients(server.port)
        await a.recv()  # drain bob-joined on a
        await b.send_chat("I love this great day")
        got = await a.recv()
        assert got["type"] == "chat_message" and got["username"] == "bob"
        assert got["sentiment"]["label"] == "POSITIVE"
        sender_copy = await b.recv()
        assert sender_copy["username"] == "bob"
        await b.close()
        await asyncio.sleep(0.2)
        leave = await a.recv()
        assert "bob has left" in leave["message"]  # username captured before removal (bugfix)
        await a.close()
    run(scenario())


def test_duplicate_and_invalid_usernames_rejected(server):
    async def scenario():
        a = ChatClient()
        await a.connect("127.0.0.1", server.port, "ada")
        b = ChatClient()
        r = await b.connect("127.0.0.1", server.port, "ada")
        assert "already taken" in r["message"]
        c = ChatClient()
        r2 = await c.connect("127.0.0.1", server.port, "bad name!")
        assert "Invalid username" in r2["message"]
        await a.close(); await b.close(); await c.close()
    run(scenario())


def test_malformed_json_gets_error_not_crash(server):
    async def scenario():
        reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
        writer.write(b"not json\n"); await writer.drain()
        line = await reader.readline()
        assert json.loads(line)["type"] == "error"
        writer.close(); await writer.wait_closed()
    run(scenario())

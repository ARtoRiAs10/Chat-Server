"""BDD scenarios mirroring tests/bdd/chat_server.feature (single-loop client flows)."""
import asyncio

import pytest
from pytest_bdd import given, parsers, scenario, then, when

from chat_server.client import ChatClient


@pytest.fixture()
def state(server_port):
    return {"port": server_port}


@scenario("chat_server.feature", "Join notification reaches existing members")
def test_join(): pass


@scenario("chat_server.feature", "Chat message carries sentiment")
def test_sentiment(): pass


@scenario("chat_server.feature", "Leave notification names the leaver")
def test_leave(): pass


@given("ada is already in the room")
def given_ada(state):
    state["ada_name"] = "ada"


@given("ada and bob in the room")
def given_both(state):
    state["both"] = True


@when(parsers.parse("bob logs in"))
def when_bob(state):
    async def go():
        a, b = ChatClient(), ChatClient()
        await a.connect("127.0.0.1", state["port"], "ada")
        await b.connect("127.0.0.1", state["port"], "bob")
        state["join_notice"] = await a.recv()
        await a.close(); await b.close()
    asyncio.run(go())


@when(parsers.parse('bob sends "{text}"'))
def when_send(state, text):
    async def go():
        a, b = ChatClient(), ChatClient()
        await a.connect("127.0.0.1", state["port"], "ada")
        await b.connect("127.0.0.1", state["port"], "bob")
        await a.recv()
        await b.send_chat(text)
        state["got"] = await a.recv()
        await a.close(); await b.close()
    asyncio.run(go())


@when("bob disconnects")
def when_leave(state):
    async def go():
        a, b = ChatClient(), ChatClient()
        await a.connect("127.0.0.1", state["port"], "ada")
        await b.connect("127.0.0.1", state["port"], "bob")
        await a.recv()
        await b.close()
        await asyncio.sleep(0.2)
        state["leave"] = await a.recv()
        await a.close()
    asyncio.run(go())


@then("ada receives a bob-joined notification")
def then_join(state):
    assert "bob has joined" in state["join_notice"]["message"]


@then("ada receives it labelled POSITIVE")
def then_pos(state):
    assert state["got"]["sentiment"]["label"] == "POSITIVE"


@then(parsers.parse('ada receives "{text}"'))
def then_leave(state, text):
    assert text in state["leave"]["message"]

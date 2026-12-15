"""Benchmarks — lexicon analysis latency + server broadcast round-trip (loopback).
Run: PYTHONPATH=src python benchmarks/bench.py"""
import asyncio
import sys
import timeit
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chat_server.analyzers import LexiconAnalyzer
from chat_server.client import ChatClient
from chat_server.server import ChatServer

az = LexiconAnalyzer()
msg = "I love this wonderful day, it is great and fantastic"
n = 5000
dt = timeit.timeit(lambda: az.analyze(msg), number=n)
print(f"lexicon analyze: {dt/n*1e6:.1f} us/msg")


async def roundtrip():
    srv = ChatServer(analyzer=az, port=0)
    await srv.start()
    port = srv._server.sockets[0].getsockname()[1]
    a, b = ChatClient(), ChatClient()
    await a.connect("127.0.0.1", port, "ada")
    await b.connect("127.0.0.1", port, "bob")
    await a.recv()
    import time
    t0 = time.perf_counter()
    for _ in range(100):
        await b.send_chat(msg)
        await a.recv()
        await b.recv()
    dt = time.perf_counter() - t0
    await a.close(); await b.close(); await srv.stop()
    return dt


dt = asyncio.run(roundtrip())
print(f"broadcast round-trip x100: {dt:.3f}s ({dt/100*1000:.2f} ms/msg)")

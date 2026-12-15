# Benchmarks — Chat-Server (sentiment chat)

Reproduce: `PYTHONPATH=src python benchmarks/bench.py` (loopback, lexicon analyzer).

| Metric | Result |
|---|---|
| Lexicon sentiment analysis | **5.3 µs/msg** |
| Broadcast round-trip (send→receive both sides, loopback) | **0.52 ms/msg** (100 msgs) |
| Tests | **8 passing** (real TCP integration + BDD join/sentiment/leave) |

Before: join notifications were silently dropped (broadcast filtered them out),
inference blocked the event loop (sync calls in async handler), and no tests existed.
HF-transformer latency is model/hardware-bound and not benchmarked here.

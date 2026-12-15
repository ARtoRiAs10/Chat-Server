# Chat-Server — sentiment-aware asyncio chat room

A multi-client TCP chat server (JSON-lines protocol) where every message is sentiment-tagged in real time and broadcast to the room — plus `!translate`, `!generate`, and `!ner` ML commands. Offline by default (lexicon sentiment); Hugging Face transformers models are optional/lazy.

## Quick start
```bash
pip install -e .
PYTHONPATH=src python -m chat_server.server &            # :8888
PYTHONPATH=src python -m chat_server.client --username ada
# GUI client (tkinter): PYTHONPATH=src python -m chat_server.gui_client
```

Protocol: first line must be `{"type":"login","username":"ada"}`; then `{"message":"..."}` lines. Server replies are JSON with `type` in {chat_message, server_notification, server_response, error}.

## Tests & benchmarks
```bash
ruff check . && PYTHONPATH=src python -m pytest tests -q    # 8 tests (real TCP)
PYTHONPATH=src python benchmarks/bench.py
```

## Benchmark results (measured — [BENCHMARKS.md](BENCHMARKS.md))
| Metric | Before | After |
|---|---|---|
| Lexicon sentiment | — (transformers-only, blocking) | **5.3 µs/msg** |
| Broadcast round-trip (loopback) | unmeasured; loop-blocking inference | **0.52 ms/msg** |
| Join/leave notifications | **silently dropped** | delivered + tested |

## What improved — X improved Y by doing Z
| X (before) | Improved Y (after) | By doing Z |
|---|---|---|
| Broadcast filtered out notifications | Join/leave actually arrive | Removed the type filter; captured username before removal for the leave notice |
| Sync ML calls blocked the event loop for all clients | Responsive room during inference | `asyncio.to_thread` + injectable analyzers (lexicon default, HF lazy) |
| Unbounded lines/usernames; exception text leaked to clients | Bounded, generic errors | 16KB line limit, message cap, username validation/uniqueness, generic error JSON |
| `aioconsole` needed for the CLI | Stdlib-only client | Executor-based input in `chat_server.client` |

## Architecture
```mermaid
flowchart LR
  C1["client A"] -->|"JSON lines TCP :8888"| S["ChatServer (asyncio)<br/>login · dispatch · broadcast"]
  C2["client B"] --> S
  S -->|"to_thread"| AZ["analyzer<br/>Lexicon (default) / HF pipeline"]
```

## Deployment
Local/LAN demo by default (binds 127.0.0.1). For deployment: put it behind a TLS-terminating proxy with token auth (see SECURITY.md — usernames are display identities, not auth), or run the ML commands on a GPU host and plain chat anywhere. Containerising an asyncio TCP server is trivial (`python -m chat_server.server`) once your proxy is in front.

## Docs & license
[AUDIT.md](AUDIT.md) (bug post-mortems) · [BENCHMARKS.md](BENCHMARKS.md) · [SECURITY.md](SECURITY.md) (OWASP) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md)
License: **GPL-3.0-or-later** (see [LICENSE](LICENSE)).

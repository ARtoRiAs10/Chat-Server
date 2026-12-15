# AUDIT — Chat-Server (SKILL.md Phase 0; Module B: realtime service)

Detected: **asyncio multi-client chat server** with sentiment analysis (+ !translate/!generate/!ner ML commands) and CLI/GUI clients.

## Findings closed
- **Join/leave notifications never delivered**: `broadcast()` returned early unless `type == "chat_message"`, so every `server_notification` (join/leave) was dropped. Fixed: broadcast delivers all message types.
- **Leave message lost the username**: the `finally` block deleted the client then read `clients.get(writer, 'A user')` — always "A user". Username is now captured and used after removal (also `del` could KeyError after broadcast pruning — now `pop(..., None)`).
- **Event loop blocked by ML inference**: sync transformers calls ran in the async handler, stalling every client. Inference now runs via `asyncio.to_thread`; analyzers are injectable (`LexiconAnalyzer` offline default, `HFAnalyzer` lazy optional).
- **Unbounded inputs**: `readline()` had no limit, usernames/messages unbounded, duplicates allowed. Added StreamReader line limit (16 KB), message cap, username regex + uniqueness (422-style error JSON), malformed-JSON handling per-message instead of connection death.
- **Error leakage**: generic exception text was sent to clients (`f"An internal server error occurred: {e}"`). Now generic messages; details stay server-side.
- **Model-load race**: lazy `get_model` dict had no lock — concurrent first messages could double-load. Superseded by injectable analyzers loaded once at startup (HF path loads lazily behind a lock-free single init in thread).
- Client dropped the `aioconsole` dependency (stdlib executor input); GUI client relocated into the package.

Gates: ruff ✓ | pytest 8 ✓ (real TCP: join, sentiment broadcast, leave, duplicate/invalid usernames, malformed JSON, BDD) | bench ✓

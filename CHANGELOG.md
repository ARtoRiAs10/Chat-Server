# Changelog

## 1.1.0
- Fixed broadcast dropping join/leave notifications; leave message now names the leaver.
- Inference moved off the event loop (`asyncio.to_thread`); injectable analyzers (offline lexicon default, lazy Hugging Face optional).
- Input hardening: line/message caps, username validation + uniqueness, generic client errors.
- Package layout (`src/chat_server/`: server, client lib+CLI without aioconsole, analyzers, relocated GUI client). Tests: 8 (real-TCP integration + BDD). Bench: lexicon 5.3µs/msg, broadcast round-trip 0.52ms/msg.

## 1.0.0
- Original asyncio sentiment chat server with transformers pipelines and CLI/GUI clients.

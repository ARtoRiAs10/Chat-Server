# Contributing

```bash
pip install -e . -r requirements-dev.txt
ruff check . && PYTHONPATH=src python -m pytest tests -q
PYTHONPATH=src python -m chat_server.server &     # :8888
PYTHONPATH=src python -m chat_server.client --username ada
```

Rules: never call ML models directly in handlers (use `asyncio.to_thread`); keep protocol JSON lines backward-compatible. GPL-3.0-or-later.

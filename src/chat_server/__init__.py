"""Sentiment-aware asyncio chat server.

Analyzers are injectable: LexiconAnalyzer (default, offline, deterministic) or
HFAnalyzer (transformers pipeline, lazily loaded, run in a thread so inference
never blocks the event loop).
"""
__version__="1.0.0"

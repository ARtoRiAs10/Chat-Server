"""Sentiment analyzers behind one interface: analyze(text) -> {label, score}."""
import re

POSITIVE = {"love", "great", "happy", "excellent", "amazing", "good", "wonderful", "best", "like", "enjoy", "fantastic", "win"}
NEGATIVE = {"hate", "terrible", "awful", "bad", "sad", "worst", "angry", "horrible", "broken", "fail", "lose"}


class LexiconAnalyzer:
    """Deterministic lexicon sentiment (offline default). Score = share of polar words."""

    def analyze(self, text: str) -> dict:
        words = re.findall(r"[a-z']+", text.lower())
        pos = sum(1 for w in words if w in POSITIVE)
        neg = sum(1 for w in words if w in NEGATIVE)
        if pos == 0 and neg == 0:
            return {"label": "NEUTRAL", "score": 0.5}
        if pos > neg:
            return {"label": "POSITIVE", "score": round(pos / (pos + neg), 2)}
        if neg > pos:
            return {"label": "NEGATIVE", "score": round(neg / (pos + neg), 2)}
        return {"label": "NEUTRAL", "score": 0.5}


class HFAnalyzer:
    """Hugging Face pipeline analyzer (lazy load; requires transformers+torch)."""

    def __init__(self, model_id="distilbert-base-uncased-finetuned-sst-2-english"):
        self.model_id = model_id
        self._pipe = None

    def _load(self):
        if self._pipe is None:
            from transformers import pipeline

            self._pipe = pipeline("sentiment-analysis", model=self.model_id)
        return self._pipe

    def analyze(self, text: str) -> dict:
        out = self._load()(text[:2000])[0]
        return {"label": out["label"], "score": round(float(out["score"]), 2)}

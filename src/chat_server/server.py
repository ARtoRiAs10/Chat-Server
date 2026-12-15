"""Asyncio chat server (JSON lines protocol — see README).

Fixes vs the original script:
- broadcast() actually delivers notifications (previously filtered to chat_message only,
  so join/leave notices silently vanished).
- leave notice uses the username captured before removal (previously read after `del`).
- inference runs in asyncio.to_thread (previously blocked the event loop for everyone).
- bounded inputs: line length (StreamReader limit), username validation + uniqueness,
  message length cap; internal errors are generic (no exception text leaked to clients).
- model/command analyzers are injectable (default: offline lexicon; !translate/!generate/!ner
  kept behind optional lazy transformers loaders, failing with a clean error offline).
"""
import asyncio
import json
import re
from datetime import datetime

from .analyzers import LexiconAnalyzer

MAX_LINE = 16384
MAX_MESSAGE = 2000
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,24}$")


class ChatServer:
    def __init__(self, analyzer=None, host="127.0.0.1", port=8888, max_line=MAX_LINE):
        self.analyzer = analyzer or LexiconAnalyzer()
        self.host, self.port, self.max_line = host, port, max_line
        self.clients: dict[asyncio.StreamWriter, str] = {}
        self._server = None

    async def _send(self, writer, message: dict):
        try:
            writer.write((json.dumps(message) + "\n").encode())
            await writer.drain()
            return True
        except (ConnectionError, OSError):
            self.clients.pop(writer, None)
            return False

    async def broadcast(self, message: dict, sender=None):
        for writer in list(self.clients):
            if writer is not sender:
                await self._send(writer, message)

    async def handle_client(self, reader, writer):
        writer.get_extra_info("peername")
        username = None
        try:
            try:
                login_data = await reader.readline()
                login_info = json.loads(login_data.decode())
            except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
                await self._send(writer, {"type": "error", "message": "Invalid login. Send JSON {\"type\":\"login\",\"username\":\"name\"}"})
                return
            candidate = str(login_info.get("username", ""))
            if login_info.get("type") != "login" or not USERNAME_RE.match(candidate):
                await self._send(writer, {"type": "error", "message": "Invalid username (1-24 chars: letters, digits, _ . -)"})
                return
            if candidate in self.clients.values():
                await self._send(writer, {"type": "error", "message": "Username already taken"})
                return
            username = candidate
            self.clients[writer] = username
            await self._send(writer, {"type": "server_notification", "message": f"Welcome, {username}! You are connected to the ML Chat Hub."})
            await self.broadcast({"type": "server_notification", "message": f"--- {username} has joined the chat ---"}, sender=writer)

            while True:
                data = await reader.readline()
                if not data:
                    break
                if len(data) > MAX_MESSAGE + 64:
                    await self._send(writer, {"type": "error", "message": "Message too long"})
                    continue
                try:
                    request = json.loads(data.decode())
                except (json.JSONDecodeError, UnicodeDecodeError):
                    await self._send(writer, {"type": "error", "message": "Received malformed JSON."})
                    continue
                message_text = str(request.get("message", "")).strip()
                if not message_text:
                    continue
                if message_text.startswith("!"):
                    await self._handle_command(writer, username, message_text)
                    continue
                try:
                    sentiment = await asyncio.to_thread(self.analyzer.analyze, message_text)
                except Exception:  # noqa: BLE001 - GUI/room must survive; error shown/logged locally  # noqa: BLE001 - optional ML commands must fail clean, never crash the room
                    await self._send(writer, {"type": "error", "message": "Sentiment analysis unavailable"})
                    continue
                response = {"type": "chat_message", "timestamp": datetime.now().isoformat(),
                            "username": username, "message": message_text, "sentiment": sentiment}
                await self._send(writer, response)
                await self.broadcast(response, sender=writer)
        except (ConnectionError, OSError, asyncio.CancelledError):
            pass
        finally:
            if username is not None:
                self.clients.pop(writer, None)
                try:
                    writer.close()
                    await writer.wait_closed()
                except Exception:  # noqa: BLE001,S110 - disconnect close failures are harmless
                    pass
                await self.broadcast({"type": "server_notification",
                                      "message": f"--- {username} has left the chat ---"}, sender=writer)

    async def _handle_command(self, writer, username, text):
        """Optional ML commands — lazily loaded transformers pipelines; clean error offline."""
        base = {"timestamp": datetime.now().isoformat(), "username": username, "type": "server_response"}
        try:
            if text.startswith("!translate"):
                parts = text.split(" ", 2)
                if len(parts) < 3:
                    await self._send(writer, {**base, "type": "error", "message": "Usage: !translate <lang_code> <text>"}); return
                lang, to_translate = parts[1], parts[2]
                def _tr():
                    from transformers import pipeline
                    return pipeline("translation", model=f"Helsinki-NLP/opus-mt-en-{lang}")(to_translate)[0]["translation_text"]
                result = await asyncio.to_thread(_tr)
                await self._send(writer, {**base, "message": f"Translation (en->{lang}): {result}"})
            elif text.startswith("!generate"):
                prompt = text.replace("!generate", "", 1).strip()
                if not prompt:
                    await self._send(writer, {**base, "type": "error", "message": "Usage: !generate <your prompt>"}); return
                def _gen():
                    from transformers import pipeline
                    return pipeline("text-generation", model="distilgpt2")(prompt, max_length=50)[0]["generated_text"]
                result = await asyncio.to_thread(_gen)
                await self._send(writer, {**base, "message": f"Generated Text: {result}"})
            elif text.startswith("!ner"):
                snippet = text.replace("!ner", "", 1).strip()
                if not snippet:
                    await self._send(writer, {**base, "type": "error", "message": "Usage: !ner <your text>"}); return
                def _ner():
                    from transformers import pipeline
                    return pipeline("ner", model="dbmdz/bert-large-cased-finetuned-conll03-english", aggregation_strategy="simple")
                entities = await asyncio.to_thread(lambda: _ner()(snippet))
                found = ", ".join(f"{e['word']} ({e['entity_group']})" for e in entities if e.get("score", 0) > 0.85) or "No entities found."
                await self._send(writer, {**base, "message": f"Entities Found: {found}"})
            else:
                await self._send(writer, {**base, "type": "error", "message": "Unknown command. Try !translate, !generate or !ner"})
        except Exception:  # noqa: BLE001 - GUI/room must survive; error shown/logged locally  # noqa: BLE001 - optional ML commands must fail clean, never crash the room
            await self._send(writer, {**base, "type": "error", "message": "That ML command is unavailable on this server (install transformers + model, or use plain chat)"})

    async def start(self):
        self._server = await asyncio.start_server(self.handle_client, self.host, self.port, limit=self.max_line)
        return self._server

    async def serve_forever(self):
        async with await self.start() as server:
            print(f"Serving on {server.sockets[0].getsockname()}")
            await server.serve_forever()

    async def stop(self):
        if self._server:
            self._server.close()
            await self._server.wait_closed()


async def main():
    await ChatServer().serve_forever()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nServer shutting down.")

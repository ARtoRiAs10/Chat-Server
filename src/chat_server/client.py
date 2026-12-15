"""Async chat client library + CLI (no aioconsole dependency).

Library: ChatClient.connect/login/send/recv.
CLI: python -m chat_server.client --username ada   (raw terminal input via executor)
"""
import argparse
import asyncio
import json


class ChatClient:
    def __init__(self):
        self.reader = self.writer = None
        self.username = None

    async def connect(self, host="127.0.0.1", port=8888, username="user"):
        self.reader, self.writer = await asyncio.open_connection(host, port, limit=65536)
        self.username = username
        await self.send_raw({"type": "login", "username": username})
        first = await self.recv()
        return first  # welcome or error JSON

    async def send_raw(self, obj: dict):
        self.writer.write((json.dumps(obj) + "\n").encode())
        await self.writer.drain()

    async def send_chat(self, text: str):
        await self.send_raw({"message": text})

    async def recv(self):
        line = await self.reader.readline()
        if not line:
            raise ConnectionError("server closed connection")
        return json.loads(line.decode())

    async def close(self):
        if self.writer:
            self.writer.close()
            await self.writer.wait_closed()


async def _cli(username, host, port):
    client = ChatClient()
    print(await client.connect(host, port, username))

    async def receiver():
        try:
            while True:
                print(await client.recv())
        except (ConnectionError, asyncio.CancelledError):
            pass

    loop = asyncio.get_running_loop()
    task = asyncio.create_task(receiver())
    try:
        while True:
            line = await loop.run_in_executor(None, input, f"You ({username}): ")
            if line.strip().lower() == "exit":
                break
            await client.send_chat(line)
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        task.cancel()
        await client.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--username", default="user")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8888)
    args = ap.parse_args(argv)
    asyncio.run(_cli(args.username, args.host, args.port))


if __name__ == "__main__":
    main()

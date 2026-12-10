"""Client WebSocket minimal pour Music Assistant (API du serveur, port 8095).

Après le message d'accueil du serveur, `auth` avec un jeton longue durée, puis des
commandes `{message_id, command, args}`. Les longues listes arrivent en plusieurs
réponses `partial`, à recoller. Les événements (sans message_id) sont ignorés ici.
"""
import itertools
import json

from websockets.sync.client import connect


class MusicAssistant:
    def __init__(self, url: str, token: str):
        self.ws = connect(url, max_size=None, open_timeout=10)
        self.server = json.loads(self.ws.recv())
        self.ids = itertools.count(1)
        self.call("auth", token=token)

    def call(self, command: str, **args):
        mid = str(next(self.ids))
        self.ws.send(json.dumps({"message_id": mid, "command": command, "args": args}))
        acc = []
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("message_id") != mid:
                continue
            if "error_code" in msg or "error" in msg:
                raise RuntimeError(f"{command} : {msg.get('details') or msg.get('error') or msg}")
            if msg.get("partial"):
                acc.extend(msg.get("result") or [])
                continue
            res = msg.get("result")
            return acc + res if acc and isinstance(res, list) else res

    def close(self):
        self.ws.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

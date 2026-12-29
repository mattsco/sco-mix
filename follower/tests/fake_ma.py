"""Faux Music Assistant : un vrai serveur websocket, une file en mémoire, et des pannes à la demande.

Il ne connaît que les commandes dont le suiveur se sert, et n'imite que ce dont les tests ont besoin :

- `fail[commande] = n` : les n prochains appels répondent une erreur, sans rien faire ;
- `delay[commande] = [s, …]` : les prochains appels sont exécutés, mais leur réponse part s secondes plus tard ;
- quand le flux (re)part (`start`, `seek`), le suivant de la file est aussitôt transmis au lecteur
  (`index_in_buffer`), et ne se déplace plus : c'est le comportement décrit dans follower/README.md (« Deux
  morceaux d'avance »). `sent` garde les morceaux ainsi transmis. À confirmer sur un vrai Music Assistant.
"""
import asyncio
import contextlib
import itertools
import json
import time
from collections import defaultdict

from websockets.asyncio.server import serve


class FakeMA:
    def __init__(self, files, playing=0, crossfade=True, buffered=False):
        self.ids = itertools.count(1)
        self.items = [self.item(f) for f in files]
        self.cur, self.crossfade, self.buffer = playing, crossfade, playing + 1 if buffered else playing
        self.state, self.started = "playing", time.time()
        self.fail, self.delay = defaultdict(int), defaultdict(list)
        self.calls, self.sent, self.seeks, self.clients, self.connections = [], [], [], set(), 0

    # ---- la file ----
    def item(self, f):
        f = f.rsplit("/", 1)[-1]
        return {"queue_item_id": f"q{next(self.ids)}", "name": f, "duration": 300,
                "media_item": {"uri": f"library://track/{f}", "provider_mappings": [{"item_id": f"dossier/{f}"}]}}

    def names(self):
        return [it["name"] for it in self.items]

    def upcoming(self, n=2):
        return self.names()[self.cur + 1:self.cur + 1 + n]

    def queue(self):
        at = lambda i: self.items[i] if 0 <= i < len(self.items) else None
        return {"queue_id": "salle", "display_name": "Salle", "available": True, "state": self.state,
                "current_index": self.cur, "index_in_buffer": self.buffer, "current_item": at(self.cur),
                "next_item": at(self.cur + 1), "crossfade_enabled": self.crossfade, "repeat_mode": "off",
                "elapsed_time": time.time() - self.started, "elapsed_time_last_updated": time.time()}

    def transmit(self):
        if self.cur + 1 < len(self.items):
            self.buffer = self.cur + 1
            self.sent.append(self.items[self.buffer]["name"])

    async def start(self, index, transmit=False):
        """Un morceau de la file démarre."""
        self.cur, self.started, self.buffer = index, time.time(), index
        if transmit:
            self.transmit()
        await self.event()

    async def event(self):
        msg = json.dumps({"event": "queue_updated", "data": self.queue()})
        for ws in list(self.clients):
            await ws.send(msg)

    # ---- les commandes ----
    def run(self, command, a):
        if command == "auth":
            return True
        if command == "player_queues/all":
            return [self.queue()]
        if command == "player_queues/items":
            return list(self.items)
        if command == "player_queues/crossfade":
            self.crossfade = a["crossfade_enabled"]
        elif command == "player_queues/seek":
            self.seeks.append(a["position"])
            self.started, self.buffer = time.time() - a["position"], self.cur
            self.transmit()
        elif command == "player_queues/play_media":
            new = [self.item(u) for u in (a["media"] if isinstance(a["media"], list) else [a["media"]])]
            if a["option"] == "add":
                self.items += new
            else:
                at = (max(self.cur, self.buffer) if a["option"] == "next" else self.cur) + 1
                self.items[at:at] = new
                if a["option"] == "play":
                    self.cur = self.buffer = at
                    self.started = time.time()
        elif command == "player_queues/move_item":
            i = next(i for i, it in enumerate(self.items) if it["queue_item_id"] == a["queue_item_id"])
            if min(i, i + a["pos_shift"]) <= self.buffer:
                raise RuntimeError("morceau déjà transmis au lecteur")
            self.items.insert(i + a["pos_shift"], self.items.pop(i))
        elif command == "audio_analysis/wave_form":
            return [0.5] * 1800
        else:
            raise RuntimeError(f"commande inconnue : {command}")
        return None

    async def answer(self, ws, m):
        command, reply = m["command"], {"message_id": m["message_id"]}
        self.calls.append(command)
        wait = self.delay[command].pop(0) if self.delay[command] else 0
        try:
            if self.fail[command] > 0:
                self.fail[command] -= 1
                raise RuntimeError(f"panne voulue : {command}")
            reply["result"] = self.run(command, m["args"])
        except Exception as e:
            reply.update(error_code=1, details=str(e))
        if wait:
            await asyncio.sleep(wait)
        with contextlib.suppress(Exception):
            await ws.send(json.dumps(reply))
            if "result" in reply and command.startswith("player_queues/") and command not in ("player_queues/all", "player_queues/items"):
                await self.event()

    async def client(self, ws):
        self.connections += 1
        self.clients.add(ws)
        try:
            await ws.send(json.dumps({"server_version": "faux"}))
            async for raw in ws:
                asyncio.create_task(self.answer(ws, json.loads(raw)))
        finally:
            self.clients.discard(ws)

    @contextlib.asynccontextmanager
    async def serving(self):
        async with serve(self.client, "127.0.0.1", 0) as server:
            self.url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/ws"
            yield self

"""sco-mix follower : fait suivre les routes pré-calculées à la file de Music Assistant.

Quand un lecteur joue un morceau de la table de routes et que son Smart Fade est
actif, le suiveur place en « suivant » un voisin de ce morceau sur le réseau de routes :
le Smart Fade mixe alors deux morceaux voisins sur la carte.

Choix du suivant, sans calcul lourd (la table vient de `sco-mix routes`) :
- avancer sur la route vers le voisin pas encore joué ;
- à une intersection, tirer au sort entre les branches pas encore jouées ;
- au bout d'une route, sauter au morceau non joué le plus proche sur la carte ;
- jamais deux fois le même morceau, jusqu'à ce que tout ait été joué.

Le morceau visé est déplacé s'il est déjà dans la file (move_item), sinon ajouté en
« next » (play_media option=next). Rien n'est fait si le Smart Fade est coupé.

Dépendance unique : websockets. Utilisable tel quel (test) ou dans l'add-on Home Assistant.

    python follower.py --ma-url ws://host:8095/ws --token-file token --table route_table.json [--dry-run]
"""
import argparse
import asyncio
import itertools
import json
import logging
import os
import random
from collections import defaultdict
from pathlib import PurePosixPath

from websockets.asyncio.client import connect

log = logging.getLogger("sco-mix")


def basename(path: str) -> str:
    return PurePosixPath(path.split("://", 1)[-1]).name


class Network:
    """Réseau de routes : morceaux, voisins, routes. Rechargé si le fichier change."""

    def __init__(self, path: str):
        self.path, self.mtime = path, None
        self.reload()

    def reload(self):
        mtime = os.path.getmtime(self.path)
        if mtime == self.mtime:
            return
        t = json.load(open(self.path))
        self.mtime = mtime
        self.uris = t["tracks"]
        self.index = {name: i for i, name in enumerate(t["files"])}
        self.xy = t["xy"]
        self.roads = t["roads"]
        self.adj = defaultdict(set)
        self.on = defaultdict(list)          # morceau → [(route, position)]
        for r, road in enumerate(self.roads):
            for k, v in enumerate(road):
                self.on[v].append((r, k))
                if k:
                    self.adj[v].add(road[k - 1])
                    self.adj[road[k - 1]].add(v)
        log.info("table : %d morceaux, %d routes (%s)", len(self.uris), len(self.roads), t.get("created"))

    def find(self, media_item: dict) -> int | None:
        """Index d'un morceau de Music Assistant, par nom de fichier (URI library:// ou fournisseur)."""
        names = [basename(m.get("item_id", "")) for m in media_item.get("provider_mappings") or []]
        names.append(basename(media_item.get("uri", "")))
        for n in names:
            if n in self.index:
                return self.index[n]
        return None

    def dist(self, a, b):
        (x1, y1), (x2, y2) = self.xy[a], self.xy[b]
        return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5

    def choose(self, cur: int, played: set) -> int | None:
        """Morceau suivant sur le réseau (voir l'en-tête du module)."""
        free = [v for v in self.adj[cur] if v not in played]
        if free:
            # sur une route, un seul voisin libre (la suite) ; à un croisement, tirage au sort
            # entre toutes les branches libres, pour que deux soirées ne se ressemblent pas
            return random.choice(free)
        # bout de route : le morceau non joué le plus proche sur la carte
        rest = [v for v in range(len(self.uris)) if v not in played]
        return min(rest, key=lambda v: self.dist(cur, v)) if rest else None


class Follower:
    def __init__(self, url, token, net: Network, queues: set[str], dry_run: bool, always: bool = False):
        self.url, self.token, self.net, self.queues, self.dry, self.always = url, token, net, queues, dry_run, always
        self.ids = itertools.count(1)
        self.pending: dict[str, asyncio.Future] = {}
        self.state = {}   # queue_id → {"item": queue_item_id traité, "played": set}

    async def call(self, command, **args):
        mid = str(next(self.ids))
        fut = asyncio.get_running_loop().create_future()
        self.pending[mid] = fut
        await self.ws.send(json.dumps({"message_id": mid, "command": command, "args": args}))
        return await asyncio.wait_for(fut, 30)

    async def reader(self):
        acc = defaultdict(list)
        async for raw in self.ws:
            msg = json.loads(raw)
            mid = msg.get("message_id")
            if mid in self.pending:
                if msg.get("partial"):
                    acc[mid].extend(msg.get("result") or [])
                    continue
                fut = self.pending.pop(mid)
                if "error_code" in msg:
                    fut.set_exception(RuntimeError(msg.get("details") or msg))
                else:
                    res = msg.get("result")
                    fut.set_result(acc.pop(mid) + res if mid in acc and isinstance(res, list) else res)
            elif msg.get("event") == "queue_updated":
                asyncio.create_task(self.on_queue(msg.get("data") or {}))

    def wanted(self, q):
        return not self.queues or q["queue_id"] in self.queues or q.get("display_name") in self.queues

    async def on_queue(self, q):
        try:
            await self.handle(q)
        except Exception as e:  # une erreur sur un événement ne doit pas arrêter le suiveur
            log.warning("file %s : %s", q.get("display_name"), e)

    async def handle(self, q):
        if not self.wanted(q) or not (q.get("smart_fades_active") or self.always):
            return
        cur_item = q.get("current_item") or {}
        media = cur_item.get("media_item") or {}
        if not media:
            return
        self.net.reload()
        cur = self.net.find(media)
        st = self.state.setdefault(q["queue_id"], {"item": None, "played": set()})
        if cur is None:                        # hors playlist : on oublie la promenade
            st.update(item=None, played=set())
            return
        if cur_item.get("queue_item_id") == st["item"]:
            return                             # déjà traité pour ce morceau
        st["item"] = cur_item.get("queue_item_id")
        st["played"].add(cur)
        nxt = self.net.choose(cur, st["played"])
        if nxt is None:                        # tout a été joué : on repart
            st["played"] = {cur}
            nxt = self.net.choose(cur, st["played"])
        if nxt is None:
            return
        nxt_media = (q.get("next_item") or {}).get("media_item") or {}
        if nxt_media and self.net.find(nxt_media) == nxt:
            return                             # la file a déjà le bon suivant
        uri, name = self.net.uris[nxt], basename(self.net.uris[nxt])
        if self.dry:
            log.info("[simulation] %s : après %s → %s", q.get("display_name"), basename(self.net.uris[cur]), name)
            return
        # déjà dans la file ? on le déplace juste après le morceau en cours
        items = await self.call("player_queues/items", queue_id=q["queue_id"], limit=5000, offset=0)
        ci = q.get("current_index") or 0
        for idx, it in enumerate(items or []):
            if idx > ci and self.net.find(it.get("media_item") or {}) == nxt:
                if idx != ci + 1:
                    await self.call("player_queues/move_item", queue_id=q["queue_id"],
                                    queue_item_id=it["queue_item_id"], pos_shift=ci + 1 - idx)
                log.info("%s : suivant = %s (déplacé)", q.get("display_name"), name)
                return
        await self.call("player_queues/play_media", queue_id=q["queue_id"], media=uri, option="next")
        log.info("%s : suivant = %s (ajouté)", q.get("display_name"), name)

    async def run(self):
        while True:
            try:
                async with connect(self.url, max_size=None) as ws:
                    self.ws = ws
                    await ws.recv()                                    # message d'accueil du serveur
                    reader = asyncio.create_task(self.reader())
                    await self.call("auth", token=self.token)
                    log.info("connecté à %s%s", self.url, " (simulation)" if self.dry else "")
                    for q in await self.call("player_queues/all"):
                        await self.on_queue(q)
                    await reader
            except Exception as e:
                log.warning("connexion perdue (%s), nouvel essai dans 10 s", e)
            for fut in self.pending.values():
                fut.cancel()
            self.pending.clear()
            await asyncio.sleep(10)


def main():
    ap = argparse.ArgumentParser(description="sco-mix follower")
    ap.add_argument("--ma-url", default=os.environ.get("MA_URL", "ws://localhost:8095/ws"))
    ap.add_argument("--token", default=os.environ.get("MA_TOKEN"))
    ap.add_argument("--token-file")
    ap.add_argument("--table", default=os.environ.get("ROUTE_TABLE", "/share/sco-mix/route_table.json"))
    ap.add_argument("--queue", action="append", default=[], help="queue_id ou nom du lecteur (défaut : tous)")
    ap.add_argument("--dry-run", action="store_true", help="annoncer les choix sans toucher à la file")
    ap.add_argument("--always", action="store_true", help="suivre même sans Smart Fade (tests)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    token = a.token or (open(a.token_file).read().strip() if a.token_file else None)
    if not token:
        raise SystemExit("Jeton Music Assistant manquant (--token, --token-file ou MA_TOKEN).")
    queues = set(a.queue) | {q for q in os.environ.get("QUEUES", "").split(",") if q}
    asyncio.run(Follower(a.ma_url, token, Network(a.table), queues, a.dry_run, a.always).run())


if __name__ == "__main__":
    main()

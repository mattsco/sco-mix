"""sco-mix follower : fait suivre les routes pré-calculées à la file de Music Assistant.

Quand la file d'un lecteur est une playlist cartographiée (au moins 20 morceaux, dont 95 %
dans la table de routes), ou une courte file lancée depuis un morceau d'une playlist
cartographiée (tous ses morceaux dans la table : « lancer un morceau » suffit), le suiveur place en « suivant » un voisin du morceau en cours sur
le réseau de routes : le fondu enchaîné (Smart Fades s'il est installé) mixe alors deux
morceaux voisins sur la carte. Les autres files (réveil, radio, autres playlists) ne sont
jamais touchées. Avec --manage-crossfade, il allume le fondu sur les files cartographiées
et le coupe quand on passe à autre chose, s'il l'avait allumé lui-même.

Choix du suivant, sans calcul lourd (la table vient de `sco-mix routes`) :
- avancer sur la route vers le voisin pas encore joué ;
- à une intersection, tirer au sort entre les branches pas encore jouées ;
- au bout d'une route, sauter au morceau non joué le plus proche sur la carte ;
- jamais deux fois le même morceau : une fois tout joué, la file s'arrête comme d'habitude,
  sauf en répétition « all » où l'on repart sur le réseau.

Le morceau visé est déplacé s'il est plus loin dans la file (move_item), sinon ajouté en
« next » (play_media option=next). « Déjà joué » = ce qui précède le morceau en cours
dans la file : l'état survit à un redémarrage du suiveur.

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
        self.playlist = t.get("playlist") or os.path.basename(self.path)
        self.uris = t["tracks"]
        self.index = {name: i for i, name in enumerate(t["files"])}
        self.xy = t["xy"]
        self.roads = t["roads"]
        self.min_items = t.get("min_items")  # une petite playlist (jeu de test) peut abaisser le seuil de 20
        self.adj = defaultdict(set)
        self.on = defaultdict(list)          # morceau → [(route, position)]
        for r, road in enumerate(self.roads):
            for k, v in enumerate(road):
                self.on[v].append((r, k))
                if k:
                    self.adj[v].add(road[k - 1])
                    self.adj[road[k - 1]].add(v)
        log.info("table « %s » : %d morceaux, %d routes (%s)", self.playlist, len(self.uris), len(self.roads), t.get("created"))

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


class Tables:
    """Toutes les tables de routes : un fichier .json, ou un dossier de fichiers .json (une par playlist)."""

    def __init__(self, path: str):
        self.path, self.nets = path, {}
        self.reload()

    def reload(self):
        if os.path.isdir(self.path):   # /share/sco-mix/<slug>.json, ou data/playlists/<slug>/route_table.json en local
            files = sorted(os.path.join(d, f) for d, _, fs in os.walk(self.path) for f in fs
                           if f.endswith(".json") and not f.endswith(".tmp"))
        else:
            files = [self.path]
        for f in set(self.nets) - set(files):
            log.info("table retirée : %s", f)
            del self.nets[f]
        for f in files:
            try:
                if f in self.nets:
                    self.nets[f].reload()
                else:
                    self.nets[f] = Network(f)
            except (OSError, ValueError, KeyError) as e:   # fichier en cours d'écriture ou abîmé
                log.warning("table illisible %s : %s", f, e)

    def best(self, items, min_items, min_share):
        """La table qui couvre la file (au moins min_share de ses morceaux), ou None."""
        best, score = None, 0.0
        for net in self.nets.values():
            if len(items) < (net.min_items or min_items):
                continue
            share = sum(net.find(it.get("media_item") or {}) is not None for it in items) / len(items)
            if share > score:
                best, score = net, share
        return best if score >= min_share else None

    def owner(self, media_item):
        """La table qui contient ce morceau (la plus grande s'il est dans plusieurs), ou None."""
        for net in sorted(self.nets.values(), key=lambda n: -len(n.uris)):
            if net.find(media_item) is not None:
                return net
        return None

    def seed(self, items):
        """Une courte file dont tous les morceaux sont dans une table (on a lancé un morceau) : cette table.

        Si le morceau est dans plusieurs tables, la plus grande l'emporte."""
        if not items:
            return None
        for net in sorted(self.nets.values(), key=lambda n: -len(n.uris)):
            if all(net.find(it.get("media_item") or {}) is not None for it in items):
                return net
        return None


class Follower:
    def __init__(self, url, token, tables: Tables, queues: set[str], dry_run: bool, always: bool = False,
                 manage_crossfade: bool = False, min_share: float = 0.95):
        self.url, self.token, self.tables, self.queues, self.dry, self.always = url, token, tables, queues, dry_run, always
        self.manage_cf, self.min_share, self.min_items = manage_crossfade, min_share, 20
        self.locks: dict[str, asyncio.Lock] = {}
        self.latest: dict[str, dict] = {}
        # files dont le suiveur a allumé le fondu : gardé sur disque (/data dans l'add-on), sinon un
        # redémarrage oublierait de le couper quand on repasse sur une playlist non cartographiée
        self.state_file = os.environ.get("STATE_FILE") or ("/data/state.json" if os.path.isdir("/data") else "")
        self.cf_by_us: set[str] = set()
        if self.state_file and os.path.exists(self.state_file):
            try:
                self.cf_by_us = set(json.load(open(self.state_file)).get("crossfade_by_us", []))
            except (OSError, ValueError):
                pass
        self.ids = itertools.count(1)
        self.pending: dict[str, asyncio.Future] = {}
        self.state = {}   # queue_id → {"item": queue_item_id traité, "items_key": signature de la file, "routed": bool}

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
        if not self.wanted(q):
            return
        lock = self.locks.setdefault(q["queue_id"], asyncio.Lock())
        if lock.locked():          # rafale d'événements : on traite le dernier état une fois le précédent fini
            self.latest[q["queue_id"]] = q
            return
        async with lock:
            while q is not None:
                try:
                    await self.handle(q)
                except Exception as e:  # une erreur sur un événement ne doit pas arrêter le suiveur
                    log.warning("file %s : %s", q.get("display_name"), e)
                q = self.latest.pop(q["queue_id"], None)

    async def set_crossfade(self, q, on: bool):
        """Fondu enchaîné seulement sur les playlists cartographiées (si --manage-crossfade)."""
        if not self.manage_cf or bool(q.get("crossfade_enabled")) == on:
            return
        if not on and q["queue_id"] not in self.cf_by_us:
            return                 # allumé par quelqu'un d'autre : on n'y touche pas
        if self.dry:
            log.info("[simulation] %s : fondu %s", q.get("display_name"), "activé" if on else "coupé")
            return
        await self.call("player_queues/crossfade", queue_id=q["queue_id"], crossfade_enabled=on)
        (self.cf_by_us.add if on else self.cf_by_us.discard)(q["queue_id"])
        if self.state_file:
            with open(self.state_file, "w") as f:
                json.dump({"crossfade_by_us": sorted(self.cf_by_us)}, f)
        log.info("%s : fondu %s", q.get("display_name"), "activé" if on else "coupé")

    async def handle(self, q):
        qid = q["queue_id"]
        cur_item = q.get("current_item") or {}
        media = cur_item.get("media_item") or {}
        st = self.state.setdefault(qid, {"item": None, "items_key": None, "routed": False, "net": None,
                                         "chosen": None, "fixes": 0})
        if not media:
            return
        if cur_item.get("queue_item_id") == st["item"]:
            # morceau déjà traité ; mais si la file a été rebrassée après coup (shuffle_set juste après
            # le lancement, par exemple), le suivant choisi n'est plus en place : on le remet, 3 fois au plus
            net, chosen = st.get("net"), st.get("chosen")
            if net is None or chosen is None or st.get("fixes", 0) >= 3 or self.dry:
                return
            if net.find((q.get("next_item") or {}).get("media_item") or {}) == chosen:
                return
            items = await self.call("player_queues/items", queue_id=qid, limit=10000, offset=0) or []
            ci = next((i for i, it in enumerate(items) if it["queue_item_id"] == st["item"]), None)
            # l'évènement qui suit notre propre déplacement montre souvent l'ancien suivant : place()
            # ne fait alors rien, et ça ne compte pas dans les 3 corrections
            if ci is not None and await self.place(q, net, items, ci, chosen, quiet=True):
                st["fixes"] = st.get("fixes", 0) + 1
                log.info("%s : file modifiée, suivant remis en place", q.get("display_name"))
            return
        st["item"] = cur_item.get("queue_item_id")
        st["chosen"], st["fixes"] = None, 0
        self.tables.reload()
        items = await self.call("player_queues/items", queue_id=qid, limit=10000, offset=0) or []
        key = (len(items), items[0]["queue_item_id"] if items else None)
        # même file (même premier élément) qui a juste grandi, et le morceau en cours est sur la carte suivie :
        # on garde cette carte, même si les ajouts font passer la file sous le seuil de 95 % d'une autre
        same_queue = st["items_key"] is not None and st["items_key"][1] == key[1]
        keep = st.get("net") if same_queue and st.get("routed") and st.get("net") and st["net"].find(media) is not None else None
        if key != st["items_key"] and keep is not None:
            st["items_key"] = key
            log.info("%s : file de %d morceaux, la route continue sur « %s »", q.get("display_name"), len(items), keep.playlist)
        elif key != st["items_key"]:           # file rechargée : est-ce une playlist cartographiée, et laquelle ?
            st["items_key"] = key
            st["net"] = self.tables.best(items, self.min_items, self.min_share)
            seeded = st["net"] is None and len(items) < self.min_items and self.tables.seed(items) is not None
            if seeded:                         # un morceau lancé seul : la route continue à partir de lui
                st["net"] = self.tables.seed(items)
            st["routed"] = st["net"] is not None
            log.info("%s : file de %d morceaux, %s", q.get("display_name"), len(items),
                     (f"lancée depuis un morceau de « {st['net'].playlist} »" if seeded else
                      f"cartographiée (« {st['net'].playlist} »)") if st["routed"] else "hors carte, le suiveur s'abstient")
        net = st.get("net")
        if (net is None or net.find(media) is None) and self.tables.owner(media) is not None:
            # un morceau d'une playlist cartographiée joue dans une file qui n'est pas (ou plus) sur sa
            # carte (« lire maintenant » l'insère dans la file en cours, qui peut être le réveil ou une
            # radio) : la route repart de lui, sur sa propre carte. Ne jamais retomber sur une autre playlist.
            st["net"] = net = self.tables.owner(media)
            st["routed"] = True
            log.info("%s : morceau de « %s » lancé dans la file, la route repart de lui", q.get("display_name"), net.playlist)
        await self.set_crossfade(q, st["routed"])
        cur = net.find(media) if net else None
        if not st["routed"] or cur is None:
            return                             # autre playlist, radio, réveil… : on ne touche à rien
        if not (q.get("crossfade_enabled") or q.get("smart_fades_active") or self.always or self.manage_cf):
            return
        # déjà joué = ce qui précède le morceau en cours dans la file : survit aux redémarrages,
        # et « précédent » retombe sur un morceau joué dont on choisit un autre voisin
        ci = next((i for i, it in enumerate(items) if it["queue_item_id"] == st["item"]), q.get("current_index") or 0)
        played = {net.find(it.get("media_item") or {}) for it in items[:ci + 1]} - {None}
        played.add(cur)
        nxt = net.choose(cur, played)
        if nxt is None and q.get("repeat_mode") == "all":   # tout a été joué : on repart
            nxt = net.choose(cur, {cur})
        if nxt is None:
            return
        st["chosen"] = nxt
        if self.dry:
            log.info("[simulation] %s : après %s → %s", q.get("display_name"), basename(net.uris[cur]),
                     basename(net.uris[nxt]))
            return
        await self.place(q, net, items, ci, nxt)

    async def place(self, q, net, items, ci, nxt, quiet=False) -> bool:
        """Met le morceau `nxt` juste après la position `ci` de la file ; dit si la file a changé."""
        qid, name = q["queue_id"], basename(net.uris[nxt])
        after = [i for i in range(ci + 1, len(items)) if net.find(items[i].get("media_item") or {}) == nxt]
        if after and after[0] == ci + 1:       # la file a déjà le bon suivant
            if not quiet:
                log.info("%s : suivant = %s (déjà en place)", q.get("display_name"), name)
            return False
        if after:                              # plus loin dans la file : on le remonte juste après le morceau en cours
            await self.call("player_queues/move_item", queue_id=qid,
                            queue_item_id=items[after[0]]["queue_item_id"], pos_shift=ci + 1 - after[0])
            log.info("%s : suivant = %s (déplacé de %d places)", q.get("display_name"), name, after[0] - ci - 1)
        else:                                  # absent après le morceau en cours (déjà passé, ou hors file)
            await self.call("player_queues/play_media", queue_id=qid, media=net.uris[nxt], option="next")
            log.info("%s : suivant = %s (ajouté)", q.get("display_name"), name)
        return True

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
    ap.add_argument("--table", default=os.environ.get("ROUTE_TABLE", "/share/sco-mix"),
                    help="table de routes (.json) ou dossier de tables, une par playlist")
    ap.add_argument("--duration", type=float, default=0, help="s'arrêter après tant de secondes (tests)")
    ap.add_argument("--queue", action="append", default=[], help="queue_id ou nom du lecteur (défaut : tous)")
    ap.add_argument("--dry-run", action="store_true", help="annoncer les choix sans toucher à la file")
    ap.add_argument("--always", action="store_true", help="suivre même sans fondu enchaîné (tests)")
    ap.add_argument("--manage-crossfade", action="store_true", default=os.environ.get("MANAGE_CROSSFADE") == "true",
                    help="allumer le fondu sur les playlists cartographiées, le couper ensuite s'il l'a allumé")
    ap.add_argument("--min-share", type=float, default=float(os.environ.get("MIN_SHARE", 0.95)),
                    help="part des morceaux de la file présents dans la table pour la dire cartographiée")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    token = a.token or (open(a.token_file).read().strip() if a.token_file else None)
    if not token:
        raise SystemExit("Jeton Music Assistant manquant (--token, --token-file ou MA_TOKEN).")
    queues = set(a.queue) | {q for q in os.environ.get("QUEUES", "").split(",") if q}
    follower = Follower(a.ma_url, token, Tables(a.table), queues, a.dry_run, a.always, a.manage_crossfade, a.min_share)
    try:
        asyncio.run(asyncio.wait_for(follower.run(), a.duration) if a.duration else follower.run())
    except (asyncio.TimeoutError, KeyboardInterrupt):
        log.info("arrêt")


if __name__ == "__main__":
    main()

"""sco-mix follower : fait suivre les routes pré-calculées à la file de Music Assistant.

Quand la file d'un lecteur est une playlist cartographiée (au moins 20 morceaux, dont 95 %
dans la table de routes), ou une courte file lancée depuis un morceau d'une playlist
cartographiée (tous ses morceaux dans la table : « lancer un morceau » suffit), le suiveur place en « suivant » un voisin du morceau en cours sur
le réseau de routes : le fondu enchaîné (Smart Fades s'il est installé) mixe alors deux
morceaux voisins sur la carte. Les autres files (réveil, radio, autres playlists) ne sont
jamais touchées. Avec --manage-crossfade, il allume le fondu sur les files cartographiées
et le coupe quand on passe à autre chose, s'il l'avait allumé lui-même.

Choix du suivant, sans calcul lourd (la table vient de `sco-mix routes`). Table de cycles (une route
dont le dernier indice répète le premier : un grand cycle par tous les morceaux, voir scomix/routes.py) :
- un cycle par soirée (`tonight` : l'un après l'autre d'un jour à l'autre, changé à midi) ;
- avancer sur ce cycle, dans le sens d'où l'on vient : le morceau d'avant dans la file est l'un des
  deux voisins de cycle du morceau en cours, on prend l'autre (rien à garder : survit aux redémarrages) ;
- morceau lancé depuis la carte (ou après un saut) : le sens où il reste le plus de morceaux non joués
  à la suite ;
- si les deux voisins de cycle sont déjà joués : un voisin libre sur un autre cycle, sinon le morceau
  non joué le plus proche sur la carte.
Ancienne table (réseau de routes) : avancer sur la route vers le voisin pas encore joué, tirer au sort à
une intersection, sauter au plus proche non joué au bout d'une route.
Jamais deux fois le même morceau : une fois tout joué, la file s'arrête comme d'habitude, sauf en
répétition « all » où l'on repart.

Deux morceaux d'avance (0.3.0) : quand un morceau démarre, Music Assistant transmet aussitôt le
suivant de la file au lecteur (pour préparer le mix). Placer le suivant à cet instant-là était une
course perdue de temps en temps : un morceau de « Lecture auto » (dont_stop_the_music) passait à la
place du voisin choisi, d'où des sauts sur la carte. Le suiveur garde donc la file en avance de deux
morceaux : le suivant est déjà en place depuis le début du morceau précédent. Le second choisi est
gardé tel quel au démarrage suivant (il est voisin), on n'en retire un au sort qu'à l'étape d'après.

Le morceau visé est déplacé s'il est plus loin dans la file (move_item), sinon ajouté en
« next » (play_media option=next). « Déjà joué » = ce qui précède le morceau en cours
dans la file : l'état survit à un redémarrage du suiveur.

Panneau (0.3.0) : avec --panel-port, un petit serveur HTTP sert la carte des routes (panel.html) dans
Home Assistant par l'ingress de l'add-on : carte complète, routes, style Discogs-EffNet de chaque
morceau, ce qui joue et le tracé de la file, et « jouer ce morceau » (lire maintenant dans la file du
lecteur ; le suiveur repart alors de lui). Seule la passerelle ingress (172.30.32.2) y a accès.

Commandes qui échouent (0.5.4) : le morceau n'est tenu pour traité qu'une fois ses suivants en place. Une
commande refusée ou sans réponse est réessayée (RETRIES), avec l'état de la file relu à ce moment-là.

Table repoussée en cours de soirée (0.5.4) : une table chargée ne change jamais ; un fichier modifié en donne
une nouvelle, et ce que le suiveur garde en indices (morceaux joués, suivants choisis) y est traduit par nom
de fichier. `version` (empreinte du fichier) dit au panneau de recharger la sienne.

Bouton « autre style » (0.5.0) : un appui sur un bouton physique (sujet MQTT, par exemple une télécommande
via Zigbee2MQTT) quitte le style en cours pour le morceau voisin au cœur d'un autre style ; la route
repart de lui. Aussi en POST api/other-style.

Dépendance unique : websockets. Utilisable tel quel (test) ou dans l'add-on Home Assistant.

    python follower.py --ma-url ws://host:8095/ws --token-file token --table route_table.json [--dry-run]
                       [--panel-port 8642 --panel-allow 127.0.0.1]
"""
import argparse
import asyncio
import hashlib
import itertools
import json
import logging
import os
import random
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath
from urllib.parse import parse_qs, urlsplit

from websockets.asyncio.client import connect

log = logging.getLogger("sco-mix")

CALL_TIMEOUT = 30          # s d'attente d'une réponse de Music Assistant
RETRIES = (1, 5, 20)       # s avant chaque nouvel essai, quand les suivants d'un morceau n'ont pas pu être placés
RECONNECT = 10             # s avant de se reconnecter


def basename(path: str) -> str:
    return PurePosixPath(path.split("://", 1)[-1]).name


class Network:
    """Réseau de routes : morceaux, voisins, routes. Ne change plus une fois chargé : un fichier modifié donne
    un nouveau Network (Tables.reload), pour qu'un placement en cours finisse avec les indices de l'ancien."""

    def __init__(self, path: str):
        self.path = path
        self.mtime = os.path.getmtime(path)
        self.raw = Path(path).read_bytes()
        self.version = hashlib.sha1(self.raw).hexdigest()[:12]
        t = json.loads(self.raw)
        self.playlist = t.get("playlist") or os.path.basename(self.path)
        self.uris = t["tracks"]
        self.files = t["files"]
        self.index = {name: i for i, name in enumerate(self.files)}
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
        # une route dont le dernier indice répète le premier est un cycle (sco-mix routes, grand cycle)
        self.cycles = [road[:-1] for road in self.roads if len(road) > 3 and road[0] == road[-1]]
        self.cpos = [{v: k for k, v in enumerate(c)} for c in self.cycles]
        self.night = None   # cycle imposé (tests, simulation) ; sinon celui de la soirée
        view = t.get("view") or {}
        self.style = view.get("style") or []     # style Discogs-EffNet de chaque morceau (indice dans view.styles)
        self.styles = view.get("styles") or []
        self.bpm = view.get("bpm") or []
        self.pos = t.get("xyz") or self.xy        # positions de la carte (3D si la table en a)
        self.cores = None                         # « cœurs » de style, calculés au premier besoin
        log.info("table « %s » : %d morceaux, %d %s (%s)", self.playlist, len(self.uris), len(self.roads),
                 "cycles" if self.cycles else "routes", t.get("created"))

    @property
    def id(self) -> str:
        """Nom court de la table : <slug>.json → slug ; data/playlists/<slug>/route_table.json → slug."""
        p = Path(self.path)
        return p.parent.name if p.name == "route_table.json" else p.stem

    def find(self, media_item: dict) -> int | None:
        """Index d'un morceau de Music Assistant, par nom de fichier (URI library:// ou fournisseur)."""
        names = [basename(m.get("item_id", "")) for m in media_item.get("provider_mappings") or []]
        names.append(basename(media_item.get("uri", "")))
        for n in names:
            if n in self.index:
                return self.index[n]
        return None

    def translate(self, old: "Network", indices) -> list:
        """Des indices de `old`, l'ancienne version de cette table, en indices d'ici ; les morceaux retirés sautent."""
        return [self.index[old.files[i]] for i in indices if old.files[i] in self.index]

    def dist(self, a, b):
        """Distance sur la carte que suivent les cycles : la 3D si la table en a une."""
        return sum((x - y) ** 2 for x, y in zip(self.pos[a], self.pos[b])) ** 0.5

    def tonight(self) -> int:
        """Le cycle de la soirée : un sur deux d'un jour à l'autre, changé à midi (une soirée qui passe
        minuit garde le sien). Calculé, pas gardé : survit aux redémarrages."""
        if self.night is not None:
            return self.night % len(self.cycles)
        return (datetime.now() - timedelta(hours=12)).toordinal() % len(self.cycles)

    def options(self, cur: int, played: set, prev: int | None = None) -> list:
        """Les suivants possibles sur le cycle de la soirée, le préféré d'abord ; [] hors cycle ou si
        ses deux voisins sont joués.

        Venu d'un voisin de cycle (`prev`, le morceau d'avant dans la file) : on garde le sens. Sinon
        (morceau lancé depuis la carte, ou après un saut) : le sens où il reste le plus de morceaux non
        joués à la suite, au sort à égalité."""
        if not self.cycles:
            return []
        c, pos = self.cycles[self.tonight()], self.cpos[self.tonight()]
        if cur not in pos:
            return []
        n, k = len(c), pos[cur]
        fwd, bwd = c[(k + 1) % n], c[(k - 1) % n]
        if prev == bwd:
            return [fwd] if fwd not in played else []
        if prev == fwd:
            return [bwd] if bwd not in played else []

        def run(d):
            m = 0
            while m < n - 1 and c[(k + d * (m + 1)) % n] not in played:
                m += 1
            return m

        rf, rb = run(1), run(-1)
        order = [fwd, bwd] if rf > rb or (rf == rb and random.random() < 0.5) else [bwd, fwd]
        return [v for v in order if v not in played]

    def fits(self, cur: int, v: int | None, played: set, prev: int | None = None) -> bool:
        """`v`, déjà en file après `cur`, est-il un suivant acceptable (notre choix d'avance, en général) ?"""
        if v is None or v in played:
            return False
        if self.cycles:
            c, pos = self.cycles[self.tonight()], self.cpos[self.tonight()]
            if cur in pos:
                n, k = len(c), pos[cur]
                fwd, bwd = c[(k + 1) % n], c[(k - 1) % n]
                if prev in (fwd, bwd):
                    return v in self.options(cur, played, prev)
                if v in (fwd, bwd):          # pas encore de sens : ce voisin le donne
                    return True
                if fwd not in played or bwd not in played:
                    return False
        return v in self.adj[cur]

    def core(self) -> list:
        """Morceaux bien dans leur style : au moins 6 de leurs 8 plus proches voisins sur la carte sont du
        même style (pas un morceau de frontière, qui ne changerait guère l'ambiance)."""
        if self.cores is None:
            t0 = time.time()
            n, P, S = len(self.uris), self.pos, self.style
            d2 = lambda a, b: sum((x - y) ** 2 for x, y in zip(P[a], P[b]))
            self.cores = [sum(S[j] == S[i] for j in sorted((j for j in range(n) if j != i), key=lambda j: d2(i, j))[:8]) >= 6
                          for i in range(n)] if len(S) == n else [True] * n
            log.info("« %s » : %d morceaux au cœur d'un style (%.1f s)", self.playlist, sum(self.cores), time.time() - t0)
        return self.cores

    def other_style(self, cur: int, played: set, avoid: set) -> int | None:
        """Bouton « autre style » : le morceau le plus proche sur la carte qui soit au cœur d'un autre style
        (ni celui en cours, ni ceux de `avoid`, quittés par les appuis récents), pas encore joué ; parmi les
        10 plus proches, celui dont le tempo est le plus voisin, pour un mix qui tienne."""
        if len(self.style) != len(self.uris):
            return None
        core, S, P = self.core(), self.style, self.pos
        away = avoid | {S[cur]}
        catchall = {k for k, name in enumerate(self.styles) if name == "Autres"} | {len(self.styles)}
        core = [c and S[v] not in catchall for v, c in enumerate(core)]   # « Autres » n'est pas un style où aller
        cand = [v for v in range(len(self.uris)) if S[v] not in away and core[v] and v not in played]
        if not cand:   # tous les styles visités : on s'autorise à y revenir, sauf celui en cours
            cand = [v for v in range(len(self.uris)) if S[v] != S[cur] and core[v] and v not in played]
        if not cand:
            return None
        d = lambda v: sum((x - y) ** 2 for x, y in zip(P[cur], P[v]))
        near = sorted(cand, key=d)[:10]
        b = self.bpm[cur] if len(self.bpm) == len(self.uris) else None
        return min(near, key=lambda v: abs(self.bpm[v] - b)) if b else near[0]

    def choose(self, cur: int, played: set, prev: int | None = None) -> int | None:
        """Morceau suivant (voir l'en-tête du module)."""
        opts = self.options(cur, played, prev)
        if opts:
            return opts[0]
        free = [v for v in self.adj[cur] if v not in played]
        if free:
            # réseau de routes : sur une route, un seul voisin libre (la suite) ; à un croisement, tirage
            # au sort entre les branches libres. Cycles : les voisins libres sur les autres cycles
            return random.choice(free)
        # bout de route, ou les deux voisins de cycle déjà joués : le morceau non joué le plus proche sur la carte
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
                old = self.nets.get(f)
                if old is not None and os.path.getmtime(f) == old.mtime:
                    continue
                net = Network(f)
                if old is not None and net.version == old.version:   # la même, poussée une seconde fois
                    old.mtime = net.mtime
                else:
                    self.nets[f] = net
            except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as e:
                # fichier en cours d'écriture ou abîmé : on garde la version déjà chargée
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

    def by_id(self, table_id):
        return next((n for n in self.nets.values() if n.id == table_id), None)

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
        self.partial: dict[str, list] = {}   # réponses en plusieurs morceaux, en attente de la fin
        self.ws = None
        self.tasks: set[asyncio.Task] = set()
        self.retries: dict[str, asyncio.Task] = {}   # queue_id → nouvel essai prévu
        self.panel_player = (os.environ.get("PANEL_PLAYER") or "").replace("null", "")   # bashio : « null » si vide
        # queue_id → {"item": queue_item_id traité, "trying": celui qu'on traite, "tries": essais ratés pour lui,
        #             "items_key": signature de la file, "routed": bool, …}
        self.state = {}
        self.waves: dict[str, list] = {}   # uri → enveloppe RMS (panneau), 30 au plus
        self.jumps: list = []              # appuis « autre style » récents : [(heure, nom du style quitté)]

    def spawn(self, coro) -> asyncio.Task:
        """Une tâche de fond, gardée en référence jusqu'à sa fin (asyncio n'en garde pas)."""
        task = asyncio.create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    async def call(self, command, **args):
        if self.ws is None:
            raise ConnectionError(f"{command} : Music Assistant injoignable")
        mid = str(next(self.ids))
        fut = self.pending[mid] = asyncio.get_running_loop().create_future()
        try:
            await self.ws.send(json.dumps({"message_id": mid, "command": command, "args": args}))
            return await asyncio.wait_for(fut, CALL_TIMEOUT)
        except asyncio.TimeoutError:
            raise asyncio.TimeoutError(f"{command} : pas de réponse en {CALL_TIMEOUT} s") from None
        finally:   # une réponse qui arriverait plus tard n'est plus attendue : reader() l'ignore
            self.pending.pop(mid, None)
            self.partial.pop(mid, None)

    async def reader(self):
        try:
            async for raw in self.ws:
                msg = json.loads(raw)
                mid = msg.get("message_id")
                fut = self.pending.get(mid)
                if fut is not None and not fut.done():
                    if msg.get("partial"):
                        self.partial.setdefault(mid, []).extend(msg.get("result") or [])
                    elif "error_code" in msg:
                        fut.set_exception(RuntimeError(msg.get("details") or msg))
                    else:
                        res = msg.get("result")
                        fut.set_result(self.partial[mid] + res if mid in self.partial and isinstance(res, list) else res)
                elif msg.get("event") == "queue_updated":
                    self.spawn(self.on_queue(msg.get("data") or {}))
        finally:   # connexion finie : ceux qui attendent une réponse le savent tout de suite
            self.ws = None
            for fut in self.pending.values():
                if not fut.done():
                    fut.set_exception(ConnectionError("connexion perdue"))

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
                    log.warning("file %s : %s", q.get("display_name"), e or e.__class__.__name__)
                    self.retry_later(q["queue_id"])
                q = self.latest.pop(q["queue_id"], None)

    def retry_later(self, qid):
        """Les suivants du morceau en cours n'ont pas pu être placés : nouvel essai un peu plus tard, RETRIES fois au plus."""
        st = self.state.get(qid)
        if st is None or qid in self.retries or self.ws is None:   # déconnecté : tout est repris à la reconnexion
            return
        if st["tries"] >= len(RETRIES):
            log.warning("file %s : abandon pour ce morceau après %d nouveaux essais", qid, st["tries"])
            st["item"], st["chosen"] = st["trying"], None
            return
        delay = RETRIES[st["tries"]]
        st["tries"] += 1
        self.retries[qid] = self.spawn(self.retry(qid, delay))

    async def retry(self, qid, delay):
        await asyncio.sleep(delay)
        del self.retries[qid]
        try:       # l'état de la file, relu : celui de l'événement a vieilli
            q = next((q for q in await self.call("player_queues/all") if q["queue_id"] == qid), None)
        except Exception as e:
            log.warning("file %s : %s", qid, e or e.__class__.__name__)
            self.retry_later(qid)
            return
        if q is not None:
            await self.on_queue(q)

    def refresh(self):
        """Relit les tables, et traduit dans la nouvelle version d'une table les indices gardés dans l'ancienne.

        Sans attente (await) : personne ne voit un état à moitié traduit."""
        before = dict(self.tables.nets)
        self.tables.reload()
        now = self.tables.nets
        moved = {id(net): (net, now.get(f)) for f, net in before.items() if now.get(f) is not net}
        if not moved:
            return
        for st in self.state.values():
            old, new = moved.get(id(st.get("history_net")), (None, None))
            if old is not None:
                st["history"] = new.translate(old, st.get("history") or []) if new else []
                st["history_net"] = new
            old, new = moved.get(id(st.get("net")), (None, None))
            if old is not None:
                chosen = new.translate(old, st.get("chosen") or []) if new else []
                st["chosen"] = chosen if chosen and len(chosen) == len(st["chosen"]) else None
                st["net"] = new
                if new is None:            # table retirée : la file sera jugée à neuf au prochain morceau
                    st["routed"], st["items_key"] = False, None

    async def set_crossfade(self, q, on: bool) -> bool:
        """Fondu enchaîné seulement sur les playlists cartographiées (si --manage-crossfade) ; dit s'il vient
        d'être allumé en pleine lecture (le flux en cours est alors à relancer, voir restart_stream)."""
        if not self.manage_cf or bool(q.get("crossfade_enabled")) == on:
            return False
        if not on and q["queue_id"] not in self.cf_by_us:
            return False           # allumé par quelqu'un d'autre : on n'y touche pas
        if self.dry:
            log.info("[simulation] %s : fondu %s", q.get("display_name"), "activé" if on else "coupé")
            return False
        await self.call("player_queues/crossfade", queue_id=q["queue_id"], crossfade_enabled=on)
        (self.cf_by_us.add if on else self.cf_by_us.discard)(q["queue_id"])
        if self.state_file:
            with open(self.state_file, "w") as f:
                json.dump({"crossfade_by_us": sorted(self.cf_by_us)}, f)
        log.info("%s : fondu %s", q.get("display_name"), "activé" if on else "coupé")
        return on and q.get("state") == "playing"

    async def restart_stream(self, q):
        """Relance le flux à la même position, pour que le fondu tout juste allumé vaille dès ce morceau.

        Music Assistant lit le réglage du fondu au début de chaque morceau : un morceau parti fondu coupé (lancé
        depuis une autre application juste avant que le suiveur n'allume le fondu) ne retient pas sa fin et ne se
        mixe pas dans le suivant. Au tout début du morceau, on relance donc le flux (un accroc d'une fraction de
        seconde). Le 21 décembre, les deux enchaînements secs de la soirée venaient de là.

        Toujours après avoir placé les suivants : un flux qui repart transmet aussitôt le suivant au lecteur."""
        latest = self.latest.get(q["queue_id"]) or q    # un événement plus récent attend peut-être son tour
        item = lambda x: (x.get("current_item") or {}).get("queue_item_id")
        if item(latest) != item(q) or latest.get("state") != "playing":
            return
        elapsed = float(latest.get("elapsed_time") or 0)
        if latest.get("elapsed_time_last_updated"):
            elapsed += max(0.0, time.time() - float(latest["elapsed_time_last_updated"]))
        if elapsed < 30:
            await self.call("player_queues/seek", queue_id=q["queue_id"], position=max(0, int(round(elapsed))))
            log.info("%s : flux relancé à %d s pour que le fondu s'applique dès le premier enchaînement",
                     q.get("display_name"), int(round(elapsed)))

    async def handle(self, q):
        qid = q["queue_id"]
        cur_item = q.get("current_item") or {}
        media = cur_item.get("media_item") or {}
        st = self.state.setdefault(qid, {"item": None, "trying": None, "tries": 0, "items_key": None, "routed": False,
                                         "net": None, "chosen": None, "fixes": 0, "restart": None})
        if not media:
            return
        item = cur_item.get("queue_item_id")
        if item == st["trying"] and qid in self.retries:
            return      # un nouvel essai est prévu : ne pas insister à chaque événement (nos essais en provoquent)
        if item == st["item"]:
            # morceau déjà traité ; mais si la file a été rebrassée après coup (shuffle_set juste après
            # le lancement, par exemple), le suivant choisi n'est plus en place : on le remet, 3 fois au plus
            net, chosen = st.get("net"), st.get("chosen")
            if net is None or not chosen or st.get("fixes", 0) >= 3 or self.dry:
                return
            if q.get("index_in_buffer") is not None and q.get("index_in_buffer") > (q.get("current_index") or 0):
                return                         # suivant déjà transmis au lecteur : plus rien à remettre
            if net.find((q.get("next_item") or {}).get("media_item") or {}) == chosen[0]:
                return
            items = await self.call("player_queues/items", queue_id=qid, limit=10000, offset=0) or []
            ci = next((i for i, it in enumerate(items) if it["queue_item_id"] == st["item"]), None)
            # l'évènement qui suit notre propre déplacement montre souvent l'ancien suivant : place()
            # ne fait alors rien, et ça ne compte pas dans les 3 corrections
            if ci is not None and await self.place(q, net, items, ci, chosen, quiet=True):
                st["fixes"] = st.get("fixes", 0) + 1
                log.info("%s : file modifiée, suivant remis en place", q.get("display_name"))
            return
        if item != st["trying"]:
            st["trying"], st["tries"], st["restart"] = item, 0, None
            if qid in self.retries:            # l'essai prévu était pour le morceau d'avant
                self.retries.pop(qid).cancel()
        st["chosen"], st["fixes"] = None, 0
        self.refresh()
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
        # trois étapes : le fondu, les suivants, puis le flux relancé si le fondu vient d'être allumé. Un échec
        # du fondu n'empêche pas de placer les suivants ; le morceau n'est « traité » que si tout a réussi.
        failed, placed = None, False
        if not (media.get("uri") or "").startswith("builtin://"):
            # un son système ou une annonce (builtin://…) n'est qu'une interruption : le fondu reste tel quel,
            # sinon la playlist relancée juste après s'ouvrirait fondu coupé
            try:
                if await self.set_crossfade(q, st["routed"]):
                    st["restart"] = item
            except Exception as e:
                failed = e
        try:
            await self.place_next(q, st, item, media, items)
            placed = True
        except Exception as e:
            failed = failed or e
        # sans les bons suivants en place, relancer le flux transmettrait l'ancien suivant : on attend l'essai
        # d'après, sauf si c'était le dernier
        if st["restart"] == item and (placed or st["tries"] >= len(RETRIES)):
            await self.restart_stream(q)
            st["restart"] = None
        if failed:
            raise failed
        st["item"] = item

    async def place_next(self, q, st, item, media, items):
        """Choisit les deux suivants du morceau en cours et les met en place, si sa file est cartographiée."""
        net = st.get("net")                    # relu ici : la table a pu être repoussée pendant une attente
        cur = net.find(media) if net else None
        if not st["routed"] or cur is None:
            return                             # autre playlist, radio, réveil… : on ne touche à rien
        hist = st.setdefault("history", [])    # ordre réellement joué, pour le tracé du panneau
        if st.get("history_net") is not net:
            hist.clear()
            st["history_net"] = net
        if not hist or hist[-1] != cur:
            hist.append(cur)
            del hist[:-300]
        if not (q.get("crossfade_enabled") or q.get("smart_fades_active") or self.always or self.manage_cf):
            return
        # déjà joué = ce qui précède le morceau en cours dans la file : survit aux redémarrages,
        # et « précédent » retombe sur un morceau joué dont on choisit un autre voisin
        ci = next((i for i, it in enumerate(items) if it["queue_item_id"] == item), q.get("current_index") or 0)
        played = {net.find(it.get("media_item") or {}) for it in items[:ci + 1]} - {None}
        played.add(cur)
        # le suivant déjà en file, s'il est un voisin libre, est notre choix d'avance du tour précédent
        # (Music Assistant l'a peut-être déjà transmis au lecteur) : on le garde
        ahead = net.find(items[ci + 1].get("media_item") or {}) if ci + 1 < len(items) else None
        # le morceau d'avant dans la file : sur un cycle, il donne le sens de la marche
        prev = net.find(items[ci - 1].get("media_item") or {}) if ci > 0 else None
        if q.get("index_in_buffer") == ci + 1 and ci + 1 < len(items):
            # déjà transmis au lecteur (Music Assistant ne le déplace plus) : la route continue de lui
            if ahead is None:
                log.info("%s : suivant déjà transmis au lecteur, hors carte", q.get("display_name"))
                return
            nxt = ahead
        elif net.fits(cur, ahead, played, prev):
            nxt = ahead
        else:
            nxt = net.choose(cur, played, prev)
        if nxt is None and q.get("repeat_mode") == "all":   # tout a été joué : on repart
            nxt = net.choose(cur, {cur}, prev)
        if nxt is None:
            return
        chosen = [nxt]
        nxt2 = net.choose(nxt, played | {nxt}, cur)        # et le morceau d'après, d'avance (même sens)
        if nxt2 is not None:
            chosen.append(nxt2)
        st["chosen"] = chosen
        if self.dry:
            log.info("[simulation] %s : après %s → %s", q.get("display_name"), basename(net.uris[cur]),
                     " → ".join(basename(net.uris[i]) for i in chosen))
            return
        await self.place(q, net, items, ci, chosen)

    async def place(self, q, net, items, ci, chosen, quiet=False) -> bool:
        """Met les morceaux `chosen` juste après la position `ci` de la file, dans l'ordre ; dit si la file a changé."""
        qid = q["queue_id"]
        names = " puis ".join(basename(net.uris[i]) for i in chosen)
        if [net.find(it.get("media_item") or {}) for it in items[ci + 1:ci + 1 + len(chosen)]] == chosen:
            if not quiet:
                log.info("%s : suivant = %s (déjà en place)", q.get("display_name"), names)
            return False
        how, changed = [], False
        for k, nxt in enumerate(chosen):     # dans l'ordre, sans jamais déranger ce qui est déjà bien placé
            target = ci + 1 + k
            if changed:
                items = await self.call("player_queues/items", queue_id=qid, limit=10000, offset=0) or []
            after = [i for i in range(target, len(items)) if net.find(items[i].get("media_item") or {}) == nxt]
            if after and after[0] == target:
                how.append("en place")
                continue
            if not after:
                # absent après le morceau en cours (déjà passé, ou hors file) : le suivant immédiat s'ajoute en
                # « next » ; le second en fin de file puis remonte, pour ne pas toucher au suivant déjà transmis
                if k == 0:
                    await self.call("player_queues/play_media", queue_id=qid, media=net.uris[nxt], option="next")
                    how.append("ajouté")
                    changed = True
                    continue
                await self.call("player_queues/play_media", queue_id=qid, media=net.uris[nxt], option="add")
                items = await self.call("player_queues/items", queue_id=qid, limit=10000, offset=0) or []
                after = [i for i in range(target, len(items)) if net.find(items[i].get("media_item") or {}) == nxt]
                if not after:
                    how.append("ajout non vu")
                    continue
                how.append("ajouté")
            else:
                how.append(f"déplacé de {after[0] - target}")
            if after[0] != target:               # plus loin dans la file : on le remonte à sa place
                await self.call("player_queues/move_item", queue_id=qid,
                                queue_item_id=items[after[0]]["queue_item_id"], pos_shift=target - after[0])
            changed = True
        log.info("%s : suivant = %s (%s)", q.get("display_name"), names, ", ".join(how))
        return changed

    # ---- panneau (carte dans Home Assistant) -------------------------------------------------
    def connected(self) -> bool:
        return self.ws is not None and self.ws.state.name == "OPEN"

    def net_of(self, q):
        """La table du morceau en cours : celle que suit la file, sinon la plus grande qui le contient, ou None."""
        media = (q.get("current_item") or {}).get("media_item") or {}
        st = self.state.get(q["queue_id"]) or {}
        if st.get("routed") and st.get("net") and st["net"].find(media) is not None:
            return st["net"]
        return self.tables.owner(media) if media else None

    async def panel_state(self) -> dict:
        """Ce qui joue sur chaque lecteur, et le tracé de la file sur la carte de ce morceau."""
        queues = [q for q in await self.call("player_queues/all") if q.get("available", True) and self.wanted(q)]
        self.refresh()
        listed = {q["queue_id"]: await self.call("player_queues/items", queue_id=q["queue_id"], limit=10000, offset=0) or []
                  for q in queues if self.net_of(q) is not None}
        # plus d'attente à partir d'ici : tous les indices de la réponse viennent de la même version des tables
        out = []
        for q in queues:
            cur_item = q.get("current_item") or {}
            media = cur_item.get("media_item") or {}
            st = self.state.get(q["queue_id"]) or {}
            net = self.net_of(q)
            # position de lecture, ramenée à maintenant (Music Assistant ne la pousse que de temps en temps)
            elapsed = float(q.get("elapsed_time") or 0)
            if q.get("state") == "playing" and q.get("elapsed_time_last_updated"):
                elapsed += max(0.0, time.time() - float(q["elapsed_time_last_updated"]))
            e = {"queue_id": q["queue_id"], "name": q.get("display_name"), "state": q.get("state"),
                 "title": cur_item.get("name"), "routed": bool(st.get("routed")),
                 "crossfade": bool(q.get("crossfade_enabled")), "smart_fades": bool(q.get("smart_fades_active")),
                 "elapsed": round(elapsed, 2), "duration": cur_item.get("duration") or media.get("duration"),
                 "table": None}
            if net is not None and media:
                items = listed.get(q["queue_id"]) or []
                ci = next((i for i, it in enumerate(items) if it["queue_item_id"] == cur_item.get("queue_item_id")),
                          q.get("current_index") or 0)
                cur = net.find(media)
                hist = st.get("history") if st.get("history_net") is net else None
                # l'ordre de la file, puis, depuis que le suiveur tourne, l'ordre réellement joué
                trail = [i for i in (net.find(it.get("media_item") or {}) for it in items[max(0, ci - 200):ci + 1])
                         if i is not None]
                if hist and hist[-1] == cur:
                    j = max((k for k, i in enumerate(trail) if i == hist[0]), default=None)
                    trail = (trail[:j] if j is not None else []) + list(hist)
                    trail = trail[-200:]
                # la file elle-même plutôt que next_item, que Music Assistant ne recalcule pas toujours (en pause)
                follow = items[ci + 1] if ci + 1 < len(items) else {}
                nxt = net.find(follow.get("media_item") or {}) if follow else None
                after = items[ci + 2] if ci + 2 < len(items) else {}
                e.update(table=net.id, current=cur, trail=trail, next=nxt,
                         next2=net.find(after.get("media_item") or {}) if after else None,
                         cycle=net.tonight() if net.cycles else None)   # indice dans table.roads
            out.append(e)
        out.sort(key=lambda e: (e["state"] != "playing", e["table"] is None))
        tables = [{"id": n.id, "version": n.version, "playlist": n.playlist, "n": len(n.uris), "cycle": n.tonight() if n.cycles else None}
                  for n in sorted(self.tables.nets.values(), key=lambda n: -len(n.uris))]
        return {"now": time.time(), "queues": out, "tables": tables}

    async def panel_play(self, table_id: str, index: int, queue_id: str | None, version: str | None = None) -> dict:
        """« Jouer ce morceau » : lire maintenant dans la file du lecteur (le suiveur repart de lui).

        `version` : celle de la table où la page a pris `index` ; sur une autre, ce serait un autre morceau."""
        self.refresh()
        net = self.tables.by_id(table_id)
        if net is not None and version and version != net.version:
            raise ValueError("la carte vient de changer, elle se recharge")
        if net is None or not 0 <= index < len(net.uris):
            raise ValueError("morceau inconnu")
        q = await self.pick_queue(queue_id)
        return await self.start_from(q, net, index, "panneau")

    async def pick_queue(self, queue_id: str | None = None) -> dict:
        """Le lecteur visé : celui demandé, sinon celui du panneau (option panel_player), qui joue de préférence."""
        queues = [q for q in await self.call("player_queues/all") if q.get("available", True) and self.wanted(q)]
        if queue_id:
            queues = [q for q in queues if q["queue_id"] == queue_id]
        elif self.panel_player:
            queues = [q for q in queues if self.panel_player in (q["queue_id"], q.get("display_name"))] or queues
        if not queues:
            raise ValueError("aucun lecteur disponible")
        return sorted(queues, key=lambda q: q.get("state") != "playing")[0]

    async def start_from(self, q: dict, net, index: int, who: str) -> dict:
        """Lire maintenant `index` dans la file de `q`, avec ses deux suivants sur la route (le suiveur repart de lui)."""
        # le morceau et ses deux suivants sur la route, d'un coup : sinon Music Assistant transmet au lecteur
        # le suivant qui était déjà en file (voisin de l'ancien morceau, pas de celui-ci), d'où un saut
        st = self.state.get(q["queue_id"]) or {}
        played = set(st.get("history") or []) if st.get("history_net") is net else set()
        seq = [index]
        for _ in range(2):
            n = net.choose(seq[-1], played | set(seq), seq[-2] if len(seq) > 1 else None)
            if n is None:
                break
            seq.append(n)
        uris = [net.uris[i] for i in seq]
        if not self.dry:
            await self.set_crossfade(dict(q, state="idle"), True)   # avant le lancement : le flux s'ouvre fondu allumé
        if self.dry:
            log.info("[simulation] %s : %s → %s", who, q.get("display_name"), " → ".join(map(basename, uris)))
        else:
            await self.call("player_queues/play_media", queue_id=q["queue_id"], media=uris, option="play")
            log.info("%s : %s lancé sur %s", who, " → ".join(map(basename, uris)), q.get("display_name"))
        return {"ok": True, "queue": q.get("display_name"), "dry_run": self.dry, "index": index}

    async def other_style(self, queue_id: str | None = None) -> dict:
        """Bouton « autre style » (MQTT, ou POST api/other-style) : quitter le style en cours pour le
        morceau voisin au cœur d'un autre style, et la route repart de lui. Seulement si le lecteur joue une
        playlist cartographiée : ailleurs (radio, réveil), le bouton ne fait rien."""
        q = await self.pick_queue(queue_id)
        media = (q.get("current_item") or {}).get("media_item") or {}
        st = self.state.get(q["queue_id"]) or {}
        net = self.net_of(q)
        if net is None or q.get("state") != "playing":
            log.info("autre style : %s ne joue pas une playlist cartographiée, rien à faire", q.get("display_name"))
            return {"ok": False, "error": "rien de cartographié en lecture"}
        cur = net.find(media)
        now = time.time()
        self.jumps = [(t, s) for t, s in self.jumps if now - t < 1800]   # styles quittés depuis 30 min
        played = set(st.get("history") or []) if st.get("history_net") is net else set()
        played.add(cur)
        if net.cores is None:          # calcul de quelques secondes sur une petite machine : hors de la boucle
            await asyncio.to_thread(net.core)
        name = lambda i: net.styles[net.style[i]] if net.style[i] < len(net.styles) else "Autres"
        left = {s for _, s in self.jumps}
        v = net.other_style(cur, played, {net.style[i] for i in range(len(net.style)) if name(i) in left})
        if v is None:
            log.info("autre style : aucun morceau d'un autre style disponible")
            return {"ok": False, "error": "aucun morceau d'un autre style"}
        self.jumps.append((now, name(cur)))
        log.info("autre style : %s → %s", name(cur), name(v))
        return await self.start_from(q, net, v, "autre style")

    async def panel_wave(self, table_id: str, index: int) -> list:
        """Enveloppe RMS du morceau (1800 valeurs de 0 à 1, analyse Smart Fades), pour animer la carte."""
        net = self.tables.by_id(table_id)
        if net is None or not 0 <= index < len(net.uris):
            raise ValueError("morceau inconnu")
        uri = net.uris[index]
        if uri not in self.waves:
            prov, _, item_id = uri.partition("://track/")
            w = await self.call("audio_analysis/wave_form", item_id=item_id, provider_instance_id_or_domain=prov)
            self.waves[uri] = [round(float(x), 3) for x in (w or [])]
            while len(self.waves) > 30:
                self.waves.pop(next(iter(self.waves)))
        return self.waves[uri]

    async def run(self):
        while True:
            reader = None
            try:
                async with connect(self.url, max_size=None) as ws:
                    await ws.recv()                                    # message d'accueil du serveur
                    self.ws = ws
                    reader = self.spawn(self.reader())
                    for task in self.retries.values():      # tout est repris à neuf ci-dessous
                        task.cancel()
                    self.retries.clear()
                    for st in self.state.values():
                        st["tries"] = 0
                    await self.call("auth", token=self.token)
                    log.info("connecté à %s%s", self.url, " (simulation)" if self.dry else "")
                    for net in self.tables.nets.values():   # cœurs de style d'avance : l'appui sur le bouton répond aussitôt
                        if net.cores is None:
                            self.spawn(asyncio.to_thread(net.core))
                    for q in await self.call("player_queues/all"):
                        await self.on_queue(q)
                    await reader
            except Exception as e:
                log.warning("connexion perdue (%s), nouvel essai dans %d s", e or e.__class__.__name__, RECONNECT)
            if reader is not None:
                reader.cancel()
                await asyncio.gather(reader, return_exceptions=True)
            self.ws = None
            await asyncio.sleep(RECONNECT)


class Button:
    """Bouton physique « autre style » par MQTT (par exemple via Zigbee2MQTT) : client MQTT 3.1.1 minimal,
    abonné à un sujet en QoS 0 ; chaque message égal à `payload` déclenche Follower.other_style.
    Sur le Hue Tap Dial, réagir à `button_4_press_release` et non à `button_4_press` : un appui long émet
    aussi `button_4_press` (au contact), puis `button_4_hold` et `button_4_hold_release` ; seul un appui
    court finit par `press_release` (l'appui long reste libre pour autre chose).

    Sans bibliothèque (le suiveur n'a que websockets) : CONNECT, SUBSCRIBE, PINGREQ et lecture des PUBLISH.
    Identifiants du broker : service mqtt de Home Assistant (bashio, voir run.sh), jamais écrits dans la config."""

    def __init__(self, follower: Follower, host: str, port: int, user: str, password: str, topic: str, payload: str):
        self.f, self.host, self.port, self.user, self.password = follower, host, port, user, password
        self.topic, self.payload, self.last = topic, payload, 0.0

    @staticmethod
    def _s(x: str) -> bytes:
        b = x.encode()
        return len(b).to_bytes(2, "big") + b

    @staticmethod
    def _packet(kind: int, body: bytes) -> bytes:
        n, out = len(body), bytearray([kind])
        while True:
            n, d = divmod(n, 128)
            out.append(d | (128 if n else 0))
            if not n:
                return bytes(out) + body

    async def _read(self, r):
        kind = (await r.readexactly(1))[0]
        n, mult = 0, 1
        while True:
            d = (await r.readexactly(1))[0]
            n += (d & 127) * mult
            mult *= 128
            if not d & 128:
                return kind, await r.readexactly(n)

    async def run(self):
        while True:
            try:
                r, w = await asyncio.open_connection(self.host, self.port)
                flags = 0x02 | (0x80 if self.user else 0) | (0x40 if self.password else 0)
                body = self._s("MQTT") + bytes([4, flags]) + (60).to_bytes(2, "big") + self._s(f"sco-mix-{os.getpid()}")
                body += (self._s(self.user) if self.user else b"") + (self._s(self.password) if self.password else b"")
                w.write(self._packet(0x10, body))
                kind, ack = await asyncio.wait_for(self._read(r), 10)
                if kind >> 4 != 2 or ack[1] != 0:
                    raise RuntimeError(f"connexion refusée (code {ack[1] if len(ack) > 1 else '?'})")
                w.write(self._packet(0x82, (1).to_bytes(2, "big") + self._s(self.topic) + b"\x00"))
                log.info("bouton « autre style » : %s = %s (MQTT %s)", self.topic, self.payload, self.host)
                since = time.time()

                async def ping():
                    while True:
                        await asyncio.sleep(30)
                        w.write(b"\xc0\x00")
                pinger = asyncio.create_task(ping())
                try:
                    while True:
                        kind, body = await asyncio.wait_for(self._read(r), 120)
                        if kind >> 4 != 3:          # seuls les PUBLISH nous intéressent
                            continue
                        tl = int.from_bytes(body[:2], "big")
                        topic, rest = body[2:2 + tl].decode(), body[2 + tl:]
                        if (kind >> 1) & 3:          # QoS > 0 : identifiant de paquet avant le contenu
                            rest = rest[2:]
                        msg, now = rest.decode(errors="replace").strip(), time.time()
                        # un message retenu arrive à l'abonnement ; un appui doublé arrive en rafale : ignorés
                        if topic != self.topic or msg != self.payload or now - since < 2 or now - self.last < 3:
                            continue
                        self.last = now
                        log.info("bouton « autre style » appuyé")
                        self.f.spawn(self.press())
                finally:
                    pinger.cancel()
                    w.close()
            except Exception as e:
                log.warning("bouton « autre style » : MQTT %s (%s), nouvel essai dans 15 s", self.host, e or e.__class__.__name__)
            await asyncio.sleep(15)

    async def press(self):
        if not self.f.connected():
            log.info("bouton « autre style » : Music Assistant injoignable")
            return
        try:
            await self.f.other_style()
        except Exception as e:
            log.warning("bouton « autre style » : %s", e)


class Panel:
    """Serveur HTTP minimal du panneau : panel.html, la table de chaque playlist, l'état, « jouer »."""

    TYPES = {".html": "text/html; charset=utf-8", ".json": "application/json; charset=utf-8"}

    def __init__(self, follower: Follower, port: int, allow: set[str]):
        self.f, self.port, self.allow = follower, port, allow
        self.html = Path(os.environ.get("PANEL_HTML") or Path(__file__).with_name("panel.html"))
        self.galaxy = Path(os.environ.get("GALAXY_HTML") or Path(__file__).with_name("galaxy.html"))

    async def serve(self):
        server = await asyncio.start_server(self.conn, host="0.0.0.0", port=self.port)
        log.info("panneau sur le port %d (accès : %s)", self.port, ", ".join(sorted(self.allow)) or "tous")
        async with server:
            await server.serve_forever()

    async def conn(self, reader, writer):
        try:
            peer = (writer.get_extra_info("peername") or ("?",))[0]
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 10)
            lines = head.decode("latin-1").split("\r\n")
            method, target = lines[0].split(" ")[:2]
            headers = {k.strip().lower(): v.strip() for k, _, v in (l.partition(":") for l in lines[1:] if l)}
            n = int(headers.get("content-length") or 0)
            body = await asyncio.wait_for(reader.readexactly(n), 10) if 0 < n < 65536 else b""
            if self.allow and peer not in self.allow:
                status, ctype, data = 403, "text/plain; charset=utf-8", "interdit".encode()
            else:
                status, ctype, data = await self.route(method, target, body)
        except Exception as e:  # requête mal formée, client parti…
            status, ctype, data = 400, "text/plain; charset=utf-8", str(e).encode()
        try:
            writer.write(f"HTTP/1.1 {status} {'OK' if status == 200 else 'Erreur'}\r\nContent-Type: {ctype}\r\n"
                         f"Content-Length: {len(data)}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n".encode()
                         + data)
            await writer.drain()
        finally:
            writer.close()

    async def route(self, method, target, body):
        url = urlsplit(target)
        qs = parse_qs(url.query)
        # sous l'ingress, la page est servie à / et appelle api/… en relatif
        api = url.path.rstrip("/").rsplit("/api/", 1)[1] if "/api/" in url.path else ""
        as_json = lambda obj, status=200: (status, self.TYPES[".json"], json.dumps(obj, ensure_ascii=False).encode())
        if not api:   # carte : la carte 2D ; tout le reste (/, galaxy) : la galaxie 3D, vue principale
            page = self.html if url.path.rstrip("/").rsplit("/", 1)[-1] == "carte" else self.galaxy
            return 200, self.TYPES[".html"], page.read_bytes()
        if not self.f.connected():
            return as_json({"error": "Music Assistant injoignable pour l'instant"}, 503)
        try:
            if method == "GET" and api == "state":
                return as_json(await self.f.panel_state())
            if method == "GET" and api == "table":
                self.f.refresh()
                net = self.f.tables.by_id((qs.get("id") or [""])[0])
                if net is None:
                    return as_json({"error": "table inconnue"}, 404)
                return as_json(dict(json.loads(net.raw), version=net.version))
            if method == "GET" and api == "wave":
                return as_json(await self.f.panel_wave((qs.get("table") or [""])[0], int((qs.get("index") or ["-1"])[0])))
            if method == "POST" and api == "other-style":
                return as_json(await self.f.other_style(json.loads(body or b"{}").get("queue_id")))
            if method == "POST" and api == "play":
                a = json.loads(body or b"{}")
                return as_json(await self.f.panel_play(str(a.get("table")), int(a.get("index", -1)), a.get("queue_id"),
                                                       a.get("version")))
        except (ValueError, KeyError, RuntimeError, asyncio.TimeoutError) as e:
            return as_json({"error": str(e) or e.__class__.__name__}, 400)
        return as_json({"error": "inconnu"}, 404)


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
    ap.add_argument("--panel-port", type=int, default=int(os.environ.get("PANEL_PORT") or 0),
                    help="servir le panneau (carte) sur ce port ; 0 = pas de panneau")
    ap.add_argument("--panel-allow", default=os.environ.get("PANEL_ALLOW", "172.30.32.2"),
                    help="adresses autorisées, séparées par des virgules (défaut : la passerelle ingress de HA)")
    ap.add_argument("--mqtt-host", default=os.environ.get("MQTT_HOST", ""), help="broker MQTT du bouton « autre style »")
    ap.add_argument("--mqtt-port", type=int, default=int(os.environ.get("MQTT_PORT") or 1883))
    ap.add_argument("--mqtt-topic", default=os.environ.get("MQTT_TOPIC", ""), help="sujet du bouton (vide : pas de bouton)")
    ap.add_argument("--mqtt-payload", default=os.environ.get("MQTT_PAYLOAD", "button_4_press_release"))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    token = a.token or (open(a.token_file).read().strip() if a.token_file else None)
    if not token:
        raise SystemExit("Jeton Music Assistant manquant (--token, --token-file ou MA_TOKEN).")
    queues = set(a.queue) | {q for q in os.environ.get("QUEUES", "").split(",") if q}
    follower = Follower(a.ma_url, token, Tables(a.table), queues, a.dry_run, a.always, a.manage_crossfade, a.min_share)
    async def everything():
        tasks = [follower.run()]
        if a.panel_port:
            tasks.append(Panel(follower, a.panel_port, {x for x in a.panel_allow.split(",") if x}).serve())
        if a.mqtt_host and a.mqtt_topic:
            tasks.append(Button(follower, a.mqtt_host, a.mqtt_port, os.environ.get("MQTT_USER", ""),
                                os.environ.get("MQTT_PASSWORD", ""), a.mqtt_topic, a.mqtt_payload).run())
        await asyncio.gather(*tasks)

    try:
        asyncio.run(asyncio.wait_for(everything(), a.duration) if a.duration else everything())
    except (asyncio.TimeoutError, KeyboardInterrupt):
        log.info("arrêt")


if __name__ == "__main__":
    main()

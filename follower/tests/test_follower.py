"""Le suiveur contre un faux Music Assistant (fake_ma.py). Depuis la racine du dépôt :

    uv run --no-project --with pytest --with "websockets>=13" pytest follower/tests
"""
import asyncio
import contextlib
import json
import os
import random
import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import follower as F  # noqa: E402
from fake_ma import FakeMA  # noqa: E402

N = 30
FILES = [f"m{i:02}.flac" for i in range(N)]


def write_table(path, files=FILES, order=None, **more):
    """Une table à un seul cycle, dans l'ordre des noms (ou `order`), sur un cercle."""
    order = list(order or range(len(files)))
    t = {"playlist": "Essai", "created": "2026-01-01", "files": list(files),
         "tracks": [f"dossier://track/{f}" for f in files], "roads": [order + order[:1]],
         "xy": [[float(i), 0.0] for i in range(len(files))],
         "view": {"style": [i * 3 // len(files) for i in range(len(files))], "styles": ["A", "B", "C"],
                  "bpm": [120.0] * len(files), "title": list(files), "artist": list(files),
                  "camelot": ["1A"] * len(files), "top3": [["A"]] * len(files)}, **more}
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(t))
    old = path.stat().st_mtime_ns if path.exists() else 0
    os.replace(tmp, path)                                  # comme `sco-mix push`
    if path.stat().st_mtime_ns <= old:
        os.utime(path, ns=(old + 10**6, old + 10**6))
    return t


@pytest.fixture
def table(tmp_path, monkeypatch):
    monkeypatch.setenv("STATE_FILE", str(tmp_path / "state" / "etat.json"))
    (tmp_path / "state").mkdir()
    (tmp_path / "tables").mkdir()
    random.seed(1)
    path = tmp_path / "tables" / "essai.json"
    write_table(path)
    return path


async def until(cond, timeout=3.0, what="condition"):
    end = asyncio.get_running_loop().time() + timeout
    while not cond():
        assert asyncio.get_running_loop().time() < end, f"jamais vu : {what}"
        await asyncio.sleep(0.01)


@contextlib.asynccontextmanager
async def follow(ma, table, monkeypatch, **kw):
    """Un suiveur branché sur le faux serveur, avec des délais ramenés à l'échelle d'un test."""
    monkeypatch.setattr(F, "CALL_TIMEOUT", 0.3, raising=False)
    monkeypatch.setattr(F, "RETRIES", (0.05, 0.1, 0.2), raising=False)
    monkeypatch.setattr(F, "RECONNECT", 0.1, raising=False)
    async with ma.serving():
        f = F.Follower(ma.url, "jeton", F.Tables(str(Path(table).parent)), set(), False, manage_crossfade=True, **kw)
        task = asyncio.create_task(f.run())
        try:
            yield f
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


def shuffled(first="m10.flac"):
    """La playlist dans un ordre quelconque, `first` en tête."""
    rest = [f for f in FILES if f != first]
    random.Random(3).shuffle(rest)
    return [first] + rest


def on_route(ma):
    """Les deux suivants sont-ils les deux pas suivants du cycle, dans un sens ou dans l'autre ?"""
    c = FILES.index(ma.items[ma.cur]["name"])
    return ma.upcoming() in ([FILES[(c + d) % N], FILES[(c + 2 * d) % N]] for d in (1, -1))


# ---- marche normale ----------------------------------------------------------------------------------

def test_follows_the_cycle_all_evening(table, monkeypatch):
    async def go():
        ma = FakeMA(shuffled())
        async with follow(ma, table, monkeypatch):
            for k in range(N - 2):
                await until(lambda: on_route(ma), what=f"suivants sur la route au morceau {k}")
                await ma.start(ma.cur + 1)
            assert len(set(ma.names()[:N - 1])) == N - 1   # jamais deux fois le même
            assert not ma.seeks                            # fondu déjà allumé : rien à relancer
    asyncio.run(go())


def test_leaves_other_queues_alone(table, monkeypatch):
    async def go():
        ma = FakeMA([f"radio{i}.flac" for i in range(25)], crossfade=False)
        before = ma.names()
        async with follow(ma, table, monkeypatch):
            await until(lambda: "player_queues/items" in ma.calls)
            await asyncio.sleep(0.1)
            assert ma.names() == before and not ma.crossfade
    asyncio.run(go())


# ---- commandes qui échouent ou répondent tard ------------------------------------------------------------

@pytest.mark.parametrize("command", ["items", "seek", "crossfade", "play_media", "move_item"])
def test_next_is_placed_despite_one_failure(table, monkeypatch, command):
    async def go():
        # play_media ne sert que si le voisin manque dans la file
        files = shuffled() if command != "play_media" else [f for f in shuffled() if f not in ("m09.flac", "m11.flac")]
        ma = FakeMA(files, crossfade=False)
        ma.fail[f"player_queues/{command}"] = 1
        async with follow(ma, table, monkeypatch, min_share=0.9):
            await until(lambda: on_route(ma), what=f"suivants placés malgré l'échec de {command}")
            await until(lambda: ma.crossfade and ma.seeks, what="fondu allumé et flux relancé")
            assert ma.sent == ma.upcoming(1)               # jamais l'ancien suivant transmis au lecteur
            assert ma.connections == 1
    asyncio.run(go())


def test_gives_up_after_a_few_tries(table, monkeypatch):
    async def go():
        ma = FakeMA(shuffled())
        ma.fail["player_queues/move_item"] = 10**6
        async with follow(ma, table, monkeypatch):
            await asyncio.sleep(0.8)
            n = ma.calls.count("player_queues/move_item")
            assert 2 <= n <= 5
            await ma.event()
            await asyncio.sleep(0.3)
            assert ma.calls.count("player_queues/move_item") == n   # plus d'essai pour ce morceau
            ma.fail.clear()
            await ma.start(1)
            await until(lambda: on_route(ma), what="le morceau suivant repart normalement")
    asyncio.run(go())


def test_late_answer_keeps_the_connection(table, monkeypatch):
    async def go():
        ma = FakeMA(shuffled())
        ma.delay["player_queues/items"] = [0.5]            # au-delà des 0,3 s d'attente du test
        async with follow(ma, table, monkeypatch) as f:
            await until(lambda: on_route(ma), what="suivants placés après une réponse en retard")
            await asyncio.sleep(0.4)
            assert ma.connections == 1 and f.connected() and not f.pending
    asyncio.run(go())


def test_reconnects_and_resumes(table, monkeypatch):
    async def go():
        ma = FakeMA(shuffled())
        ma.delay["player_queues/items"] = [0.2]
        async with follow(ma, table, monkeypatch):
            await until(lambda: "player_queues/items" in ma.calls)
            for ws in list(ma.clients):                    # coupure pendant le traitement du morceau
                await ws.close()
            await until(lambda: ma.connections == 2 and on_route(ma), what="reprise après la coupure")
    asyncio.run(go())


# ---- relance du flux -----------------------------------------------------------------------------------

def test_next_is_in_place_before_the_stream_restarts(table, monkeypatch):
    async def go():
        ma = FakeMA(shuffled(), crossfade=False)
        async with follow(ma, table, monkeypatch):
            await until(lambda: ma.seeks, what="flux relancé")
            assert on_route(ma)
            assert ma.sent == ma.upcoming(1)               # le lecteur a reçu le voisin, pas l'ancien suivant
            await asyncio.sleep(0.2)
            assert len(ma.seeks) == 1
    asyncio.run(go())


def test_no_restart_past_thirty_seconds(table, monkeypatch):
    async def go():
        ma = FakeMA(shuffled(), crossfade=False)
        ma.started -= 60
        async with follow(ma, table, monkeypatch):
            await until(lambda: ma.crossfade and on_route(ma))
            await asyncio.sleep(0.1)
            assert not ma.seeks
    asyncio.run(go())


# ---- distances et tables ---------------------------------------------------------------------------------

def test_distance_uses_the_3d_map(tmp_path):
    # à plat, b est le plus proche de a ; en 3D, c'est c
    write_table(tmp_path / "t.json", files=["a", "b", "c"], xy=[[0, 0], [1, 0], [5, 0]],
                xyz=[[0, 0, 0], [0, 0, 1], [0.1, 0, 0]], roads=[])
    net = F.Network(str(tmp_path / "t.json"))
    assert net.choose(0, {0}) == 2
    write_table(tmp_path / "t2.json", files=["a", "b", "c"], xy=[[0, 0], [1, 0], [5, 0]], roads=[])
    assert F.Network(str(tmp_path / "t2.json")).choose(0, {0}) == 1


def test_repushed_table_keeps_the_evening(table, monkeypatch):
    """Une table refaite dans un autre ordre : les indices changent, pas les morceaux joués."""
    async def go():
        ma = FakeMA(shuffled())
        async with follow(ma, table, monkeypatch) as f:
            for _ in range(4):
                await until(lambda: on_route(ma))
                await ma.start(ma.cur + 1)
            await until(lambda: on_route(ma))
            played = ma.names()[:ma.cur + 1]
            old = (await f.panel_state())
            files = FILES[::-1][7:] + FILES[::-1][:7] + ["nouveau.flac"]
            write_table(table, files=files, order=[files.index(x) for x in FILES] + [N])
            new = (await f.panel_state())
            name = lambda idx: [files[i] for i in idx]
            assert old["tables"][0]["version"] != new["tables"][0]["version"]
            e = new["queues"][0]
            assert name(e["trail"]) == played
            assert name([e["current"], e["next"], e["next2"]]) == ma.names()[ma.cur:ma.cur + 3]
            assert name(f.state["salle"]["history"]) == played
            await ma.start(ma.cur + 1)
            await until(lambda: name(f.state["salle"]["history"]) == played + [ma.items[ma.cur]["name"]])
            await until(lambda: on_route(ma), what="la route continue sur la nouvelle table")
            assert len(set(ma.names())) == N
    asyncio.run(go())


def test_table_changed_while_placing(table, monkeypatch):
    """Le panneau relit les tables toutes les 3 s, donc aussi au milieu d'un placement."""
    async def go():
        ma = FakeMA(shuffled())
        ma.delay["player_queues/move_item"] = [0.15, 0.15]
        async with follow(ma, table, monkeypatch) as f:
            await until(lambda: "player_queues/move_item" in ma.calls)
            files = FILES[::-1]
            write_table(table, files=files, order=[files.index(x) for x in FILES])
            await f.panel_state()
            await until(lambda: on_route(ma), what="placement terminé avec les bons morceaux")
            await asyncio.sleep(0.4)
            assert on_route(ma) and len(ma.items) == N
    asyncio.run(go())


def test_other_style_after_a_new_table(table, monkeypatch):
    """Les styles déjà quittés se retiennent par nom : leurs indices changent d'une table à l'autre."""
    async def go():
        ma = FakeMA(shuffled("m05.flac"))
        async with follow(ma, table, monkeypatch) as f:
            await until(lambda: on_route(ma))
            assert (await f.other_style())["ok"]                  # A → B, seul voisin
            assert 10 <= FILES.index(ma.items[ma.cur]["name"]) < 20
            await until(lambda: on_route(ma))
            t = json.loads(table.read_text())
            t["view"].update(style=[2 - s for s in t["view"]["style"]], styles=["C", "B", "A"])
            write_table(table, **{k: t[k] for k in ("files", "view")})
            await f.panel_state()
            assert (await f.other_style())["ok"]                  # B → C : A vient d'être quitté
            assert FILES.index(ma.items[ma.cur]["name"]) >= 20
    asyncio.run(go())


def test_same_table_pushed_again_changes_nothing(table):
    tables = F.Tables(str(table.parent))
    net = tables.by_id("essai")
    write_table(table)
    tables.reload()
    assert tables.by_id("essai") is net


def test_broken_table_keeps_the_previous_one(table):
    tables = F.Tables(str(table.parent))
    table.write_text('{"files": ["a"], "tra')
    tables.reload()
    assert len(tables.by_id("essai").uris) == N
    table.write_text('{"files": ["a"], "tracks": ["a"]}')
    os.utime(table, ns=(1, 1))
    tables.reload()
    assert tables.by_id("essai").index == {f: i for i, f in enumerate(FILES)}


def test_panel_refuses_an_index_from_an_old_table(table, monkeypatch):
    async def go():
        ma = FakeMA(shuffled())
        async with follow(ma, table, monkeypatch) as f:
            await until(lambda: on_route(ma))
            panel = F.Panel(f, 0, set())
            ask = lambda method, target, body=None: panel.route(method, target, json.dumps(body).encode() if body else b"")
            t = json.loads((await ask("GET", "/api/table?id=essai"))[2])
            assert t["files"] == FILES and t["version"] == json.loads((await ask("GET", "/api/state"))[2])["tables"][0]["version"]
            write_table(table, files=FILES[::-1])
            status, _, data = await ask("POST", "/api/play", {"table": "essai", "index": 3, "version": t["version"]})
            assert status == 400 and "carte" in json.loads(data)["error"]
            assert ma.items[ma.cur]["name"] == "m10.flac"
            t = json.loads((await ask("GET", "/api/table?id=essai"))[2])
            status, _, data = await ask("POST", "/api/play", {"table": "essai", "index": 3, "version": t["version"]})
            assert status == 200 and ma.items[ma.cur]["name"] == FILES[::-1][3]
    asyncio.run(go())


def test_addon_config_names_nothing_at_home():
    text = (Path(F.__file__).parent / "config.yaml").read_text()
    assert 'button_topic: ""' in text
